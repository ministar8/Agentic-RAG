"""group_docs 2/3/4/5 文档覆盖扫描。

固定 tier=4、top_k=5、无 top-5 配额、降权 λ=0.7，只调用检索链。
用法：python -m evals.scans.group_docs_scan [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from src.infra import settings as C
from src.infra.vectorstore import reset_async_client
from src.retrieval import bootstrap, chain
from src.retrieval import pack as packing

BENCH = C.BENCH
OUT_MD = C.REPORT_DIR / "retrieval" / "group_docs_scan.md"
OUT_JSON = C.REPORT_DIR / "retrieval" / "group_docs_scan.json"
GROUP_LIMITS = (2, 3, 4, 5)


def load_cases(limit: int = 0) -> list[dict[str, Any]]:
    """读取 450 题库，limit=0 表示全量。"""
    rows: list[dict[str, Any]] = [
        json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return rows[:limit] if limit else rows


def docs_of(chunk_ids: list[str]) -> list[str]:
    """块 ID 列表转文档 ID 列表。"""
    return [c.split("#")[0] for c in chunk_ids]


def doc_metrics(chunk_ids: list[str], expected: set[str]) -> dict[str, Any]:
    """按文档级口径计算 recall/strict/MRR 与文档数。"""
    docs = list(dict.fromkeys(docs_of(chunk_ids)))
    hit = len(expected & set(docs))
    mrr = 0.0
    for rank, doc in enumerate(docs_of(chunk_ids), 1):
        if doc in expected:
            mrr = 1.0 / rank
            break
    return {
        "recall": hit / len(expected) if expected else 0.0,
        "strict": 1 if expected <= set(docs) else 0,
        "mrr": mrr,
        "n_docs": len(docs),
    }


def budget_for(limit: int) -> int:
    """取该文档份数对应的 token 预算。"""
    return packing._budget_for(limit)


def pack_metrics(pack: Mapping[str, Any], expected: set[str], limit: int) -> dict[str, Any]:
    """计算单个分组证据包的文档覆盖与 token 指标。"""
    ids = [e["chunk_id"] for e in pack["evidence"]]
    m = doc_metrics(ids, expected)
    tokens = int(pack["stats"].get("pack_tokens") or 0)
    m.update(
        {
            "limit": limit,
            "n_evidence": len(ids),
            "tokens": tokens,
            "budget": budget_for(limit),
            "over_budget": 1 if tokens > budget_for(limit) else 0,
            "docs": list(dict.fromkeys(e["doc_id"] for e in pack["evidence"])),
        }
    )
    return m


async def run_one(case: Mapping[str, Any]) -> dict[str, Any]:
    """跑一题的 top5 与 group 2/3/4/5 指标。"""
    q = case["question"]
    expected = set(case["expected_doc_ids"])
    pack = await chain.arun_chain(
        q,
        tier=chain.PRODUCT_TIER,
        top_k=5,
        measure=True,
        downweight_lam=packing.DOWNWEIGHT_LAM,
    )
    out: dict[str, Any] = {
        "case_id": case["case_id"],
        "qtype": case["qtype"],
        "n_expected": len(expected),
        "top5": doc_metrics(pack["trace"]["top5"], expected),
    }
    for limit in GROUP_LIMITS:
        out[f"g{limit}"] = pack_metrics(
            packing._group_by_docs(pack, limit, store=bootstrap.DEFAULT_CONTEXT.store),
            expected,
            limit,
        )
    return out


def agg(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """汇总某一配置的文档覆盖与 token 指标。"""
    vals = [r[key] for r in rows]
    if not vals:
        return {
            "n": 0,
            "recall": 0.0,
            "strict": 0.0,
            "mrr": 0.0,
            "n_docs": 0.0,
            "n_evidence": None,
            "tokens": None,
            "max_tokens": None,
            "over_budget_n": None,
        }

    def mean(field: str) -> float | None:
        if field not in vals[0]:
            return None
        return round(sum(float(v[field]) for v in vals) / len(vals), 4)

    def total(field: str) -> int | None:
        if field not in vals[0]:
            return None
        return sum(int(v[field]) for v in vals)

    def peak(field: str) -> int | None:
        if field not in vals[0]:
            return None
        return max(int(v[field]) for v in vals)

    return {
        "n": len(vals),
        "recall": mean("recall"),
        "strict": mean("strict"),
        "mrr": mean("mrr"),
        "n_docs": mean("n_docs"),
        "n_evidence": mean("n_evidence"),
        "tokens": mean("tokens"),
        "max_tokens": peak("tokens"),
        "over_budget_n": total("over_budget"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总总表、分题型表与文档集差异。"""
    configs = {"top5": agg(rows, "top5")}
    for limit in GROUP_LIMITS:
        configs[f"g{limit}"] = agg(rows, f"g{limit}")

    by_type: dict[str, dict[str, Any]] = {}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[r["qtype"]].append(r)
    for qtype, items in buckets.items():
        by_type[qtype] = {
            "n": len(items),
            "top5": agg(items, "top5"),
            **{f"g{limit}": agg(items, f"g{limit}") for limit in GROUP_LIMITS},
        }

    diffs = {}
    for a, b in ((3, 4), (4, 5)):
        diffs[f"g{a}_vs_g{b}"] = sum(1 for r in rows if r[f"g{a}"]["docs"] != r[f"g{b}"]["docs"])
    return {"n": len(rows), "configs": configs, "by_type": by_type, "doc_diffs": diffs}


def render(s: dict[str, Any]) -> str:
    """渲染 Markdown 报告。"""
    c = s["configs"]
    L = [
        "# group_docs 2/3/4/5 文档覆盖扫描",
        "",
        f"- 题数：{s['n']}",
        f"- tier={chain.PRODUCT_TIER}，top_k=5，无 top-5 配额，降权 λ={packing.DOWNWEIGHT_LAM}",
        "- 只调用检索链，不调用生成模型；只评价文档覆盖、evidence 条数和 token。",
        "",
        "## 总表",
        "",
        "| 配置 | 文档 recall | 文档 strict | 平均文档数 | "
        "平均 evidence | 平均 tokens | 最大 tokens | 超预算题数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "top5": "top-5 原始（上限参照）",
        "g2": "group=2（旧产品参照）",
        "g3": "group=3",
        "g4": "group=4",
        "g5": "group=5（等于 top-5 文档集）",
    }

    def fmt(value: float | int | None, digits: int) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    for key in ("top5", "g2", "g3", "g4", "g5"):
        m = c[key]
        L.append(
            f"| {names[key]} | {m['recall']:.4f} | {m['strict']:.4f} | "
            f"{m['n_docs']:.2f} | {fmt(m['n_evidence'], 2)} | "
            f"{fmt(m['tokens'], 1)} | {fmt(m['max_tokens'], 0)} | "
            f"{fmt(m['over_budget_n'], 0)} |"
        )

    def delta(a: str, b: str, field: str) -> float:
        return float(c[b][field]) - float(c[a][field])

    L += [
        "",
        "## 边际增量",
        "",
        f"- group 2→3：recall {delta('g2', 'g3', 'recall'):+.4f}，"
        f"strict {delta('g2', 'g3', 'strict'):+.4f}，"
        f"tokens {c['g3']['tokens'] - c['g2']['tokens']:+.1f}",
        f"- group 3→4：recall {delta('g3', 'g4', 'recall'):+.4f}，"
        f"strict {delta('g3', 'g4', 'strict'):+.4f}，"
        f"tokens {c['g4']['tokens'] - c['g3']['tokens']:+.1f}",
        f"- group 4→5：recall {delta('g4', 'g5', 'recall'):+.4f}，"
        f"strict {delta('g4', 'g5', 'strict'):+.4f}，"
        f"tokens {c['g5']['tokens'] - c['g4']['tokens']:+.1f}",
        "",
        "## 与上下限对比",
        "",
        f"- group2 → group4：recall {delta('g2', 'g4', 'recall'):+.4f}，"
        f"strict {delta('g2', 'g4', 'strict'):+.4f}，"
        f"tokens {c['g4']['tokens'] - c['g2']['tokens']:+.1f}",
        f"- group4 vs top-5 上限：recall {delta('top5', 'g4', 'recall'):+.4f}，"
        f"strict {delta('top5', 'g4', 'strict'):+.4f}",
        f"- group5 vs top-5 上限：recall {delta('top5', 'g5', 'recall'):+.4f}，"
        f"strict {delta('top5', 'g5', 'strict'):+.4f}",
        "",
        "## 文档集差异",
        "",
        f"- group3 与 group4 文档集不同：{s['doc_diffs']['g3_vs_g4']} / {s['n']} 题",
        f"- group4 与 group5 文档集不同：{s['doc_diffs']['g4_vs_g5']} / {s['n']} 题",
        "",
        "## 分题型 strict",
        "",
        "| 题型 | n | top5 | group2 | group3 | group4 | group5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for qtype, t in s["by_type"].items():
        L.append(
            f"| {qtype} | {t['n']} | {t['top5']['strict']:.4f} | "
            f"{t['g2']['strict']:.4f} | {t['g3']['strict']:.4f} | "
            f"{t['g4']['strict']:.4f} | {t['g5']['strict']:.4f} |"
        )
    L += [
        "",
        "## 判读",
        "",
        "- group5 的文档集等于 top-5，所以它代表“不截断文档”的上限；"
        "它和 top5 的 recall/strict 应完全相同。",
        "- 若 group4 的 strict 已接近 group5，说明第 5 份文档的边际价值很低。",
        "- `budget` 是硬上限：`pack_tokens` 不得超过预算，超预算题数应恒为 0。",
        "",
    ]
    return "\n".join(L)


async def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    try:
        rows = [await run_one(c) for c in load_cases(args.limit)]
    finally:
        await reset_async_client()
    s = summarize(rows)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(render(s), encoding="utf-8", newline="\n")
    OUT_JSON.write_text(
        json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(render(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
