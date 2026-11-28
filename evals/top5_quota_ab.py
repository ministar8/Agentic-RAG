"""Top-5 文档配额 + group_docs=3 配对实验。

A：group_docs=3，top-5 不加配额
B：group_docs=3，top-5 每文档最多 2 块
C：group_docs=2，top-5 不加配额（旧产品参照）

只调用检索链，不调用生成模型。
用法：python -m evals.top5_quota_ab [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
from collections import defaultdict

from src.retrieval import pipeline as P

BENCH = pathlib.Path("data/eval/benches/bench_450.jsonl")
OUT_MD = pathlib.Path("data/eval/reports/top5_quota_ab.md")
OUT_JSON = pathlib.Path("data/eval/reports/top5_quota_ab.json")
CAP = 2
GROUP = 3


def load_cases(limit: int = 0) -> list[dict]:
    """读取题库，limit=0 表示全量。"""
    rows = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line]
    return rows[:limit] if limit else rows


def docs_of(chunk_ids: list[str]) -> list[str]:
    """块 ID 列表转文档 ID 列表。"""
    return [c.split("#")[0] for c in chunk_ids]


def doc_metrics(chunk_ids: list[str], expected: set[str]) -> dict:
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


async def run_one(case: dict) -> dict:
    """跑一个案例的 A/B/C 三种证据包并返回指标。"""
    q = case["question"]
    expected = set(case["expected_doc_ids"])
    cache: dict = {}
    a = await P.arun_chain(
        q,
        tier=P.PRODUCT_TIER,
        top_k=5,
        measure=True,
        downweight_lam=P.DOWNWEIGHT_LAM,
        max_per_doc=None,
        cache=cache,
    )
    b = await P.arun_chain(
        q,
        tier=P.PRODUCT_TIER,
        top_k=5,
        measure=True,
        downweight_lam=P.DOWNWEIGHT_LAM,
        max_per_doc=CAP,
        cache=cache,
    )
    ga2 = P._group_by_docs(a, 2)
    ga3 = P._group_by_docs(a, GROUP)
    gb3 = P._group_by_docs(b, GROUP)

    def product(pack: dict) -> dict:
        ids = [e["chunk_id"] for e in pack["evidence"]]
        m = doc_metrics(ids, expected)
        m.update(
            {
                "n_evidence": len(ids),
                "tokens": pack["stats"].get("pack_tokens"),
                "docs": list(dict.fromkeys(e["doc_id"] for e in pack["evidence"])),
            }
        )
        return m

    top_a = doc_metrics(a["trace"]["top5"], expected)
    top_b = doc_metrics(b["trace"]["top5"], expected)
    return {
        "case_id": case["case_id"],
        "qtype": case["qtype"],
        "n_expected": len(expected),
        "top5_a": top_a,
        "top5_b": top_b,
        "product_c": product(ga2),
        "product_a": product(ga3),
        "product_b": product(gb3),
    }


def agg(rows: list[dict], key: str) -> dict:
    """汇总某一配置的指标。"""
    vals = [r[key] for r in rows]

    def mean(field: str) -> float:
        return sum(v[field] for v in vals) / len(vals) if vals else 0.0

    return {
        "n": len(vals),
        "recall": round(mean("recall"), 4),
        "strict": round(mean("strict"), 4),
        "mrr": round(mean("mrr"), 4),
        "n_docs": round(mean("n_docs"), 2),
        "n_evidence": round(mean("n_evidence"), 2) if "n_evidence" in vals[0] else None,
        "tokens": round(mean("tokens"), 1) if "tokens" in vals[0] else None,
    }


def summarize(rows: list[dict]) -> dict:
    """汇总总表与分题型表。"""
    out = {
        "n": len(rows),
        "configs": {
            "C_group2_no_quota": agg(rows, "product_c"),
            "A_group3_no_quota": agg(rows, "product_a"),
            "B_group3_cap2": agg(rows, "product_b"),
            "top5_no_quota": agg(rows, "top5_a"),
            "top5_cap2": agg(rows, "top5_b"),
        },
        "by_type": {},
    }
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["qtype"]].append(r)
    for qtype, items in by_type.items():
        out["by_type"][qtype] = {
            "n": len(items),
            "C_group2_no_quota": agg(items, "product_c"),
            "A_group3_no_quota": agg(items, "product_a"),
            "B_group3_cap2": agg(items, "product_b"),
            "top5_no_quota": agg(items, "top5_a"),
            "top5_cap2": agg(items, "top5_b"),
        }
    return out


def render(s: dict) -> str:
    """渲染 Markdown 报告。"""
    c = s["configs"]
    L = [
        "# Top-5 文档配额配对实验",
        "",
        f"- 题数：{s['n']}",
        f"- 配额：每文档最多 {CAP} 块；group_docs=3；降权 λ={P.DOWNWEIGHT_LAM}",
        "- 只调用检索链，不调用生成模型；产品侧只算文档覆盖，不评价答案质量。",
        "",
        "## 总表",
        "",
        "| 配置 | 文档 recall | 文档 strict | MRR | 平均文档数 | "
        "平均 evidence 条数 | 平均 tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "top5_no_quota": "top-5 无配额（A/C 共用）",
        "top5_cap2": "top-5 每文档≤2（B）",
        "C_group2_no_quota": "C：group=2 无配额",
        "A_group3_no_quota": "A：group=3 无配额",
        "B_group3_cap2": "B：group=3 + 配额",
    }
    for key in (
        "top5_no_quota",
        "top5_cap2",
        "C_group2_no_quota",
        "A_group3_no_quota",
        "B_group3_cap2",
    ):
        m = c[key]
        L.append(
            f"| {names[key]} | {m['recall']:.4f} | {m['strict']:.4f} | {m['mrr']:.4f} | "
            f"{m['n_docs']:.2f} | {m['n_evidence'] if m['n_evidence'] is not None else '-'} | "
            f"{m['tokens'] if m['tokens'] is not None else '-'} |"
        )

    def delta(a: str, b: str, field: str) -> float:
        return c[b][field] - c[a][field]

    L += [
        "",
        "## 关键增量",
        "",
        f"- top-5 配额：recall {delta('top5_no_quota', 'top5_cap2', 'recall'):+.4f}，"
        f"strict {delta('top5_no_quota', 'top5_cap2', 'strict'):+.4f}，"
        f"MRR {delta('top5_no_quota', 'top5_cap2', 'mrr'):+.4f}",
        f"- group=2 → 3（无配额）："
        f"recall {delta('C_group2_no_quota', 'A_group3_no_quota', 'recall'):+.4f}，"
        f"strict {delta('C_group2_no_quota', 'A_group3_no_quota', 'strict'):+.4f}",
        f"- group=3 加配额（B vs A）："
        f"recall {delta('A_group3_no_quota', 'B_group3_cap2', 'recall'):+.4f}，"
        f"strict {delta('A_group3_no_quota', 'B_group3_cap2', 'strict'):+.4f}",
        "",
        "## 分题型",
        "",
        "| 题型 | n | top5 无配额 strict | top5 配额 strict | C group2 strict | "
        "A group3 strict | B group3+配额 strict | B 平均文档数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for qtype, t in s["by_type"].items():
        L.append(
            f"| {qtype} | {t['n']} | {t['top5_no_quota']['strict']:.4f} | "
            f"{t['top5_cap2']['strict']:.4f} | {t['C_group2_no_quota']['strict']:.4f} | "
            f"{t['A_group3_no_quota']['strict']:.4f} | {t['B_group3_cap2']['strict']:.4f} | "
            f"{t['B_group3_cap2']['n_docs']:.2f} |"
        )
    L += [
        "",
        "## 判读",
        "",
        "- 若 B 只提升 top-5 strict、产品 B 与 A 的文档覆盖相同，"
        "则配额是评测口径优化，不是产品优化。",
        "- 若 B 的产品 recall/strict 高于 A，且 tokens 未失控，才考虑进入产品默认值。",
        "",
    ]
    return "\n".join(L)


async def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [await run_one(c) for c in load_cases(args.limit)]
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
