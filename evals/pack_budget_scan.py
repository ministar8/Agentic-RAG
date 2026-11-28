"""打包预算分配实验：当前贪心 vs 每文档保底 1 块 + 单文档上限。

固定 tier=4、top_k=5、group_docs=4、总预算 6000；只改 `_group_by_docs` 的装包策略。
当前策略保留为 C；F1500/F1800/F2000 为保底 1 块 + 单文档 token 上限。
只调用检索链，不调用生成模型。

用法：python -m evals.pack_budget_scan [--limit N]
产出：data/eval/reports/pack_budget_scan.md / .json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from src.retrieval import pipeline as P

BENCH = Path("data/eval/benches/bench_450.jsonl")
OUT_MD = Path("data/eval/reports/pack_budget_scan.md")
OUT_JSON = Path("data/eval/reports/pack_budget_scan.json")

GROUP_LIMIT = 4
BUDGET = P._budget_for(GROUP_LIMIT)
CAPS = (1500, 1800, 2000)


def load_cases(limit: int = 0) -> list[dict]:
    """读取题库；limit=0 表示全量。"""
    rows = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line]
    return rows[:limit] if limit else rows


def docs_of(chunk_ids: list[str]) -> list[str]:
    """块 ID 列表转文档 ID。"""
    return [c.split("#")[0] for c in chunk_ids]


def doc_metrics(chunk_ids: list[str], expected: set[str]) -> dict:
    """文档级 recall/strict/MRR。"""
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


def pack_floor(pack: dict, limit: int, *, budget: int, cap: int) -> dict:
    """每份文档先保底一个最早候选块，再在单文档上限内填块。"""
    if limit <= 0 or pack.get("query_status") != "ok" or not pack.get("evidence"):
        return pack

    docs = list(dict.fromkeys(e["doc_id"] for e in pack["evidence"]))[:limit]
    meta = P._by_id()
    by_doc: dict[str, list[str]] = {}
    for cid, row in meta.items():
        by_doc.setdefault(row["doc_id"], []).append(cid)
    for v in by_doc.values():
        v.sort()

    stage_scores = {e["chunk_id"]: e["score"] for e in pack["evidence"]}
    stage_routes = {e["chunk_id"]: list(e.get("hit_by") or []) for e in pack["evidence"]}

    ordered_by_doc: dict[str, list[str]] = {}
    items_by_doc: dict[str, list[dict]] = {}
    doc_used: dict[str, int] = {}
    used = 0
    for d in docs:
        all_cids = by_doc.get(d, [])
        hit_cids = {e["chunk_id"] for e in pack["evidence"] if e["doc_id"] == d and e["score"] > 0}
        ordered_by_doc[d] = P._ordered_cids_for_doc(all_cids, hit_cids)
        items_by_doc[d] = []
        doc_used[d] = 0

    # 第一遍：每份文档的保底块。首块装不下全局预算时，该文档没有保底块。
    for d in docs:
        ordered = ordered_by_doc[d]
        if not ordered:
            continue
        cid = ordered[0]
        cost = P.est_tokens(meta[cid]["text"])
        if used + cost > budget:
            continue
        items_by_doc[d].append({"chunk_id": cid, "score": stage_scores.get(cid, 0.0)})
        used += cost
        doc_used[d] = cost

    # 第二遍：在单文档上限内填剩余块；总预算仍是硬上限。
    for d in docs:
        for cid in ordered_by_doc[d][1:]:
            cost = P.est_tokens(meta[cid]["text"])
            if doc_used[d] + cost > cap or used + cost > budget:
                continue
            items_by_doc[d].append({"chunk_id": cid, "score": stage_scores.get(cid, 0.0)})
            used += cost
            doc_used[d] += cost

    items: list[dict] = []
    for d in docs:
        for it in items_by_doc[d]:
            it["hit_by"] = stage_routes.get(it["chunk_id"]) or ["grouped"]
            items.append(it)

    evidence = [P._evidence_row(it, i, meta) for i, it in enumerate(items, start=1)]
    out = dict(pack)
    out["query"] = {**pack["query"], "group_docs": limit, "pack_policy": f"floor1_cap{cap}"}
    out["evidence"] = evidence
    out["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    out["stats"] = {
        **pack["stats"],
        "n_evidence": len(evidence),
        "grouped_docs": docs,
        "docs_with_floor": sum(1 for d in docs if items_by_doc[d]),
        "pack_tokens": used,
        "budget_tokens": budget,
        "per_doc_cap": cap,
        "pack_policy": f"floor1_cap{cap}",
        "top_score": max((e["score"] for e in evidence), default=None),
    }
    return out


def pack_metrics(pack: dict, expected: set[str], policy: str) -> dict:
    """单个证据包的文档覆盖与 token 指标。"""
    ids = [e["chunk_id"] for e in pack["evidence"]]
    m = doc_metrics(ids, expected)
    m.update(
        {
            "policy": policy,
            "n_evidence": len(ids),
            "tokens": pack["stats"].get("pack_tokens") or 0,
            "budget": pack["stats"].get("budget_tokens") or BUDGET,
            "docs": list(dict.fromkeys(e["doc_id"] for e in pack["evidence"])),
            "docs_with_floor": pack["stats"].get("docs_with_floor", 0),
        }
    )
    return m


async def run_one(case: dict) -> dict:
    """跑一题的当前策略与三个保底/上限策略。"""
    q = case["question"]
    expected = set(case["expected_doc_ids"])
    base = await P.arun_chain(
        q,
        tier=P.PRODUCT_TIER,
        top_k=5,
        measure=False,
        downweight_lam=P.DOWNWEIGHT_LAM,
    )
    current = P._group_by_docs(base, GROUP_LIMIT)
    out = {
        "case_id": case["case_id"],
        "qtype": case["qtype"],
        "n_expected": len(expected),
        "current": pack_metrics(current, expected, "current"),
    }
    for cap in CAPS:
        out[f"cap{cap}"] = pack_metrics(
            pack_floor(base, GROUP_LIMIT, budget=BUDGET, cap=cap),
            expected,
            f"cap{cap}",
        )
    return out


def agg(rows: list[dict], key: str) -> dict:
    """汇总文档覆盖、evidence 与 token。"""
    vals = [r[key] for r in rows]
    return {
        "n": len(vals),
        "recall": round(sum(v["recall"] for v in vals) / len(vals), 4),
        "strict": round(sum(v["strict"] for v in vals) / len(vals), 4),
        "mrr": round(sum(v["mrr"] for v in vals) / len(vals), 4),
        "n_docs": round(sum(v["n_docs"] for v in vals) / len(vals), 2),
        "n_evidence": round(sum(v["n_evidence"] for v in vals) / len(vals), 2),
        "tokens": round(sum(v["tokens"] for v in vals) / len(vals), 1),
        "max_tokens": max(v["tokens"] for v in vals),
        "over_budget_n": sum(1 for v in vals if v["tokens"] > v["budget"]),
        "floor_docs": round(sum(v["docs_with_floor"] for v in vals) / len(vals), 2),
    }


def summarize(rows: list[dict]) -> dict:
    """总表 + 分题型 + 与当前策略的文档集差异。"""
    configs = {"current": agg(rows, "current")}
    for cap in CAPS:
        configs[f"cap{cap}"] = agg(rows, f"cap{cap}")
    by_type: dict[str, dict] = {}
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[r["qtype"]].append(r)
    for qtype, items in buckets.items():
        by_type[qtype] = {"n": len(items), "current": agg(items, "current")}
        for cap in CAPS:
            by_type[qtype][f"cap{cap}"] = agg(items, f"cap{cap}")
    diffs = {
        f"current_vs_cap{cap}": sum(
            1 for r in rows if r["current"]["docs"] != r[f"cap{cap}"]["docs"]
        )
        for cap in CAPS
    }
    return {
        "n": len(rows),
        "group_limit": GROUP_LIMIT,
        "budget": BUDGET,
        "caps": CAPS,
        "configs": configs,
        "by_type": by_type,
        "doc_diffs": diffs,
    }


def render(s: dict) -> str:
    """渲染 Markdown。"""
    c = s["configs"]
    L = [
        "# 打包预算分配实验：贪心 vs 每文档保底 + 单文档上限",
        "",
        f"- 题数：{s['n']}",
        f"- group_docs={s['group_limit']}，总预算 {s['budget']}，硬上限；只改装包策略。",
        "- 当前：按文档顺序贪心装；F：每文档先保底 1 块，再在单文档 cap 内填块。",
        "",
        "| 策略 | 文档 recall | 文档 strict | MRR | 平均文档数 | "
        "平均 evidence | 平均 tokens | 最大 tokens | 超预算题数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"current": "当前贪心", **{f"cap{c}": f"保底1+cap{c}" for c in s["caps"]}}
    for key in ("current", *[f"cap{c}" for c in s["caps"]]):
        m = c[key]
        L.append(
            f"| {names[key]} | {m['recall']:.4f} | {m['strict']:.4f} | {m['mrr']:.4f} | "
            f"{m['n_docs']:.2f} | {m['n_evidence']:.2f} | {m['tokens']:.1f} | "
            f"{m['max_tokens']} | {m['over_budget_n']} |"
        )
    L += [
        "",
        "## 与当前策略对比",
        "",
    ]
    for cap in s["caps"]:
        k = f"cap{cap}"
        L.append(
            f"- {names[k]}：recall {c[k]['recall'] - c['current']['recall']:+.4f}，"
            f"strict {c[k]['strict'] - c['current']['strict']:+.4f}，"
            f"tokens {c[k]['tokens'] - c['current']['tokens']:+.1f}，"
            f"文档集不同 {s['doc_diffs'][f'current_vs_{k}']}/{s['n']} 题"
        )
    L += [
        "",
        "## 分题型 strict",
        "",
        "| 题型 | n | 当前 | " + " | ".join(f"cap{c}" for c in s["caps"]) + " |",
        "|---|---:|---:|" + "|".join("---:" for _ in s["caps"]) + "|",
    ]
    for qtype, t in s["by_type"].items():
        cells = " | ".join(f"{t[f'cap{c}']['strict']:.4f}" for c in s["caps"])
        L.append(f"| {qtype} | {t['n']} | {t['current']['strict']:.4f} | {cells} |")
    L += [
        "",
        "## 判读",
        "",
        "- 保底块的目标是让每份文档至少有一个命中块，避免硬预算把后续文档整份挤掉；",
        "- 单文档上限的目标是阻止第一份文档吃掉过多预算；",
        "- 若 strict 没有正向变化，或文档覆盖提升但 evidence 明显膨胀，则不进入产品。",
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
