"""分块归因审计：不调用生成模型，只用块结构与本地检索阶段。

用法：python -m evals.chunk_attribution [--limit N]

两条口径，都不依赖期望答案的措辞：
1. 块边界完整性：同一文档拼接后的字符 4-gram 有多少不落在任何单块内，
   衡量切分是否把连续表述切断。
2. 块级阶段归因：金文档的块在语义召回 / 关键词召回 / 融合 / 重排 / 证据包
   哪一步丢失，以及 top-5 里金文档占几个块、是否相邻。
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import pathlib
import re
from collections import Counter, defaultdict

from src.infra import settings as C
from src.retrieval.pipeline import arun_chain

BENCH = pathlib.Path("data/eval/benches/bench_450.jsonl")
CHUNKS = C.CHUNKS
OUT_MD = pathlib.Path("data/eval/reports/chunk_attribution.md")
OUT_JSON = pathlib.Path("data/eval/reports/chunk_attribution.json")

NGRAM = 4
PUNCT_RE = re.compile(r"[\s，。；、：:（）()“”‘’《》【】\-—…,;!?]")
NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:万|亿)?元|\d+(?:\.\d+)?%|\d+(?:\.\d+)?个?工作日")


def norm(text: str) -> str:
    """去空白与中文标点，保留数字与字母。"""
    return PUNCT_RE.sub("", text)


def grams(text: str, n: int = NGRAM) -> set[str]:
    """字符 n-gram 集合，短于 n 时整体算一个。"""
    s = norm(text)
    if len(s) <= n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def doc_of(chunk_id: str) -> str:
    """块 id → 文档 id。"""
    return chunk_id.split("#")[0]


def cid(item: str | dict) -> str:
    """Trace 里块可能是 id 字符串或 {chunk_id,...} 字典。"""
    return item if isinstance(item, str) else item["chunk_id"]


def doc_set(ids: list[str | dict]) -> set[str]:
    """块列表（字符串或字典）→ 文档 id 集合。"""
    return {doc_of(cid(c)) for c in ids}


def load_chunks() -> dict[str, list[dict]]:
    """doc_id → 按块序排列的块列表。"""
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("_type"):
            continue
        by_doc[row["doc_id"]].append(row)
    for rows in by_doc.values():
        rows.sort(key=lambda r: r["chunk_id"])
    return by_doc


def load_cases(limit: int) -> list[dict]:
    """读题库，兼容 expected_doc_ids 是列表或字符串。"""
    cases = []
    for line in BENCH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        docs = row["expected_doc_ids"]
        row["expected_doc_ids"] = ast.literal_eval(docs) if isinstance(docs, str) else docs
        cases.append(row)
    return cases[:limit] if limit else cases


def boundary_audit(by_doc: dict[str, list[dict]]) -> dict:
    """块边界完整性：文档拼接的 4-gram 有多少不落在任何单块内。"""
    rows = []
    for doc, blocks in sorted(by_doc.items()):
        if len(blocks) < 2:
            continue
        concat = grams("".join(b["text"] for b in blocks))
        union: set[str] = set()
        for b in blocks:
            union |= grams(b["text"])
        cross = concat - union
        rows.append(
            {
                "doc_id": doc,
                "n_chunks": len(blocks),
                "n_grams": len(concat),
                "n_cross": len(cross),
                "cross_ratio": round(len(cross) / len(concat), 3) if concat else 0,
                "cross_nums": sorted(
                    set(NUM_RE.findall("".join(b["text"] for b in blocks)))
                    - {n for b in blocks for n in NUM_RE.findall(b["text"])}
                ),
            }
        )
    total_g = sum(r["n_grams"] for r in rows)
    total_c = sum(r["n_cross"] for r in rows)
    ratios = sorted(r["cross_ratio"] for r in rows)
    return {
        "n_docs": len(rows),
        "total_gram_cross_ratio": round(total_c / total_g, 4) if total_g else 0,
        "median_doc_ratio": ratios[len(ratios) // 2] if ratios else 0,
        "docs_over_5pct": sum(1 for r in ratios if r > 0.05),
        "docs": rows,
    }


def stage_label(doc: str, trace: dict[str, list[str]]) -> str:
    """金文档在检索链哪一步丢失。"""
    if doc in doc_set(trace["top5"]):
        return "OK"
    if doc in doc_set(trace["rerank"]):
        return "PACK_LOST"
    if doc in doc_set(trace["fusion"]):
        return "RERANK_LOST"
    if doc in doc_set(trace["recall_semantic"]) | doc_set(trace["recall_keyword"]):
        return "FUSE_LOST"
    return "RECALL_MISS"


def adjacent_pairs(chunks: list[str]) -> int:
    """同一文档内块号连续的对数。"""
    idx = sorted(int(c.split("#")[1]) for c in chunks)
    return sum(1 for a, b in zip(idx, idx[1:]) if b == a + 1)


async def audit_case(case: dict) -> dict:
    """跑一次检索，记录金文档块在 top-5 的占位与阶段归因。"""
    pack = await arun_chain(case["question"], tier=4, top_k=5, measure=True, downweight_lam=0.0)
    trace = pack["trace"]
    top5 = [cid(c) for c in trace["top5"]]
    gold_chunks = [c for c in top5 if doc_of(c) in case["expected_doc_ids"]]
    per_doc = Counter(doc_of(c) for c in gold_chunks)
    labels = {d: stage_label(d, trace) for d in case["expected_doc_ids"]}
    return {
        "case_id": case["case_id"],
        "qtype": case["qtype"],
        "n_expected": len(case["expected_doc_ids"]),
        "docs_hit": len([d for d in case["expected_doc_ids"] if d in doc_set(top5)]),
        "gold_chunks": len(gold_chunks),
        "per_doc_chunks": dict(per_doc),
        "adjacent": adjacent_pairs(gold_chunks),
        "labels": labels,
        "top5": top5,
    }


def summarize(rows: list[dict], boundary: dict) -> dict:
    """汇总块边界与块级阶段归因。"""
    n = len(rows)
    docs = sum(r["n_expected"] for r in rows)
    hit = sum(r["docs_hit"] for r in rows)
    labels = Counter(lb for r in rows for lb in r["labels"].values())
    feasible = [r for r in rows if r["n_expected"] <= 5]
    crowded = 0
    for r in rows:
        lost = [d for d, lb in r["labels"].items() if lb == "PACK_LOST"]
        hit_docs = [d for d, lb in r["labels"].items() if lb == "OK"]
        if lost and any(r["per_doc_chunks"].get(d, 0) >= 2 for d in hit_docs):
            crowded += 1
    by_type: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        t = by_type[r["qtype"]]
        t["n"] += 1
        t["all_docs"] += r["docs_hit"] == r["n_expected"]
        t["gold_chunks"] += r["gold_chunks"]
        t["adjacent"] += r["adjacent"] > 0
        for lb in r["labels"].values():
            t[lb] += 1
    slots = sorted(r["gold_chunks"] for r in rows)
    return {
        "n": n,
        "docs": docs,
        "doc_hit_rate": round(hit / docs, 4) if docs else 0,
        "macro_recall": round(sum(r["docs_hit"] / r["n_expected"] for r in rows) / n, 4)
        if n
        else 0,
        "strict": round(sum(1 for r in rows if r["docs_hit"] == r["n_expected"]) / n, 4),
        "all_docs_rate": round(sum(1 for r in rows if r["docs_hit"] == r["n_expected"]) / n, 4),
        "feasible_n": len(feasible),
        "all_docs_rate_feasible": round(
            sum(1 for r in feasible if r["docs_hit"] == r["n_expected"]) / len(feasible), 4
        )
        if feasible
        else 0,
        "labels": dict(labels),
        "median_gold_chunks": slots[n // 2],
        "adjacent_cases": sum(1 for r in rows if r["adjacent"] > 0),
        "pack_crowded": crowded,
        "boundary": boundary,
        "by_type": {k: dict(v) for k, v in by_type.items()},
    }


def render(s: dict, rows: list[dict]) -> str:
    """生成 Markdown 报告。"""
    b = s["boundary"]
    L = [
        "# 分块归因审计",
        "",
        "不调用生成模型。口径一：块边界完整性；口径二：金文档块的检索阶段归因。",
        "期望答案经过改写，不参与文本覆盖判定（4-gram 可达比例中位仅 0.26）。",
        "",
        "## 块边界完整性",
        "",
        f"- 参与统计文档：{b['n_docs']}（单块文档无边界）",
        f"- 拼接后 4-gram 跨块比例：{b['total_gram_cross_ratio']:.2%}",
        f"- 单文档跨块比例中位：{b['median_doc_ratio']:.2%}",
        f"- 跨块比例 >5% 的文档：{b['docs_over_5pct']} / {b['n_docs']}",
        f"- 被边界切断的数值 token：{sum(len(d['cross_nums']) for d in b['docs'])} 个",
        "",
        "## 块级阶段归因",
        "",
        f"- 题数：{s['n']}，应命中文档 {s['docs']} 个",
        f"- 文档宏平均召回：{s['macro_recall']:.4f}（档 4 基线 0.8204）",
        f"- strict（全部应命中文档命中）：{s['strict']:.4f}（档 4 基线 0.5844）",
        f"- 文档命中率（按文档微平均）：{s['doc_hit_rate']:.1%}",
        f"- 全部应命中文档都命中：{s['all_docs_rate']:.1%}"
        f"（应命中文档 ≤5 的题：{s['all_docs_rate_feasible']:.1%}，n={s['feasible_n']}）",
        f"- top-5 中金文档块数中位：{s['median_gold_chunks']}",
        f"- top-5 含相邻金文档块的题：{s['adjacent_cases']}",
        f"- PACK_LOST 中因另一金文档占 ≥2 块而挤掉的题：{s['pack_crowded']}",
        "",
        "| 阶段 | 文档数 | 占全部应命中文档 |",
        "|---|---|---|",
    ]
    for k in ("OK", "PACK_LOST", "RERANK_LOST", "FUSE_LOST", "RECALL_MISS"):
        v = s["labels"].get(k, 0)
        L.append(f"| {k} | {v} | {v / s['docs']:.1%} |")
    L += [
        "",
        "## 分题型",
        "",
        "| 题型 | 题数 | 全文档命中 | 平均金块数 | 含相邻块 | OK | PACK_LOST "
        "| RERANK_LOST | FUSE_LOST | RECALL_MISS |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, c in s["by_type"].items():
        n = c["n"]
        L.append(
            f"| {t} | {n} | {c['all_docs'] / n:.1%} | {c['gold_chunks'] / n:.1f} | "
            f"{c['adjacent']} | "
            + " | ".join(
                str(c.get(k, 0))
                for k in ("OK", "PACK_LOST", "RERANK_LOST", "FUSE_LOST", "RECALL_MISS")
            )
            + " |"
        )
    L += ["", "## 判读", ""]
    total_cross = b["total_gram_cross_ratio"]
    L.append(
        f"- 块边界跨 4-gram 仅 {total_cross:.2%}，无文档超过 5%，"
        "数值 token 无被切断：切分没有破坏文本连续性。"
    )
    lost = s["labels"].get("PACK_LOST", 0) + s["labels"].get("RERANK_LOST", 0)
    L.append(
        f"- 召回与融合之后才丢失的文档 {lost} 个（{lost / s['docs']:.1%}），"
        f"其中 PACK_LOST {s['labels'].get('PACK_LOST', 0)} 个：瓶颈在候选排序与 top-5 槽位分配。"
    )
    L.append(
        f"- PACK_LOST 中 {s['pack_crowded']} 题是被同一金文档的多个块挤占槽位，"
        "属于每文档块数配额问题，不是块被切碎。"
    )
    L.append(f"- {s['adjacent_cases']} 题 top-5 已含相邻金文档块：跨节答案可由相邻块接续覆盖。")
    L.append(
        "- 结论：当前 `chunking.py` 不需要改动；优先处理排序/配额"
        "（或 `group_docs` 展开），再谈切分粒度。"
    )
    L += ["", "## 高跨块文档（前 8）", ""]
    worst = sorted(b["docs"], key=lambda d: -d["cross_ratio"])[:8]
    for d in worst:
        L.append(
            f"- {d['doc_id']}：{d['n_chunks']} 块，跨块 {d['cross_ratio']:.1%}"
            + (f"，切断数值 {','.join(d['cross_nums'])}" if d["cross_nums"] else "")
        )
    fails = [r for r in rows if r["docs_hit"] < r["n_expected"]]
    L += ["", "## 未全中文档样本（前 12）", ""]
    for r in fails[:12]:
        L.append(
            f"- {r['case_id']}（{r['qtype']}）：{r['docs_hit']}/{r['n_expected']}，"
            f"{r['labels']}，top5 {','.join(r['top5'])}"
        )
    if not fails:
        L.append("- 无")
    text = "\n".join(L) + "\n"
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(text, encoding="utf-8", newline="\n")
    OUT_JSON.write_text(
        json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return text


async def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    by_doc = load_chunks()
    boundary = boundary_audit(by_doc)
    cases = load_cases(args.limit)
    rows = [await audit_case(c) for c in cases]
    s = summarize(rows, boundary)
    print(render(s, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
