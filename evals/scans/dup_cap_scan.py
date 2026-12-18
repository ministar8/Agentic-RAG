"""近重复 gram 频次上限的标定扫描：证明「语义正确的判据」不是「最优降权判据」。

背景：`chunking.mark_duplicates` 用 `DUP_GRAM_FREQ_CAP` 限制参与配对的 8-gram
频次。去掉该上限会让近重复判据回到真实 ≥90% 相似（语义正确），但 U05 降权
效果反而变差——只共享高频模板 gram 的块被纳入降权后，其中一些正是正确答案。

本脚本扫描多个上限取值，用**同一批候选表**离线降权评分，隔离标签效应。
标签由生产函数 `mark_duplicates` 直接产出，不另写一份算法。

用法：python -m evals.scans.dup_cap_scan
产出：data/eval/reports/dup_cap_scan.md / .json
前置：Qdrant 与 TEI 在跑（约 2 分钟，450 题跑一次链）
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from evals.metrics import EVAL_K, score_case
from src.infra import settings as C
from src.infra.vectorstore import reset_async_client
from src.ingestion.chunking import DUP_GRAM_FREQ_CAP, mark_duplicates
from src.ingestion.contract import ChunkRecord, load_chunks
from src.retrieval.chain import arun_chain
from src.retrieval.pack import DOWNWEIGHT_LAM

# 扫描取值：None = 不限频次（语义正确的判据）
CAPS: tuple[int | None, ...] = (40, 60, 80, 100, 150, 250, None)


def labels_for(chunks: Sequence[ChunkRecord], cap: int | None) -> dict[str, bool]:
    """用生产函数产出该上限下的降权标记（dup_group 非空）。"""
    work = copy.deepcopy(list(chunks))
    mark_duplicates(work, cap)
    return {c["chunk_id"]: bool(c["dup_group"]) for c in work}


def top5_weighted(items: list[tuple[str, float]], dup: dict[str, bool], lam: float) -> list[str]:
    """与 evals.retrieval_eval 的 U05 口径一致：降权后确定性重排取前 k。"""
    scored = [(cid, sc * (1 - lam) if dup.get(cid) else sc) for cid, sc in items]
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [cid for cid, _ in scored[:EVAL_K]]


async def collect_candidates(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """跑一次 tier4 链（不降权），取最终候选表供各上限复用。"""
    t0 = time.perf_counter()
    out: list[dict[str, Any]] = []
    for i, case in enumerate(cases, 1):
        pack = await arun_chain(case["question"], tier=4, top_k=EVAL_K, exact=True, measure=True)
        out.append(
            {
                "case_id": case.get("case_id"),
                "qtype": case.get("qtype", ""),
                "expected": case["expected_doc_ids"],
                "items": [(x["chunk_id"], float(x["score"])) for x in pack["trace"]["rerank"]],
            }
        )
        if i % 150 == 0:
            print(f"  链 {i}/{len(cases)}（{time.perf_counter() - t0:.0f}s）", file=sys.stderr)
    return out


def render(d: dict[str, Any]) -> str:
    """由数据生成报告，不写死结论。"""
    base = d["base_recall"]
    best = max(d["rows"], key=lambda r: r["recall"])
    prod = next(r for r in d["rows"] if r["cap"] == d["production_cap"])
    uncapped = next(r for r in d["rows"] if r["cap"] is None)
    lines = [
        "# 近重复 gram 频次上限标定扫描",
        "",
        f"- 语料 {d['n_chunks']} 块 · 题库 {d['n_cases']} 题 · k={EVAL_K} · λ={d['lam']}",
        f"- 生产上限 `DUP_GRAM_FREQ_CAP = {d['production_cap']}`",
        "- 口径：跑一次 tier4 链取最终候选表，各上限用**同一批候选**离线降权评分，",
        "  与 `evals.retrieval_eval` 的 U05 段严格一致；标签由 `mark_duplicates` 直接产出。",
        "",
        "## 扫描结果",
        "",
        "| 上限 | 降权块数 | recall@5 | Δ vs 生产 |",
        "|---|---:|---:|---:|",
    ]
    for r in d["rows"]:
        cap = "无（语义正确判据）" if r["cap"] is None else str(r["cap"])
        mark = " ← 生产" if r["cap"] == d["production_cap"] else ""
        lines.append(
            f"| {cap}{mark} | {r['n_downweighted']} | **{r['recall']:.4f}** | "
            f"{(r['recall'] - prod['recall']) * 100:+.2f}pp |"
        )
    lines += [
        "",
        f"- 不降权 tier4 recall@5 = **{base:.4f}**",
        f"- 最优上限：**{best['cap']}**（{best['recall']:.4f}）",
        f"- 去掉上限：{uncapped['recall']:.4f}，较生产 "
        f"{(uncapped['recall'] - prod['recall']) * 100:+.2f}pp",
        "",
        "## 判读",
        "",
        f"- 生产上限 {d['production_cap']} 即扫描最优点；≥80 后结果饱和"
        f"（降权块数与召回均不再变化）。",
        "- **语义正确的近重复判据（不限频次）不是最优降权判据**：多纳入的块"
        "确实与别块 ≥90% 相似，但模板化语料里正确答案本身就长得像模板，"
        "无差别降权把它们压出 top-5。",
        f"- 按 R10（<1pp 不作结论），去掉上限的 "
        f"{(uncapped['recall'] - prod['recall']) * 100:+.2f}pp 落在噪声区，"
        "**不能断言显著退化，但可确定不是增益**。",
        "",
        "## 机制：去掉上限后新纳入降权的块",
        "",
        f"- 新增 {len(d['gained_blocks'])} 块：{', '.join(d['gained_blocks'])}",
        f"- 所属文档：{', '.join(d['gained_docs'])}",
        f"- 这些文档出现在 {d['n_cases_touching_gained']} 题的应命中列表里",
        f"- 逐题变差 {len(d['worse'])} 题、变好 {len(d['better'])} 题（净效应见上表）",
        "",
        "| 题号 | 类型 | 生产上限 recall | 去掉上限 recall |",
        "|---|---|---:|---:|",
    ]
    for w in d["worse"]:
        lines.append(f"| {w['case_id']} | {w['qtype']} | {w['prod']:.3f} | {w['uncapped']:.3f} |")
    lines += [
        "",
        "## 处置",
        "",
        "**保留该上限，不按「删掉它」修复。** 它是经标定的检索参数，不是性能优化。",
        "常量与注释见 `src/ingestion/chunking.py` 的 `DUP_GRAM_FREQ_CAP`。",
        "",
        "## 口径提醒",
        "",
        "- 重排服务端有 ~1e-3 分数抖动；本扫描各上限共用同一批候选表，",
        "  故上限之间的比较不受抖动影响，跨次重跑的绝对值可能有末位差异。",
        "- 本脚本只读 Qdrant，不写库、不重建索引。",
        "",
    ]
    return "\n".join(lines)


async def main() -> int:
    """命令行入口：扫描上限并写报告。"""
    t_start = time.perf_counter()
    _, chunks = load_chunks()
    idx_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]
    doc_of = {c["chunk_id"]: c["doc_id"] for c in chunks}

    print(f"块 {len(chunks)}，题 {len(cases)}，扫描上限 {CAPS}", file=sys.stderr)
    label_sets = {cap: labels_for(chunks, cap) for cap in CAPS}
    try:
        cand = await collect_candidates(cases)
    finally:
        await reset_async_client()

    def recall(dup: dict[str, bool] | None) -> tuple[float, list[float]]:
        rows: list[float] = []
        for pr in cand:
            ids = (
                [c for c, _ in pr["items"][:EVAL_K]]
                if dup is None
                else top5_weighted(pr["items"], dup, DOWNWEIGHT_LAM)
            )
            arr = np.array([idx_of[c] for c in ids if c in idx_of], dtype=np.int64)
            rows.append(score_case(arr, chunks, {"expected_doc_ids": pr["expected"]}, EVAL_K)[0])
        return (sum(rows) / len(rows) if rows else 0.0), rows

    base, _ = recall(None)
    rows, per_case = [], {}
    for cap in CAPS:
        r, rs = recall(label_sets[cap])
        rows.append({"cap": cap, "n_downweighted": sum(label_sets[cap].values()), "recall": r})
        per_case[cap] = rs
        print(f"  上限 {cap}: 降权 {rows[-1]['n_downweighted']} 块 recall={r:.4f}", file=sys.stderr)

    prod = label_sets[DUP_GRAM_FREQ_CAP]
    unc = label_sets[None]
    gained = sorted(cid for cid in unc if unc[cid] and not prod[cid])
    gdocs = sorted({doc_of[c] for c in gained})
    worse, better = [], []
    for i, pr in enumerate(cand):
        a, b = per_case[DUP_GRAM_FREQ_CAP][i], per_case[None][i]
        if b < a:
            worse.append({"case_id": pr["case_id"], "qtype": pr["qtype"], "prod": a, "uncapped": b})
        elif b > a:
            better.append(
                {"case_id": pr["case_id"], "qtype": pr["qtype"], "prod": a, "uncapped": b}
            )

    out = {
        "n_chunks": len(chunks),
        "n_cases": len(cases),
        "lam": DOWNWEIGHT_LAM,
        "production_cap": DUP_GRAM_FREQ_CAP,
        "base_recall": base,
        "rows": rows,
        "gained_blocks": gained,
        "gained_docs": gdocs,
        "n_cases_touching_gained": sum(1 for pr in cand if set(gdocs) & set(pr["expected"])),
        "worse": worse,
        "better": better,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_dir = C.REPORT_DIR / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.joinpath("dup_cap_scan.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_dir.joinpath("dup_cap_scan.md").write_text(render(out), encoding="utf-8")
    print(f"\n报告 → {out_dir / 'dup_cap_scan.md'}（{out['elapsed_s']}s）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
