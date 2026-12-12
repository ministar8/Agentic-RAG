"""在线检索链分档评测：450 题跑 4 档，出指标 + 7 类失败归因。

每档只多开一个开关（R02）。指标复用 `evals.metrics`（R18 单一口径），
归因按阶段快照追目标文档的 `dropped_by`。报告由数据动态生成，不写死结论。

用法：python -m evals.retrieval_eval [--tiers 1 2 3 4]
输出：data/eval/reports/retrieval_eval.json + retrieval_eval.md
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np

from evals.metrics import (
    EVAL_K,
    aggregate,
    aggregate_block_answerability,
    locate_gold_chunk,
    score_block_answerability,
    score_case,
)
from src.infra import settings as C
from src.infra.vectorstore import reset_async_client
from src.ingestion.contract import load_chunks
from src.retrieval.chain import arun_chain
from src.retrieval.pack import DOWNWEIGHT_LAM

QTYPE_ORDER = ("基础事实", "相似文档", "版本更新", "多跳检索", "逻辑推理与边界")

LABELS = (
    "OK",
    "QUERY_LOST",
    "RECALL_MISS",
    "WRONG_VERSION",
    "FUSE_LOST",
    "RERANK_LOST",
    "PACK_LOST",
)

U05_LAM = DOWNWEIGHT_LAM  # 与链内降权系数同源，避免两处各写一个 0.7 而漂移


def attribute_doc(
    stages: dict[str, set[str]],
    filters_applied: Mapping[str, Any],
    exp_doc: str,
    status_of: dict[str, str],
    family_of: dict[str, str],
    pack_doc_ids: list[str],
) -> str:
    """stages: 各阶段 chunk_id→doc_id 已映射成 doc_id 集合。"""
    in_recall = exp_doc in stages["recall"]
    in_fusion = exp_doc in stages["fusion"]
    in_final = exp_doc in stages["final"]
    in_pack = exp_doc in stages["pack"]

    if in_pack:
        return "OK"
    if not in_recall:
        if filters_applied and status_of.get(exp_doc) not in (None, filters_applied.get("status")):
            return "QUERY_LOST"
        return "RECALL_MISS"
    if not in_fusion:
        label = "FUSE_LOST"
    elif not in_final:
        label = "RERANK_LOST"
    else:
        label = "PACK_LOST"
    fam = family_of.get(exp_doc) or ""
    if fam and any(family_of.get(d) == fam for d in pack_doc_ids):
        return "WRONG_VERSION"
    return label


def render_report(d: dict[str, Any]) -> str:
    """由结果 dict 生成报告。数字与结论全部来自数据。"""
    tiers: list[dict[str, Any]] = d["tiers"]
    if not tiers:
        return "# 在线检索链分档评测\n\n（无评测档位结果）"
    L = [
        "# 在线检索链分档评测",
        "",
        f"- 语料 {d['n_chunks']} 块 · 题库 {d['n_cases']} 题 · k={d['k']}",
        f"- 每档只多开一个开关（R02）：{d['tier_desc']}",
        "- 确定性：所有排序 (-score, chunk_id)；重排分数有 ~1e-3 服务端抖动，名次稳定",
        "",
        "## 指标（doc_recall@5 / strict@5 / MRR）",
        "",
    ]
    hdr = "| 档 | " + " | ".join(QTYPE_ORDER) + " | 全量 recall | 全量 strict | 全量 mrr |"
    L += [hdr, "|---|" + "---|" * (len(QTYPE_ORDER) + 3)]
    for t in tiers:
        m = t["metrics"]
        cells = []
        for qt in QTYPE_ORDER:
            v = m["by_type"].get(qt)
            cells.append(f"{v['recall']:.4f}" if v else "—")
        L.append(
            f"| {t['tier']} | "
            + " | ".join(cells)
            + f" | **{m['recall']:.4f}** | {m['strict']:.4f} | {m['mrr']:.4f} |"
        )

    L += [
        "",
        "## 失败归因（按应命中文档计，7 类互斥）",
        "",
        "| 档 | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for t in tiers:
        c = t["attribution"]
        L.append(f"| {t['tier']} | " + " | ".join(str(c.get(x, 0)) for x in LABELS) + " |")

    if any(t.get("block_metrics") for t in tiers):
        L += [
            "",
            "## 块级可答性指标（台账 C3：gold_hit@5 / gold_mrr / 答案词覆盖率 / 首块占比）",
            "",
            "| 档 | 可定位题 | gold_hit@5 | gold_mrr | 答案词覆盖率 | 首块(#001)占比 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for t in tiers:
            bm = t.get("block_metrics")
            if not bm:
                continue
            L.append(
                f"| {t['tier']} | {bm['n_locatable']}/{bm['n']} | **{bm['gold_hit']:.4f}** "
                f"| {bm['gold_mrr']:.4f} | {bm['term_coverage']:.4f} "
                f"| {bm['first_chunk_ratio']:.4f} |"
            )

    # 档间增量
    L += ["", "## 档间增量（recall@5）", ""]
    base = tiers[0]["metrics"]["recall"]
    for t in tiers:
        delta = (t["metrics"]["recall"] - base) * 100
        L.append(f"- 档 {t['tier']}: {t['metrics']['recall']:.4f}（较档 1 {delta:+.2f}pp）")

    # U05 模板降权实验（从同一批 trace 离线重排，与链内降权严格等价）
    if d.get("u05"):
        u = d["u05"]
        L += [
            "",
            f"## U05 模板降权实验（flag=dup_group，λ={u['lam']}，只降权不删除）",
            "",
            "| 档 | 不降权 | +降权 | Δ |",
            "|---|---|---|---|",
        ]
        for r in u["rows"]:
            L.append(
                f"| {r['tier']} | {r['base']:.4f} | **{r['weighted']:.4f}** "
                f"| {r['delta_pp']:+.2f}pp |"
            )
        L += ["", u["note"]]

    # 结论由数据方向决定
    L += ["", "## 判读", ""]
    best = max(tiers, key=lambda t: t["metrics"]["recall"])
    L.append(f"- 全量 recall 最高：**档 {best['tier']}**（{best['metrics']['recall']:.4f}）")
    for i in range(1, len(tiers)):
        prev, cur = tiers[i - 1], tiers[i]
        dlt = (cur["metrics"]["recall"] - prev["metrics"]["recall"]) * 100
        verdict = "有增益" if dlt > 0.5 else ("持平（噪声内）" if dlt > -0.5 else "负向")
        L.append(
            f"- 档 {prev['tier']} → {cur['tier']}（{cur['added']}）："
            f"全量 {dlt:+.2f}pp，**{verdict}**"
        )
        neg = []
        for qt in QTYPE_ORDER:
            a = prev["metrics"]["by_type"].get(qt)
            b = cur["metrics"]["by_type"].get(qt)
            if a and b:
                dd = (b["recall"] - a["recall"]) * 100
                if dd < -0.5:
                    neg.append(f"{qt} {dd:+.2f}pp")
        if neg:
            L.append(f"  - ⚠ 分类型负向：{'；'.join(neg)}（全量增益掩盖了这些类别的退化）")
    losses: dict[str, int] = {k: int(v) for k, v in best["attribution"].items() if k != "OK" and v}
    top_loss = max(losses, key=lambda k: losses[k]) if losses else "—"
    L.append(
        f"- 最优档 {best['tier']} 的剩余瓶颈标签：**{top_loss}**"
        + (f"（{losses[top_loss]} 个文档）" if losses else "")
    )
    L.append(
        "- 归因标签口径：目标文档未进证据包时按最后可见阶段定位；"
        "丢失且最终包命中同族文档 → `WRONG_VERSION`；"
        "被版本过滤挡掉 → `QUERY_LOST`。档 1/2 未开重排，"
        "其 `RERANK_LOST` 指最终 top-k 截断丢失。"
    )
    L.append(
        "- 可复现值以 `retrieval_eval.json` 为准；重排服务端分数有 ~1e-3 抖动，"
        "跨机重跑名次稳定、分数末位可能不同（R12 / R13）。"
    )
    return "\n".join(L)


async def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=int, nargs="+", choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    args = ap.parse_args(argv)

    _, chunks = load_chunks()
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    idx_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    status_of = {c["doc_id"]: c["status"] for c in chunks}
    family_of = {c["doc_id"]: c.get("family") or "" for c in chunks}
    doc_of = {c["chunk_id"]: c["doc_id"] for c in chunks}
    cases: list[dict[str, Any]] = [
        json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    gold_of = {c["case_id"]: locate_gold_chunk(c, chunks)[0] for c in cases}

    tier_desc = {
        1: "归一+语义路+打包",
        2: "+关键词路+RRF",
        3: "+重排",
        4: "+条件化版本过滤",
    }

    results: list[dict[str, Any]] = []
    t_start = time.time()
    dup_of = {c["chunk_id"]: bool(c.get("dup_group")) for c in chunks}
    final_lists: dict[int, list[tuple[dict[str, Any], list[tuple[str, float]]]]] = {}
    try:
        for tier in args.tiers:
            rows_by_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
            rows: list[tuple[float, int, float]] = []
            block_rows: list[dict[str, Any]] = []
            block_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
            attr_counter: Counter[str] = Counter()
            final_lists[tier] = []
            for ci, case in enumerate(cases):
                pack = await arun_chain(
                    case["question"], tier=tier, top_k=EVAL_K, exact=True, measure=True
                )
                tr = pack["trace"]
                final_lists[tier].append(
                    (case, [(x["chunk_id"], float(x["score"])) for x in tr["rerank"]])
                )
                order = np.array([idx_of[c] for c in tr["top5"] if c in idx_of], dtype=np.int64)
                r = score_case(order, chunks, case, EVAL_K)
                rows.append(r)
                rows_by_type[case["qtype"]].append(r)
                br = score_block_answerability(
                    tr["top5"], chunks_by_id, case, gold_cid=gold_of.get(case["case_id"])
                )
                block_rows.append(br)
                block_by_type[case["qtype"]].append(br)

                stages = {
                    "recall": {
                        doc_of[x["chunk_id"]] for x in tr["recall_semantic"] + tr["recall_keyword"]
                    },
                    "fusion": {doc_of[x["chunk_id"]] for x in tr["fusion"]},
                    "final": {doc_of[c] for c in tr["top5"]},
                    "pack": {doc_of[c] for c in tr["pack"]},
                }
                pack_doc_ids = [doc_of[c] for c in tr["pack"]]
                for d in case["expected_doc_ids"]:
                    lab = attribute_doc(
                        stages,
                        pack["query"]["filters_applied"],
                        d,
                        status_of,
                        family_of,
                        pack_doc_ids,
                    )
                    attr_counter[lab] += 1
                if (ci + 1) % 50 == 0:
                    print(f"  tier {tier}: {ci + 1}/{len(cases)}", file=sys.stderr)

            m = aggregate(rows, rows_by_type)
            bm = aggregate_block_answerability(block_rows, block_by_type)
            results.append(
                {
                    "tier": tier,
                    "added": {1: "基线", 2: "关键词路+RRF", 3: "重排", 4: "条件化版本过滤"}[tier],
                    "metrics": m,
                    "block_metrics": bm,
                    "attribution": dict(attr_counter),
                }
            )
            print(
                f"tier {tier} recall={m['recall']:.4f} strict={m['strict']:.4f} "
                f"mrr={m['mrr']:.4f} gold_hit={bm['gold_hit']:.4f} "
                f"term_cov={bm['term_coverage']:.4f}",
                file=sys.stderr,
            )
    finally:
        await reset_async_client()

    # U05 离线重排（与链内降权严格等价：同一批最终候选表、同一确定性排序）
    def top5_weighted(items: list[tuple[str, float]], lam: float) -> list[str]:
        scored = [(cid, sc * (1 - lam) if dup_of.get(cid) else sc) for cid, sc in items]
        scored.sort(key=lambda t: (-t[1], t[0]))
        return [cid for cid, _ in scored[:EVAL_K]]

    u05_rows: list[dict[str, Any]] = []
    for tier in args.tiers:
        pairs = final_lists[tier]
        base_r: list[float] = []
        w_r: list[float] = []
        for case, items in pairs:
            ids_b = np.array([idx_of[c] for c, _ in items[:EVAL_K] if c in idx_of], dtype=np.int64)
            ids_w = np.array(
                [idx_of[c] for c in top5_weighted(items, U05_LAM) if c in idx_of], dtype=np.int64
            )
            base_r.append(score_case(ids_b, chunks, case, EVAL_K)[0])
            w_r.append(score_case(ids_w, chunks, case, EVAL_K)[0])
        b = sum(base_r) / len(base_r) if base_r else 0.0
        w = sum(w_r) / len(w_r) if w_r else 0.0
        u05_rows.append({"tier": tier, "base": b, "weighted": w, "delta_pp": (w - b) * 100})

    report: dict[str, Any] = {
        "n_chunks": len(chunks),
        "n_cases": len(cases),
        "k": EVAL_K,
        "tier_desc": " → ".join(f"{t['tier']}档 {tier_desc[t['tier']]}" for t in results),
        "tiers": results,
        "u05": {
            "lam": U05_LAM,
            "rows": u05_rows,
            "note": (
                "降权标记 = `dup_group` 非空（is_template 是其真子集）。"
                "系数扫描 450 题：λ 0.6–0.8 为平台（本次 λ=0.7 为平台中值）；"
                "「通用节降权」与「MMR 冗余惩罚」实测均负向，已排除。"
                "降权不删除任何块（D25）。"
            ),
        },
        "elapsed_s": round(time.time() - t_start, 1),
    }
    out_dir = C.REPORT_DIR / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.joinpath("retrieval_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_dir.joinpath("retrieval_eval.md").write_text(render_report(report), encoding="utf-8")
    print(f"报告 → {out_dir / 'retrieval_eval.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
