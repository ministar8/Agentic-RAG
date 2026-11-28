"""BM25 参数小网格标定（k1 × b）：只测关键词路，不碰 Qdrant / TEI。

为什么可以离线扫：`fuse()` 的 RRF 只用 rank（`1/(k+rank)`），BM25 参数对下游的
全部影响都经由「关键词路返回的 chunk_id 名次表」传递。因此本扫描测两件事：
  1) 关键词路自身能力（doc_recall@5 / doc_recall@20 / MRR@5）随 k1、b 怎么变；
  2) 名次表相对生产默认（k1=1.5 / b=0.75）的稳定性——集合一致率、名次位移。
第 2 项直接决定下游动不动：top-20 集合与名次完全一致时，融合与重排逐位不变。

为什么不做完整链：档 1 已含语义路，档 2/3/4 还要 Qdrant + TEI。本脚本是
「参数层面的标定」，不是对档 2/4 的替代——服务起来后仍应跑
`python -m evals.retrieval_eval --tiers 2 4` 做端到端复核。

用法：python -m evals.bm25_param_scan
产出：data/eval/reports/bm25_param_scan.json / .md
前置：无（纯标准库，零网络、零容器）
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import numpy as np

from evals.metrics import EVAL_K, score_case
from src.infra import settings as C
from src.ingestion.contract import load_chunks
from src.retrieval.bm25 import BM25Index
from src.retrieval.normalize import normalize
from src.retrieval.pipeline import RECALL_K, RRF_K

# 小网格：两端取值覆盖可用区间，中点是生产默认
K1S: tuple[float, ...] = (1.2, 1.5, 2.0)
BS: tuple[float, ...] = (0.5, 0.75, 1.0)
PROD_K1, PROD_B = BM25Index.K1, BM25Index.B


def build_index(chunks: list[dict], k1: float, b: float) -> BM25Index:
    """按 (k1, b) 建一次关键词索引；建库口径与生产 `_bm25()` 一致。"""
    idx = BM25Index([(c["chunk_id"], c["text"]) for c in chunks])
    idx.K1 = k1
    idx.B = b
    return idx


def keyword_queries(cases: list[dict]) -> list[str]:
    """复刻 `recall_keyword()` 的检索串：归一文本 + 扩展词拼接。"""
    out = []
    for case in cases:
        norm = normalize(case["question"])
        q = norm["normalized"]
        if norm["expanded_terms"]:
            q = q + " " + " ".join(norm["expanded_terms"])
        out.append(q)
    return out


def score_lists(
    ids_by_case: list[list[str]], idx_of: dict[str, int], chunks: list[dict], cases: list[dict]
) -> dict:
    """按 `evals.metrics` 的单一口径算关键词路指标（k=5 与 k=20 各一份）。"""
    rows5, rows20 = [], []
    by_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for ids, case in zip(ids_by_case, cases):
        arr5 = np.array([idx_of[c] for c in ids[:EVAL_K]], dtype=np.int64)
        arr20 = np.array([idx_of[c] for c in ids[:RECALL_K]], dtype=np.int64)
        r5 = score_case(arr5, chunks, case, EVAL_K)
        r20 = score_case(arr20, chunks, case, RECALL_K)
        rows5.append(r5)
        rows20.append(r20[0])
        by_type[case["qtype"]].append(r5)

    def mean(items: list) -> float:
        return float(sum(items) / len(items)) if items else float("nan")

    def mean_recall(items: list[tuple[float, int, float]]) -> float:
        return float(sum(x[0] for x in items) / len(items)) if items else float("nan")

    return {
        "recall5": mean([x[0] for x in rows5]),
        "strict5": mean([x[1] for x in rows5]),
        "mrr5": mean([x[2] for x in rows5]),
        "recall20": mean(rows20),
        "by_type": {t: mean_recall(v) for t, v in by_type.items()},
        "per_case_recall5": [x[0] for x in rows5],
    }


def stability(ids_by_case: list[list[str]], prod_ids: list[list[str]]) -> dict:
    """名次表相对默认的稳定性；同时量化对 RRF 的注入量变化。"""
    same_list = 0
    jacc: list[float] = []
    shifts: list[int] = []
    max_shift = 0
    rrf_delta: list[float] = []
    for ids, prod in zip(ids_by_case, prod_ids):
        cur, base = ids[:RECALL_K], prod[:RECALL_K]
        if cur == base:
            same_list += 1
        s_cur, s_base = set(cur), set(base)
        jacc.append(len(s_cur & s_base) / len(s_cur | s_base) if (s_cur | s_base) else 1.0)
        pos_cur = {c: i for i, c in enumerate(cur, 1)}
        pos_base = {c: i for i, c in enumerate(base, 1)}
        common = s_cur & s_base
        ds = [abs(pos_cur[c] - pos_base[c]) for c in common]
        if ds:
            shifts.extend(ds)
            max_shift = max(max_shift, max(ds))
        # RRF 注入量变化：关键词路对融合分的贡献 = Σ 1/(k+rank)，拆成丢/得/位移三项
        lost = sum(1.0 / (RRF_K + pos_base[c]) for c in s_base - s_cur)
        gained = sum(1.0 / (RRF_K + pos_cur[c]) for c in s_cur - s_base)
        shifted = sum(abs(1.0 / (RRF_K + pos_cur[c]) - 1.0 / (RRF_K + pos_base[c])) for c in common)
        rrf_delta.append(lost + gained + shifted)

    return {
        "n_identical": same_list,
        "jaccard": float(sum(jacc) / len(jacc)) if jacc else 1.0,
        "mean_shift": float(sum(shifts) / len(shifts)) if shifts else 0.0,
        "max_shift": max_shift,
        "mean_rrf_delta": float(sum(rrf_delta) / len(rrf_delta)) if rrf_delta else 0.0,
    }


def render(d: dict) -> str:
    """由数据生成报告，不把结论写死。"""
    prod = next(r for r in d["rows"] if (r["k1"], r["b"]) == (PROD_K1, PROD_B))
    L = [
        "# BM25 参数标定扫描（k1 × b，关键词路）",
        "",
        f"- 语料 {d['n_chunks']} 块 · 题库 {d['n_cases']} 题 · 关键词路召回 {RECALL_K} 条",
        f"- 生产默认：k1={PROD_K1} / b={PROD_B}；网格 k1∈{list(K1S)}、b∈{list(BS)}",
        "- 口径：统一复用 `evals.metrics.score_case`；本扫描只跑关键词路，不涉及"
        "语义路、融合、重排、装包（详见文末「能证明什么、不能证明什么」）。",
        "",
        "## 关键词路自身指标",
        "",
        "| k1 | b | recall@5 | Δ 默认 | 逐题 好/差 | recall@20 | Δ 默认 | MRR@5 | Δ 默认 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["rows"]:
        mark = " ← 生产" if (r["k1"], r["b"]) == (PROD_K1, PROD_B) else ""
        L.append(
            f"| {r['k1']}{mark} | {r['b']} | **{r['recall5']:.4f}** | "
            f"{(r['recall5'] - prod['recall5']) * 100:+.2f}pp | "
            f"{r['n_better']}/{r['n_worse']} | {r['recall20']:.4f} | "
            f"{(r['recall20'] - prod['recall20']) * 100:+.2f}pp | {r['mrr5']:.4f} | "
            f"{(r['mrr5'] - prod['mrr5']) * 100:+.2f}pp |"
        )

    L += [
        "",
        "## 名次表稳定性（决定下游是否会动）",
        "",
        "| k1 | b | 前 20 名逐位相同 | 集合 Jaccard | 平均名次位移 | 最大位移 | RRF 注入量变化 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["rows"]:
        st = r["stability"]
        L.append(
            f"| {r['k1']} | {r['b']} | {st['n_identical']}/{d['n_cases']} | "
            f"{st['jaccard']:.4f} | {st['mean_shift']:.2f} | {st['max_shift']} | "
            f"{st['mean_rrf_delta']:.6f} |"
        )

    best5 = max(d["rows"], key=lambda r: r["recall5"])
    best20 = max(d["rows"], key=lambda r: r["recall20"])
    span = (max(r["recall5"] for r in d["rows"]) - min(r["recall5"] for r in d["rows"])) * 100
    L += [
        "",
        "## 判读",
        "",
        f"- recall@5 最高：k1={best5['k1']} / b={best5['b']}（{best5['recall5']:.4f}），"
        f"较生产默认 {(best5['recall5'] - prod['recall5']) * 100:+.2f}pp",
        f"- recall@20 最高：k1={best20['k1']} / b={best20['b']}（{best20['recall20']:.4f}），"
        f"较生产默认 {(best20['recall20'] - prod['recall20']) * 100:+.2f}pp",
        f"- 全部组合的 recall@5 极差：{span:+.2f}pp",
        f"- 与默认逐位相同的题数最少的一组："
        f"{min(r['stability']['n_identical'] for r in d['rows'])}/{d['n_cases']}",
        "",
        "## 能证明什么、不能证明什么",
        "",
        "**能证明**：k1/b 在关键词路层面是否移动了名次表；若集合一致、名次位移为 0，"
        "则融合与重排不可能被这两个参数影响（RRF 只吃 rank）。",
        "",
        "**不能证明**：档 2/3/4 的端到端 recall。档 1 已含语义路，本机 Qdrant/TEI 未启动，"
        "因此端到端仍需 `python -m evals.retrieval_eval --tiers 2 4` 复核。"
        "本报告只回答「参数要不要改」，不回答「改了能涨多少分」。",
        "",
        "- 确定性：语料与归一都是纯标准库，无网络、无服务端抖动，本扫描可逐位复现。",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    """命令行入口：扫网格并写报告。"""
    t_start = time.perf_counter()
    _, chunks = load_chunks()
    idx_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]
    queries = keyword_queries(cases)
    print(f"块 {len(chunks)}，题 {len(cases)}，网格 {len(K1S)}×{len(BS)}", file=sys.stderr)

    rows = []
    prod_ids = None
    prod_case = None
    for k1 in K1S:
        for b in BS:
            idx = build_index(chunks, k1, b)
            ids = [[h["chunk_id"] for h in idx.search(q, top_k=RECALL_K)] for q in queries]
            metrics = score_lists(ids, idx_of, chunks, cases)
            is_prod = (k1, b) == (PROD_K1, PROD_B)
            if is_prod:
                prod_ids = ids
                prod_case = metrics["per_case_recall5"]
            st = stability(ids, prod_ids) if prod_ids is not None else None
            rec = {"k1": k1, "b": b, **metrics, "stability": st}
            if st is None:
                # 生产默认行本身：稳定性无意义，先占位，循环结束后统一回填
                rec["stability"] = {
                    "n_identical": len(cases),
                    "jaccard": 1.0,
                    "mean_shift": 0.0,
                    "max_shift": 0,
                    "mean_rrf_delta": 0.0,
                }
            rec["ids"] = ids
            rows.append(rec)
            print(
                f"  k1={k1} b={b}: recall@5={metrics['recall5']:.4f} "
                f"recall@20={metrics['recall20']:.4f}",
                file=sys.stderr,
            )

    # 生产默认行放最前；其后各行的稳定性一律对生产默认求
    prod = next(r for r in rows if (r["k1"], r["b"]) == (PROD_K1, PROD_B))
    for r in rows:
        r["stability"] = stability(r["ids"], prod_ids)
        diff = [a - b for a, b in zip(r["per_case_recall5"], prod_case)]
        r["n_better"] = sum(1 for d in diff if d > 1e-12)
        r["n_worse"] = sum(1 for d in diff if d < -1e-12)
        r["n_same"] = len(diff) - r["n_better"] - r["n_worse"]
    rows = [prod] + [r for r in rows if r is not prod]

    out = {
        "n_chunks": len(chunks),
        "n_cases": len(cases),
        "recall_k": RECALL_K,
        "rrf_k": RRF_K,
        "prod": {"k1": PROD_K1, "b": PROD_B},
        "rows": [
            {k: v for k, v in r.items() if k not in ("ids", "per_case_recall5")} for r in rows
        ],
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORT_DIR.joinpath("bm25_param_scan.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    C.REPORT_DIR.joinpath("bm25_param_scan.md").write_text(render(out), encoding="utf-8")
    print(f"\n报告 → {C.REPORT_DIR / 'bm25_param_scan.md'}（{out['elapsed_s']}s）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
