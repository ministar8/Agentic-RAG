"""扫 hnsw_ef 得到召回-延迟曲线，验证近似检索确实走了 HNSW 图。

用法：python -m evals.qdrant_ef_curve
产出：data/eval/reports/qdrant_ef_curve.md / .json
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time

import numpy as np

from evals.metrics import EVAL_K as K
from evals.metrics import score_case
from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts
from src.ingestion.contract import load_chunks

EF_LIST = (4, 8, 16, 32, 64, 128)


SAT_TOL = 5e-4  # 严格「与 exact 持平」的判定阈值
NOISE_PP = 1.0  # 小于 1pp 的差异不作结论（R10 / D26）


def render_report(d: dict) -> str:
    """由结果 dict 生成报告。所有数字与结论都来自数据，不写死。"""
    rows = d["rows"]
    exact = d["exact"]
    ex_r, ex_p50 = exact["recall"], exact["p50"]
    by_ef = {r["ef"]: r for r in rows}
    ef_min, ef_max = min(by_ef), max(by_ef)
    losses = {ef: (ex_r - r["recall"]) * 100 for ef, r in by_ef.items()}
    best_ef = max(by_ef, key=lambda e: by_ef[e]["recall"])
    best = by_ef[best_ef]
    p50s = [r["p50"] for r in rows]
    span = max(p50s) - min(p50s)

    sat, mono = d["saturated_at"], d["monotonic"]
    tol = d.get("sat_tol", SAT_TOL)
    noise = d.get("noise_pp", NOISE_PP)
    k = d.get("k", K)
    n_cases = d.get("n_cases")
    points = d.get("points", d.get("indexed", 0))
    th = d.get("thresholds_kb", {})

    L = [
        "# HNSW `ef` 曲线",
        "",
        f"- 集合：{points} 点，**已索引 {d.get('indexed', 0)}**",
        f"- 评测：{n_cases if n_cases is not None else '见 JSON'} 题，k={k}",
    ]
    if th:
        L.append(
            f"- 阈值：indexing_threshold={th.get('indexing', '?')} KB，"
            f"full_scan_threshold={th.get('full_scan', '?')} KB（默认均 10000 KB）"
        )
    L += ["", "| hnsw_ef | doc_recall@5 | 相对 exact | 延迟 p50 |", "|---|---|---|---|"]
    for r in rows:
        L.append(
            f"| {r['ef']} | {r['recall']:.4f} | {r['recall'] - ex_r:+.4f} | {r['p50']:.2f} ms |"
        )
    L.append(f"| exact（全扫描） | **{ex_r:.4f}** | — | {ex_p50:.2f} ms |")

    L += [
        "",
        "## 判读",
        "",
        f"- 召回随 ef 上升（允许 <{noise:g}pp 噪声级回落，R10）：**{'是' if mono else '否'}**"
        + ("（ef 能改变召回，说明查询确实走了 HNSW 图）" if mono else "，异常，需排查"),
        f"- 与 exact 严格持平（|Δ| < {tol:g}）的最小 ef："
        f"**{sat if sat is not None else '未达到'}**",
        f"- 本次最优 ANN：ef={best_ef}，recall {best['recall']:.4f}，"
        f"较 exact 低 {losses[best_ef]:.2f}pp",
        "",
    ]

    gain = by_ef[ef_max]["recall"] - by_ef[ef_min]["recall"]
    if mono and gain > 0.01:
        c1 = (
            f"**结论一：索引确实在生效。** ef 从 {ef_min} 提到 {ef_max} 带来 "
            f"{by_ef[ef_min]['recall']:.4f} → {by_ef[ef_max]['recall']:.4f} 的净提升"
            f"（{gain * 100:+.2f}pp，允许 <{noise:g}pp 噪声级回落）；"
            f"全扫描路径下 ef 不会产生任何影响。"
        )
    else:
        c1 = (
            "**结论一：曲线出现超过噪声的回落**，需排查 HNSW 索引是否退化为全扫描；"
            f"本次 ef 区间首尾召回变化 {gain * 100:+.2f}pp。"
        )
    L += [c1, ""]

    if sat is None:
        near = [ef for ef, loss in sorted(losses.items()) if abs(loss) < noise]
        near_txt = (
            f"进入 <{noise:g}pp 噪声区的 ef：{', '.join(map(str, near))}"
            if near
            else f"没有任何 ef 进入 <{noise:g}pp 噪声区"
        )
        c2 = (
            f"**结论二：严格持平未达到，不得表述为「零损失」。** "
            f"最小 ef={ef_min} 损失 {losses[ef_min]:.2f}pp，最大 ef={ef_max} 仍差 "
            f"{losses[ef_max]:.2f}pp（saturated_at=None）；{near_txt}。"
            f"按 R10 / D26 的 <{noise:g}pp 噪声口径，该差异可作噪声处理，"
            f"但报告须同时给出差值与 ef 值。"
        )
    else:
        c2 = (
            f"**结论二：ef={sat} 起与 exact 严格持平**（|Δ| < {tol:g}）。"
            f"最小 ef={ef_min} 损失 {losses[ef_min]:.2f}pp，"
            f"最大 ef={ef_max} 差 {losses[ef_max]:.2f}pp。"
        )
    L += [c2, ""]

    if ex_p50 <= min(p50s):
        eff = (
            f"exact 全扫描 recall 最高（{ex_r:.4f}）且 p50 最低（{ex_p50:.2f} ms），"
            f"ANN 各档 p50 为 {min(p50s):.2f}–{max(p50s):.2f} ms。"
            f"**就本规模（{points} 点）而言，exact 在精度与延迟上均不劣于 ANN**；"
            f"ANN 的价值在语料扩大后的可扩展性（D26），而非当前收益。"
        )
    else:
        eff = (
            f"ANN 最快 p50 {min(p50s):.2f} ms，exact 为 {ex_p50:.2f} ms，"
            f"但 ANN 最优档仍损失 {losses[best_ef]:.2f}pp 召回；"
            f"选择 ANN 属于「以精度换延迟」的取舍，须报出 ef={best_ef}。"
        )
    c3 = (
        f"**结论三：{'延迟几乎不随 ef 变化' if span < 0.3 else '延迟随 ef 有可见变化'}**"
        f"（{min(p50s):.2f}–{max(p50s):.2f} ms，跨度 {span:.2f} ms）。{eff}"
    )
    L += [c3, ""]
    return "\n".join(L)


async def main() -> int:
    """命令行入口。"""
    _, chunks = load_chunks()
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]
    by_chunk = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    client = await vs.get_async_client()

    col = await client.get_collection(vs.COLLECTION)
    indexed = col.indexed_vectors_count or 0
    print(f"点 {col.points_count}，已索引 {indexed}")

    qvecs = await aembed_texts(
        [C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE] + c["question"] for c in cases]
    )

    async def run_ann(ef: int) -> tuple[float, float]:
        recs, ts = [], []
        for qv, case in zip(qvecs, cases):
            t0 = time.perf_counter()
            hits = await vs.asearch(qv, top_k=K, exact=False, hnsw_ef=ef)
            ts.append((time.perf_counter() - t0) * 1000)
            order = np.asarray([by_chunk[h["chunk_id"]] for h in hits])
            recs.append(score_case(order, chunks, case, K)[0])
        return sum(recs) / len(recs), statistics.median(ts)

    async def run_exact() -> tuple[float, float]:
        recs, ts = [], []
        for qv, case in zip(qvecs, cases):
            t0 = time.perf_counter()
            hits = await vs.asearch(qv, top_k=K, exact=True)
            ts.append((time.perf_counter() - t0) * 1000)
            order = np.asarray([by_chunk[h["chunk_id"]] for h in hits])
            recs.append(score_case(order, chunks, case, K)[0])
        return sum(recs) / len(recs), statistics.median(ts)

    rows = []
    for ef in EF_LIST:
        r, t = await run_ann(ef)
        rows.append({"ef": ef, "recall": r, "p50": t})
        print(f"  ef={ef:>4}  recall {r:.4f}  p50 {t:.2f} ms")

    r_ex, t_ex = await run_exact()
    print(f"  exact    recall {r_ex:.4f}  p50 {t_ex:.2f} ms")

    saturated = next((r["ef"] for r in rows if abs(r["recall"] - r_ex) < SAT_TOL), None)
    # 近重复语料的 top-k 边界并列分数会让召回出现 <1pp 的噪声级回落（R10）。
    # 严格单调判定会把一次正常的 ef 曲线误判成「索引退化为全扫描」。
    monotonic = all(
        rows[i]["recall"] <= rows[i + 1]["recall"] + NOISE_PP / 100 for i in range(len(rows) - 1)
    )

    out = {
        "indexed": indexed,
        "points": int(col.points_count),
        "n_cases": len(cases),
        "k": K,
        "thresholds_kb": {
            "indexing": C.QDRANT_INDEXING_THRESHOLD_KB,
            "full_scan": C.QDRANT_FULL_SCAN_THRESHOLD_KB,
        },
        "rows": rows,
        "exact": {"recall": r_ex, "p50": t_ex},
        "monotonic": monotonic,
        "saturated_at": saturated,
        "sat_tol": SAT_TOL,
        "noise_pp": NOISE_PP,
    }
    C.REPORT_DIR.joinpath("qdrant_ef_curve.md").write_text(render_report(out), encoding="utf-8")
    C.REPORT_DIR.joinpath("qdrant_ef_curve.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n随 ef 上升（允许 <{NOISE_PP:g}pp 噪声回路）：{monotonic}　饱和点 ef={saturated}")
    print(f"报告 → {C.REPORT_DIR / 'qdrant_ef_curve.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
