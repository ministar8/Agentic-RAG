"""Qdrant 一致性校验 + exact/ANN 对照实验。

回答四个问题（对应 docs/09 第 9 节）：

- Q2/Q3  换成 Qdrant 后，检索结果与 numpy 是否一致（换后端没换语义）
- Q7     ANN 近似损失了多少 doc_recall
- Q8     ANN 是否真的更快（491 点的规模下，很可能更慢）
- Q9     版本状态过滤对「版本更新」类问题的影响

用法：python -m evals.qdrant_consistency
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict

import numpy as np

from src.core import config as C
from src.core.clients import embed_texts
from src.ingestion.indexer import load_chunks
from src.retrieval import vector_store as vs
from evals.s3_experiments import score_case

K = 5


def to_order(hits: list[dict], by_chunk: dict[str, int]) -> np.ndarray:
    """把 Qdrant 的返回映射成 chunks 的索引序列，便于复用 score_case。"""
    return np.asarray([by_chunk[h["chunk_id"]] for h in hits], dtype=int)


def evaluate(orders_and_cases) -> dict:
    per_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for order, case, chunks in orders_and_cases:
        r, s, m = score_case(order, chunks, case, K)
        per_type[case["qtype"]].append((r, s, m))

    rows = [x for v in per_type.values() for x in v]
    overall = {
        "n": len(rows),
        "recall": sum(x[0] for x in rows) / len(rows),
        "strict": sum(x[1] for x in rows) / len(rows),
        "mrr": sum(x[2] for x in rows) / len(rows),
        "by_type": {t: {"recall": sum(x[0] for x in v) / len(v), "n": len(v)} for t, v in per_type.items()},
    }
    return overall


def main() -> int:
    _, chunks = load_chunks()
    vectors = np.load(C.VECTORS)
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]
    by_chunk = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    ok, reason = vs.check_fresh()
    if not ok:
        raise SystemExit(f"{reason}，先跑 python -m src.ingestion.qdrant_indexer")

    client = vs.get_client()
    print(f"Qdrant 就绪，{len(cases)} 题，开始编码 query")
    qvecs = embed_texts([C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE] + c["question"] for c in cases])

    # ---- Q2 / Q3：exact 与 numpy 的一致性 ----
    print("对齐 exact 模式与 numpy …")
    mismatch: list[tuple[str, list[str], list[str]]] = []
    score_diffs: list[float] = []
    t_np: list[float] = []
    t_exact: list[float] = []
    t_ann: list[float] = []

    np_orders: list[np.ndarray] = []
    exact_orders: list[np.ndarray] = []
    ann_orders: list[np.ndarray] = []

    for qv, case in zip(qvecs, cases):
        t0 = time.perf_counter()
        np_order = np.argsort(-(vectors @ qv))[:K]
        t_np.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        hits_exact = vs.search(client, qv, top_k=K, exact=True)
        t_exact.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        hits_ann = vs.search(client, qv, top_k=K, exact=False)
        t_ann.append((time.perf_counter() - t0) * 1000)

        np_ids = [chunks[i]["chunk_id"] for i in np_order]
        ex_ids = [h["chunk_id"] for h in hits_exact]
        if np_ids != ex_ids:
            mismatch.append((case["case_id"], np_ids[:3], ex_ids[:3]))

        # 同一 chunk 上的分数差
        np_scores = {chunks[i]["chunk_id"]: float(vectors[i] @ qv) for i in np_order}
        for h in hits_exact:
            if h["chunk_id"] in np_scores:
                score_diffs.append(abs(h["score"] - np_scores[h["chunk_id"]]))

        np_orders.append(np_order)
        exact_orders.append(to_order(hits_exact, by_chunk))
        ann_orders.append(to_order(hits_ann, by_chunk))

    max_diff = max(score_diffs) if score_diffs else 0.0

    # ---- 三组指标 ----
    def pack(orders):
        return [(o, c, chunks) for o, c in zip(orders, cases)]

    res_np = evaluate(pack(np_orders))
    res_exact = evaluate(pack(exact_orders))
    res_ann = evaluate(pack(ann_orders))

    # ---- Q9：版本状态过滤对「版本更新」类的影响 ----
    print("测试 status=现行有效 过滤（仅版本更新类）…")
    ver_cases = [c for c in cases if c["qtype"] == "版本更新"]
    ver_vecs = [qv for qv, c in zip(qvecs, cases) if c["qtype"] == "版本更新"]
    flt = vs.build_filter(status="现行有效")

    filt_orders = []
    for qv in ver_vecs:
        hits = vs.search(client, qv, top_k=K, exact=True, query_filter=flt)
        if len(hits) < K:  # 过滤后候选不足，用空序列兜底（会拉低指标，需如实体现）
            hits = hits
        filt_orders.append(to_order(hits, by_chunk) if hits else np.asarray([], dtype=int))

    base_ver = [ (o, c, chunks) for o, c in zip(
        [exact_orders[i] for i, c in enumerate(cases) if c["qtype"] == "版本更新"], ver_cases)]
    res_ver_base = evaluate(base_ver)
    res_ver_filt = evaluate([(o, c, chunks) for o, c in zip(filt_orders, ver_cases)])

    # ---- 断言 ----
    checks = [
        ("Q2 exact 与 numpy 逐题一致", not mismatch,
         f"{len(cases) - len(mismatch)}/{len(cases)} 一致"
         + (f"，失配 {mismatch[:2]}" if mismatch else "")),
        ("Q3 分数差 < 1e-4", max_diff < 1e-4, f"最大偏差 {max_diff:.2e}"),
    ]

    # ---- 报告 ----
    L = [
        "# Qdrant 一致性与 exact/ANN 对照",
        "",
        f"- 集合 `{vs.COLLECTION}`，{len(chunks)} 块，评测 {len(cases)} 题，k={K}",
        "",
        "## 一致性（换后端是否改变语义）",
        "",
        "| 结果 | 断言 | 实测 |",
        "|---|---|---|",
    ]
    for name, ok_, detail in checks:
        L.append(f"| {'✅' if ok_ else '❌'} | {name} | {detail} |")

    L += [
        "",
        "## 三组检索方式对比",
        "",
        "| 方式 | doc_recall@5 | strict@5 | MRR | 延迟 p50 |",
        "|---|---|---|---|---|",
        f"| numpy 精确 | {res_np['recall']:.4f} | {res_np['strict']:.4f} | {res_np['mrr']:.4f} | {statistics.median(t_np):.2f} ms |",
        f"| Qdrant exact | **{res_exact['recall']:.4f}** | {res_exact['strict']:.4f} | {res_exact['mrr']:.4f} | {statistics.median(t_exact):.2f} ms |",
        f"| Qdrant ANN (HNSW) | **{res_ann['recall']:.4f}** | {res_ann['strict']:.4f} | {res_ann['mrr']:.4f} | {statistics.median(t_ann):.2f} ms |",
        "",
        f"- **ANN 召回损失**：{res_exact['recall'] - res_ann['recall']:+.4f}"
        f"（{res_exact['recall']:.4f} → {res_ann['recall']:.4f}）",
        f"- **ANN 延迟差**：{statistics.median(t_ann) - statistics.median(t_exact):+.2f} ms"
        f"（HNSW 在这规模下{'更慢' if statistics.median(t_ann) > statistics.median(t_exact) else '更快'}）",
        "",
        "## Q9 版本状态过滤（只对「版本更新」类）",
        "",
        "| 方案 | doc_recall@5 | n |",
        "|---|---|---|",
        f"| 不过滤 | {res_ver_base['recall']:.4f} | {res_ver_base['n']} |",
        f"| `status=现行有效` | **{res_ver_filt['recall']:.4f}** | {res_ver_filt['n']} |",
        f"| 差值 | **{res_ver_filt['recall'] - res_ver_base['recall']:+.4f}** | |",
        "",
    ]
    C.EVAL_DIR.joinpath("qdrant_consistency.md").write_text("\n".join(L), encoding="utf-8")

    out = {
        "consistency": {"mismatch": len(mismatch), "max_score_diff": max_diff},
        "numpy": res_np, "qdrant_exact": res_exact, "qdrant_ann": res_ann,
        "latency": {"numpy_p50": statistics.median(t_np),
                    "exact_p50": statistics.median(t_exact),
                    "ann_p50": statistics.median(t_ann)},
        "version_filter": {"base": res_ver_base, "filtered": res_ver_filt},
    }
    C.EVAL_DIR.joinpath("qdrant_consistency.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    for name, ok_, detail in checks:
        print(f"{'PASS' if ok_ else 'FAIL'}  {name}  {detail}")
    print()
    print(f"numpy        recall@5 {res_np['recall']:.4f}  p50 {statistics.median(t_np):.2f} ms")
    print(f"Qdrant exact recall@5 {res_exact['recall']:.4f}  p50 {statistics.median(t_exact):.2f} ms")
    print(f"Qdrant ANN   recall@5 {res_ann['recall']:.4f}  p50 {statistics.median(t_ann):.2f} ms")
    print(f"ANN 召回损失 {res_exact['recall'] - res_ann['recall']:+.4f}")
    print(f"版本过滤 {res_ver_base['recall']:.4f} → {res_ver_filt['recall']:.4f}")
    print(f"\n报告 → {C.EVAL_DIR / 'qdrant_consistency.md'}")
    return 0 if all(o for _, o, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
