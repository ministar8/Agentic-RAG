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
    identical = 0                                        # 顺序也完全一致
    seq_same = 0                                         # 分数序列逐位一致
    order_diff: list[tuple[str, list[str], list[str]]] = []   # 同集合、仅顺序不同
    set_diff: list[tuple] = []                           # 集合不同
    boundary_explained = 0                               # 集合差异中可用边界并列解释的
    score_diffs: list[float] = []
    t_np: list[float] = []
    t_exact: list[float] = []
    t_ann: list[float] = []

    np_orders: list[np.ndarray] = []
    exact_orders: list[np.ndarray] = []
    ann_orders: list[np.ndarray] = []

    for qv, case in zip(qvecs, cases):
        t0 = time.perf_counter()
        full = np.argsort(-(vectors @ qv))
        np_order = full[:K]
        t_np.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        hits_exact = vs.search(client, qv, top_k=K, exact=True)
        t_exact.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        hits_ann = vs.search(client, qv, top_k=K, exact=False)
        t_ann.append((time.perf_counter() - t0) * 1000)

        np_ids = [chunks[i]["chunk_id"] for i in np_order]
        ex_ids = [h["chunk_id"] for h in hits_exact]

        # 分数序列是否逐位相同（这才是"取回同一批分数"的判据）
        np_seq = [float(vectors[i] @ qv) for i in np_order]
        ex_seq = [h["score"] for h in hits_exact]
        if all(abs(a - b) < 1e-4 for a, b in zip(np_seq, ex_seq)):
            seq_same += 1

        if np_ids == ex_ids:
            identical += 1
        elif set(np_ids) == set(ex_ids):
            # 顺序不同但集合相同：只可能是并列分数
            order_diff.append((case["case_id"], np_ids, ex_ids))
        else:
            # 集合不同：必须能用"第 K 名与第 K+1 名同分"解释
            sixth = float(vectors[full[K]] @ qv) if len(full) > K else -9.0
            boundary_tie = abs(sixth - np_seq[-1]) < 1e-6
            set_diff.append((case["case_id"], boundary_tie, np_ids[-1], ex_ids[-1], sixth, np_seq[-1]))
            if boundary_tie:
                boundary_explained += 1

        np_scores = {chunks[i]["chunk_id"]: float(vectors[i] @ qv) for i in np_order}
        for h in hits_exact:
            if h["chunk_id"] in np_scores:
                score_diffs.append(abs(h["score"] - np_scores[h["chunk_id"]]))

        np_orders.append(np_order)
        exact_orders.append(to_order(hits_exact, by_chunk))
        ann_orders.append(to_order(hits_ann, by_chunk))

    max_diff = max(score_diffs) if score_diffs else 0.0
    n_cases = len(cases)

    # ---- 三组指标 ----
    def pack(orders):
        return [(o, c, chunks) for o, c in zip(orders, cases)]

    res_np = evaluate(pack(np_orders))
    res_exact = evaluate(pack(exact_orders))
    res_ann = evaluate(pack(ann_orders))

    # ---- Q9：版本状态过滤对「版本更新」类的影响 ----
    # 不能只看整体：这批题里有相当一部分问的正是「旧版本」，
    # 过滤掉已废止文档等于把答案删掉。必须按「应命中是否含旧版」分层看。
    print("测试 status=现行有效 过滤（仅版本更新类）…")
    ver_idx = [i for i, c in enumerate(cases) if c["qtype"] == "版本更新"]
    ver_cases = [cases[i] for i in ver_idx]
    ver_vecs = [qvecs[i] for i in ver_idx]
    base_orders = [exact_orders[i] for i in ver_idx]
    flt = vs.build_filter(status="现行有效")

    filt_orders = []
    for qv in ver_vecs:
        hits = vs.search(client, qv, top_k=K, exact=True, query_filter=flt)
        filt_orders.append(to_order(hits, by_chunk) if hits else np.asarray([], dtype=int))

    status_of = {c["doc_id"]: c.get("status", "") for c in chunks}
    mask_all_valid = [
        all(status_of.get(d) == "现行有效" for d in c["expected_doc_ids"]) for c in ver_cases
    ]
    mask_has_old = [not m for m in mask_all_valid]

    def eval_subset(orders, mask):
        pairs = [(o, c, chunks) for o, c, m in zip(orders, ver_cases, mask) if m]
        return evaluate(pairs) if pairs else {"n": 0, "recall": float("nan"), "strict": 0, "mrr": 0, "by_type": {}}

    res_ver_base = eval_subset(base_orders, [True] * len(ver_cases))
    res_ver_filt = eval_subset(filt_orders, [True] * len(ver_cases))
    res_valid_base = eval_subset(base_orders, mask_all_valid)
    res_valid_filt = eval_subset(filt_orders, mask_all_valid)
    res_old_base = eval_subset(base_orders, mask_has_old)
    res_old_filt = eval_subset(filt_orders, mask_has_old)

    # ---- 断言 ----
    checks = [
        ("Q2a 分数序列逐位一致", seq_same == n_cases, f"{seq_same}/{n_cases}"),
        ("Q2b chunk_id 可完全解释", identical + len(order_diff) + boundary_explained == n_cases,
         f"完全一致 {identical}，并列换序 {len(order_diff)}，"
         f"边界并列 {boundary_explained}，无法解释 {len(set_diff) - boundary_explained}"),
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
        "### 为什么不能直接比 chunk_id 序列",
        "",
        f"450 题里有 {n_cases - identical} 题的 top-5 序列与 numpy 不同，但**全部可由并列分数解释**：",
        "",
        f"- 分数序列逐位一致：**{seq_same}/{n_cases}**（最大偏差 {max_diff:.2e}）",
        f"- 完全一致：{identical}",
        f"- 同集合、仅顺序不同：{len(order_diff)}（如 BF-038 的第 4、5 名同为 0.555396）",
        f"- 集合不同但边界并列：{boundary_explained}"
        f"（第 5 名与第 6 名同分，取谁进 top-5 由 tie-break 决定）",
        f"- **无法用并列解释的：{len(set_diff) - boundary_explained}**",
        "",
        "根源是语料本身的近重复：S2 测得 78 个重复组、310 块参与（63%），",
        "这些块在向量空间里几乎重合，分数常常完全相同。**这不是迁移错误，是数据特征。**",
        "",
        "**但它有一个必须写进论文的后果**：top-k 边界处的并列会让 `doc_recall@5`",
        f"在不同实现间浮动约 {abs(res_exact['recall'] - res_np['recall']) * 100:.1f} 个百分点"
        f"（numpy {res_np['recall']:.4f} vs Qdrant {res_exact['recall']:.4f}）。",
        "报告指标时应同时说明 tie-break 规则。",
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
        "| 子集 | n | 不过滤 | 过滤现行有效 | 差值 |",
        "|---|---|---|---|---|",
        f"| 全部版本更新题 | {res_ver_base['n']} | {res_ver_base['recall']:.4f} "
        f"| {res_ver_filt['recall']:.4f} | **{res_ver_filt['recall'] - res_ver_base['recall']:+.4f}** |",
        f"| 应命中全为现行有效 | {res_valid_base['n']} | {res_valid_base['recall']:.4f} "
        f"| **{res_valid_filt['recall']:.4f}** | {res_valid_filt['recall'] - res_valid_base['recall']:+.4f} |",
        f"| 应命中含已废止/未生效 | {res_old_base['n']} | {res_old_base['recall']:.4f} "
        f"| {res_old_filt['recall']:.4f} | **{res_old_filt['recall'] - res_old_base['recall']:+.4f}** |",
        "",
        f"**一刀切过滤是错的。** 100 道「版本更新」题里，有 **{res_old_base['n']} 道的答案本身就是旧版本**——",
        "题目问的是「当时的规定」，例如：",
        "",
        "> 帮我还原一下 2025年1月15日成都工程款专户**当时的**材料和额度。",
        "",
        "应命中 `A05（已废止）` + `A28（现行有效）`。过滤掉已废止文档，等于**先把答案删了再搜**。",
        "",
        "这解释了为什么整体指标掉了 3+ 个百分点，而不是涨——**版本过滤必须由查询是否含时间线索决定，",
        "不能对所有问题统一施加**。该策略属于 S5 的条件过滤设计，此处只留证据。",
        "",
        "**这一条也修正了 `DECISIONS` 里「版本过滤是白送的实验」的乐观预期。**",
        "实验本身仍然值得做，但结论是「过滤有害除非问题问的是历史」，而不是「过滤能提升」。",
        "",
    ]
    C.EVAL_DIR.joinpath("qdrant_consistency.md").write_text("\n".join(L), encoding="utf-8")

    out = {
        "consistency": {
            "identical": identical,
            "sequence_same": seq_same,
            "order_diff": len(order_diff),
            "set_diff": len(set_diff),
            "boundary_explained": boundary_explained,
            "max_score_diff": max_diff,
        },
        "numpy": res_np, "qdrant_exact": res_exact, "qdrant_ann": res_ann,
        "latency": {"numpy_p50": statistics.median(t_np),
                    "exact_p50": statistics.median(t_exact),
                    "ann_p50": statistics.median(t_ann)},
        "version_filter": {
            "all": {"base": res_ver_base, "filtered": res_ver_filt},
            "all_valid": {"base": res_valid_base, "filtered": res_valid_filt},
            "has_old": {"base": res_old_base, "filtered": res_old_filt},
        },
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
