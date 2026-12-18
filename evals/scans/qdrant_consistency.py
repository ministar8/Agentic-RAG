"""校验 Qdrant 与 numpy 的检索一致性，并做 exact/ANN 与版本过滤对照。

用法：python -m evals.scans.qdrant_consistency
产出：data/eval/reports/qdrant_consistency.md / .json
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from evals.metrics import EVAL_K as K
from evals.metrics import aggregate_cases
from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts
from src.ingestion.contract import load_chunks
from src.ingestion.indexer import check_fresh


def to_order(hits: Sequence[Mapping[str, Any]], by_chunk: dict[str, int]) -> np.ndarray:
    """把 Qdrant 的返回映射成 chunks 的索引序列，便于复用 score_case。"""
    return np.asarray(
        [by_chunk[h["chunk_id"]] for h in hits if h["chunk_id"] in by_chunk], dtype=int
    )


def render_report(d: dict[str, Any]) -> str:
    """由结果 dict 生成报告。所有数字、案例与结论均来自数据，不写死。"""
    cs = d["consistency"]
    n_cases, k = d["n_cases"], d.get("k", K)
    np_r, ex_r, an_r = d["numpy"], d["qdrant_exact"], d["qdrant_ann"]
    lat, vf = d["latency"], d["version_filter"]
    dup = d.get("dup_stats", {})
    ids = cs.get("order_diff_ids", [])
    example = d.get("example") or {}

    L = [
        "# Qdrant 一致性与 exact/ANN 对照",
        "",
        f"- 集合 `{d.get('collection', C.QDRANT_COLLECTION)}`，{d['n_chunks']} 块，"
        f"评测 {n_cases} 题，k={k}",
        "",
        "## 一致性（换后端是否改变语义）",
        "",
        "| 结果 | 断言 | 实测 |",
        "|---|---|---|",
    ]
    for a in d["assertions"]:
        L.append(f"| {'✅' if a['ok'] else '❌'} | {a['name']} | {a['detail']} |")

    unexplainable = cs["set_diff"] - cs["boundary_explained"]
    example_txt = f"（样例 case_id：{', '.join(ids)}）" if ids else ""
    L += [
        "",
        "### 为什么不能直接比 chunk_id 序列",
        "",
        f"{n_cases} 题里有 {n_cases - cs['identical']} 题的 top-{k} 序列与 numpy 不同，"
        f"其中 {cs['order_diff']} 题同集合仅换序、{cs['boundary_explained']} 题属边界并列，"
        f"**无法用并列解释的：{unexplainable} 题**{example_txt}。",
        "",
        f"- 分数序列逐位一致：**{cs['sequence_same']}/{n_cases}**"
        f"（最大偏差 {cs['max_score_diff']:.2e}）",
        f"- 完全一致：{cs['identical']}",
        f"- 同集合、仅顺序不同：{cs['order_diff']}",
        f"- 集合不同但边界并列：{cs['boundary_explained']}",
        "",
    ]
    if dup:
        ratio = dup["blocks"] / d["n_chunks"] if d["n_chunks"] else 0.0
        L += [
            f"根源是语料本身的近重复：本次 {d['n_chunks']} 块中 {dup['blocks']} 块"
            f"（{ratio:.0%}）标注了近重复组，共 {dup['groups']} 组；",
            "这些块在向量空间里几乎重合，分数常常完全相同。**这不是迁移错误，是数据特征。**",
            "",
        ]
    else:
        L += [
            "根源是语料本身的近重复（统计见 `chunks_report.md`）。"
            "这些块在向量空间里几乎重合，**这不是迁移错误，是数据特征。**",
            "",
        ]

    drift = abs(ex_r["recall"] - np_r["recall"]) * 100
    L += [
        f"**但它有一个必须写进论文的后果**：top-{k} 边界处的并列会让 `doc_recall@{k}`",
        f"在不同实现间浮动约 {drift:.1f} 个百分点"
        f"（numpy {np_r['recall']:.4f} vs Qdrant exact {ex_r['recall']:.4f}）。",
        "报告指标时应同时说明 tie-break 规则与后端（R12 / R13）。",
        "",
        "## 三组检索方式对比",
        "",
        f"| 方式 | doc_recall@{k} | strict@{k} | MRR | 延迟 p50 |",
        "|---|---|---|---|---|",
        f"| numpy 精确 | {np_r['recall']:.4f} | {np_r['strict']:.4f} | {np_r['mrr']:.4f} "
        f"| {lat['numpy_p50']:.2f} ms |",
        f"| Qdrant exact | {ex_r['recall']:.4f} | {ex_r['strict']:.4f} | {ex_r['mrr']:.4f} "
        f"| {lat['exact_p50']:.2f} ms |",
        f"| Qdrant ANN (HNSW) | {an_r['recall']:.4f} | {an_r['strict']:.4f} | {an_r['mrr']:.4f} "
        f"| {lat['ann_p50']:.2f} ms |",
        "",
        f"- **ANN 召回损失**：{ex_r['recall'] - an_r['recall']:+.4f}"
        f"（exact {ex_r['recall']:.4f} → ANN {an_r['recall']:.4f}）",
        f"- **ANN 延迟差**：{lat['ann_p50'] - lat['exact_p50']:+.2f} ms"
        f"（HNSW 在这规模下{'更慢' if lat['ann_p50'] > lat['exact_p50'] else '更快'}）",
        "",
        f"## Q9 版本状态过滤（只对「版本更新」类，{vf['all']['base']['n']} 题）",
        "",
        "| 子集 | n | 不过滤 | 过滤现行有效 | 差值 |",
        "|---|---|---|---|---|",
    ]
    for key, label in (
        ("all", "全部版本更新题"),
        ("all_valid", "应命中全为现行有效"),
        ("has_old", "应命中含已废止/未生效"),
    ):
        base, filt = vf[key]["base"], vf[key]["filtered"]
        L.append(
            f"| {label} | {base['n']} | {base['recall']:.4f} | {filt['recall']:.4f} "
            f"| **{(filt['recall'] - base['recall']) * 100:+.2f}pp** |"
        )

    d_all = (vf["all"]["filtered"]["recall"] - vf["all"]["base"]["recall"]) * 100
    d_v = (vf["all_valid"]["filtered"]["recall"] - vf["all_valid"]["base"]["recall"]) * 100
    d_o = (vf["has_old"]["filtered"]["recall"] - vf["has_old"]["base"]["recall"]) * 100
    n_old, n_all = vf["has_old"]["base"]["n"], vf["all"]["base"]["n"]
    L += [
        "",
        f"**一刀切过滤使整体 recall {'下降' if d_all < 0 else '上升'} {abs(d_all):.2f}pp**；"
        f"分层后，应命中全为现行有效的 {vf['all_valid']['base']['n']} 题 {d_v:+.2f}pp，"
        f"应命中含已废止/未生效的 {n_old} 题 {d_o:+.2f}pp。",
    ]
    if d_v * d_o < 0:
        L.append("两个子集**方向相反**：过滤对前者有利、对后者等于先把答案删掉再搜。")

    if example:
        q = example.get("question", "")
        refs = "、".join(f"`{x['doc_id']}（{x['status']}）`" for x in example.get("expected", []))
        L += [
            "",
            f"这 {n_all} 道「版本更新」题里，有 {n_old} 道的答案本身就是旧版本——",
            "题目问的是「当时的规定」，例如：",
            "",
            f"> {q}",
            "",
            f"应命中 {refs}。过滤掉已废止文档，等于**先把答案删了再搜**。",
            "",
        ]
    else:
        L += [
            "",
            f"这 {n_all} 道「版本更新」题里，有 {n_old} 道的答案本身就是旧版本，",
            "过滤掉已废止文档，等于**先把答案删了再搜**。",
            "",
        ]

    if d_all < 0:
        L += [
            "**版本过滤必须由查询是否含时间线索决定，不能对所有问题统一施加**（D25）。",
            "该结论修正了早期「版本过滤是白送的实验」的乐观预期；实验仍值得做，",
            "但结论是「过滤有害，除非问题问的是历史」，而不是「过滤能提升」。",
            "",
        ]
    else:
        L += [
            "**本次整体未出现下降**，是否施加过滤仍需按「应命中是否含旧版」分层判断；",
            "结论以本表两个子集的差值为准，不外推到其他数据版本。",
            "",
        ]
    return "\n".join(L)


async def main() -> int:
    """命令行入口。"""
    _, chunks = load_chunks()
    cases: list[dict[str, Any]] = [
        json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    by_chunk = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    try:
        client = await vs.get_async_client()
        vectors = await vs.adump_vectors(client)

        ok, reason = await check_fresh()
        if not ok:
            raise SystemExit(f"{reason}，先跑 python -m src.ingestion.indexer")

        print(f"Qdrant 就绪，{len(cases)} 题，开始编码 query")
        qvecs = await aembed_texts(
            [C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE] + c["question"] for c in cases]
        )

        # ---- Q2 / Q3：exact 与 numpy 的一致性 ----
        print("对齐 exact 模式与 numpy …")
        identical = 0  # 顺序也完全一致
        seq_same = 0  # 分数序列逐位一致
        order_diff: list[tuple[str, list[str], list[str]]] = []  # 同集合、仅顺序不同
        set_diff: list[tuple[str, bool, str, str, float, float]] = []  # 集合不同
        boundary_explained = 0  # 集合差异中可用边界并列解释的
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
            hits_exact = await vs.asearch(qv, top_k=K, exact=True)
            t_exact.append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            hits_ann = await vs.asearch(qv, top_k=K, exact=False)
            t_ann.append((time.perf_counter() - t0) * 1000)

            np_ids = [chunks[i]["chunk_id"] for i in np_order]
            ex_ids = [h["chunk_id"] for h in hits_exact]

            # 分数序列是否逐位相同（必须长度相等，防止空结果在 zip 下误计一致）
            np_seq = [float(vectors[i] @ qv) for i in np_order]
            ex_seq = [float(h["score"]) for h in hits_exact]
            if len(np_seq) == len(ex_seq) and all(
                abs(a - b) < 1e-4 for a, b in zip(np_seq, ex_seq)
            ):
                seq_same += 1

            if np_ids == ex_ids:
                identical += 1
            elif set(np_ids) == set(ex_ids):
                # 顺序不同但集合相同：只可能是并列分数
                order_diff.append((case["case_id"], np_ids, ex_ids))
            else:
                # 集合不同：必须能用"第 K 名与第 K+1 名同分"解释
                sixth = float(vectors[full[K]] @ qv) if len(full) > K else -9.0
                last_np = np_seq[-1] if np_seq else -9.0
                boundary_tie = bool(np_seq and ex_ids and abs(sixth - last_np) < 1e-6)
                set_diff.append(
                    (
                        case["case_id"],
                        boundary_tie,
                        np_ids[-1] if np_ids else "",
                        ex_ids[-1] if ex_ids else "",
                        sixth,
                        last_np,
                    )
                )
                if boundary_tie:
                    boundary_explained += 1

            np_scores = {chunks[i]["chunk_id"]: float(vectors[i] @ qv) for i in np_order}
            for h in hits_exact:
                if h["chunk_id"] in np_scores:
                    score_diffs.append(abs(float(h["score"]) - np_scores[h["chunk_id"]]))

            np_orders.append(np_order)
            exact_orders.append(to_order(hits_exact, by_chunk))
            ann_orders.append(to_order(hits_ann, by_chunk))

        max_diff = max(score_diffs) if score_diffs else 0.0
        n_cases = len(cases)

        # ---- 三组指标 ----
        def pack(
            orders: list[np.ndarray],
        ) -> list[tuple[np.ndarray, Mapping[str, Any], Sequence[Mapping[str, Any]]]]:
            return [(o, c, chunks) for o, c in zip(orders, cases)]

        res_np = aggregate_cases(pack(np_orders), K)
        res_exact = aggregate_cases(pack(exact_orders), K)
        res_ann = aggregate_cases(pack(ann_orders), K)

        # ---- Q9：版本状态过滤对「版本更新」类的影响 ----
        print("测试 status=现行有效 过滤（仅版本更新类）…")
        ver_idx = [i for i, c in enumerate(cases) if c["qtype"] == "版本更新"]
        ver_cases = [cases[i] for i in ver_idx]
        ver_vecs = [qvecs[i] for i in ver_idx]
        base_orders = [exact_orders[i] for i in ver_idx]
        flt = vs.build_filter(status="现行有效")

        filt_orders: list[np.ndarray] = []
        for qv in ver_vecs:
            hits = await vs.asearch(qv, top_k=K, exact=True, query_filter=flt)
            filt_orders.append(to_order(hits, by_chunk) if hits else np.asarray([], dtype=int))
    finally:
        await vs.reset_async_client()

    status_of = {c["doc_id"]: c.get("status", "") for c in chunks}
    mask_all_valid = [
        all(status_of.get(d) == "现行有效" for d in c["expected_doc_ids"]) for c in ver_cases
    ]
    mask_has_old = [not m for m in mask_all_valid]

    def eval_subset(orders: list[np.ndarray], mask: list[bool]) -> dict[str, Any]:
        pairs: list[tuple[np.ndarray, Mapping[str, Any], Sequence[Mapping[str, Any]]]] = [
            (o, c, chunks) for o, c, m in zip(orders, ver_cases, mask) if m
        ]
        return (
            aggregate_cases(pairs, K)
            if pairs
            else {"n": 0, "recall": float("nan"), "strict": 0, "mrr": 0, "by_type": {}}
        )

    res_ver_base = eval_subset(base_orders, [True] * len(ver_cases))
    res_ver_filt = eval_subset(filt_orders, [True] * len(ver_cases))
    res_valid_base = eval_subset(base_orders, mask_all_valid)
    res_valid_filt = eval_subset(filt_orders, mask_all_valid)
    res_old_base = eval_subset(base_orders, mask_has_old)
    res_old_filt = eval_subset(filt_orders, mask_has_old)

    # ---- 断言 ----
    checks = [
        ("Q2a 分数序列逐位一致", seq_same == n_cases, f"{seq_same}/{n_cases}"),
        (
            "Q2b chunk_id 可完全解释",
            identical + len(order_diff) + boundary_explained == n_cases,
            f"完全一致 {identical}，并列换序 {len(order_diff)}，"
            f"边界并列 {boundary_explained}，无法解释 {len(set_diff) - boundary_explained}",
        ),
        ("Q3 分数差 < 1e-4", max_diff < 1e-4, f"最大偏差 {max_diff:.2e}"),
    ]

    # ---- 报告 ----
    dup_groups = {c["dup_group"] for c in chunks if c["dup_group"]}
    dup_blocks = sum(1 for c in chunks if c["dup_group"])
    example = None
    for c, m in zip(ver_cases, mask_has_old):
        if m:
            example = {
                "question": c["question"],
                "expected": [
                    {"doc_id": x, "status": status_of.get(x, "")} for x in c["expected_doc_ids"]
                ],
            }
            break

    np_p50 = statistics.median(t_np) if t_np else 0.0
    exact_p50 = statistics.median(t_exact) if t_exact else 0.0
    ann_p50 = statistics.median(t_ann) if t_ann else 0.0

    out: dict[str, Any] = {
        "collection": C.QDRANT_COLLECTION,
        "n_chunks": len(chunks),
        "n_cases": len(cases),
        "k": K,
        "assertions": [{"name": n, "ok": bool(o), "detail": dt} for n, o, dt in checks],
        "consistency": {
            "identical": identical,
            "sequence_same": seq_same,
            "order_diff": len(order_diff),
            "set_diff": len(set_diff),
            "boundary_explained": boundary_explained,
            "max_score_diff": max_diff,
            "order_diff_ids": [x[0] for x in order_diff[:3]],
        },
        "dup_stats": {"groups": len(dup_groups), "blocks": dup_blocks},
        "numpy": res_np,
        "qdrant_exact": res_exact,
        "qdrant_ann": res_ann,
        "latency": {
            "numpy_p50": np_p50,
            "exact_p50": exact_p50,
            "ann_p50": ann_p50,
        },
        "version_filter": {
            "all": {"base": res_ver_base, "filtered": res_ver_filt},
            "all_valid": {"base": res_valid_base, "filtered": res_valid_filt},
            "has_old": {"base": res_old_base, "filtered": res_old_filt},
        },
        "example": example,
    }
    out_dir = C.REPORT_DIR / "indexing"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.joinpath("qdrant_consistency.md").write_text(render_report(out), encoding="utf-8")
    out_dir.joinpath("qdrant_consistency.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print()
    for name, ok_, detail in checks:
        print(f"{'PASS' if ok_ else 'FAIL'}  {name}  {detail}")
    print()
    print(f"numpy        recall@5 {res_np['recall']:.4f}  p50 {np_p50:.2f} ms")
    print(f"Qdrant exact recall@5 {res_exact['recall']:.4f}  p50 {exact_p50:.2f} ms")
    print(f"Qdrant ANN   recall@5 {res_ann['recall']:.4f}  p50 {ann_p50:.2f} ms")
    print(f"ANN 召回损失 {res_exact['recall'] - res_ann['recall']:+.4f}")
    print(f"版本过滤 {res_ver_base['recall']:.4f} → {res_ver_filt['recall']:.4f}")
    print(f"\n报告 → {out_dir / 'qdrant_consistency.md'}")
    return 0 if all(o for _, o, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
