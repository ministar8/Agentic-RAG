"""检索链路总编排与对外入口：归一 → 双路召回 → RRF 融合 → 混合重排 → 降权装包。

对外提供两个核心异步入口（仅查询编码、语义召回、重排三处为异步 I/O，其余阶段均为纯 CPU 同步计算）：
- `arun_chain`: 分档检索链（1–4 档，每档递增一个开关），用于评测与消融验证；
- `aretrieve`: 产品入口（4 档 + 近重复降权 + 多意图并发拆分 + 文档分组证据包）。

分档开关：
- 档 1：归一 + 语义路 + 装包
- 档 2：+ 关键词路 + RRF 融合
- 档 3：+ 混合重排
- 档 4：+ 条件化版本过滤（仅现行查询启用）

查询改写属于编排层重试决策，不在本模块处理。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

from src.retrieval import corpus
from src.retrieval.bootstrap import DEFAULT_CONTEXT
from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import (
    Candidate,
    DocCandidate,
    EvidencePack,
    FusedCandidate,
    NormalizedQuery,
    RecallRoute,
    RetrievalTrace,
    RoutedCandidate,
    TraceItem,
)
from src.retrieval.corpus import CorpusStore
from src.retrieval.decompose import merge_evidence, split_intents
from src.retrieval.fuse import RERANK_POOL, arerank_stage, fuse
from src.retrieval.normalize import has_content, normalize
from src.retrieval.pack import (
    DOWNWEIGHT_LAM,
    GROUP_DOC_LIMIT,
    _group_by_docs,
    _select_top_k,
    downweight,
    pack,
)
from src.retrieval.recall import RECALL_K, arecall_semantic, recall_keyword

# 产品入口默认使用的检索档位（同时供编排层写入追溯元数据）。
PRODUCT_TIER = 4

# 各档位对应的功能开关表。
TIER_FEATURES = {
    1: {"use_keyword": False, "use_rerank": False, "use_version_filter": False},
    2: {"use_keyword": True, "use_rerank": False, "use_version_filter": False},
    3: {"use_keyword": True, "use_rerank": True, "use_version_filter": False},
    4: {"use_keyword": True, "use_rerank": True, "use_version_filter": True},
}


def _skeleton(norm: NormalizedQuery, *, tier: int, filters_applied: dict[str, str]) -> EvidencePack:
    """构造空查询与正常查询共用的证据包骨架。

    `query_status` 表示包级状态（`ok` / `empty_query`），与 `evidence[].status`
    （文档效力状态）分属不同层级。
    """
    return {
        "query": {
            "raw": norm["raw"],
            "normalized": norm["normalized"],
            "clues": norm["clues"],
            "filters_applied": filters_applied,
        },
        "query_status": "ok",
        "evidence": [],
        "sources": [],
        "stats": {
            "tier": tier,
            "n_candidates": 0,
            "n_evidence": 0,
            "top_score": None,
            "elapsed_ms": 0.0,
        },
    }


def _finish(
    norm: NormalizedQuery,
    *,
    tier: int,
    filters_applied: dict[str, str],
    sem: list[RoutedCandidate],
    kw: list[RoutedCandidate],
    fused: list[FusedCandidate],
    final: list[FusedCandidate],
    use_rerank: bool,
    top_k: int,
    max_per_doc: int | None,
    downweight_lam: float,
    measure: bool,
    t0: float,
    store: CorpusStore,
) -> EvidencePack:
    """检索链的后半段：降权 → `top_k` 截断 → 预算装包 → 证据投影 → `trace`。

    纯 CPU 同步计算（无 I/O）：统一维护降权、截断、预算装包、确定性排序与
    阶段快照口径（文档分组展开在产品入口 `aretrieve` 经 `_group_by_docs` 完成）。
    """
    reranked = final
    if downweight_lam > 0:
        final = downweight(final, downweight_lam, store=store)

    selected = _select_top_k(final, top_k, max_per_doc)
    packed = pack(selected, store=store)

    pack_sorted = corpus.det_sort(packed) if packed else []
    evidence = [store.evidence_row(it, i) for i, it in enumerate(pack_sorted, start=1)]
    result = _skeleton(norm, tier=tier, filters_applied=filters_applied)
    result["evidence"] = evidence
    result["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    result["stats"].update(
        {
            "n_candidates": len(final),
            "n_evidence": len(evidence),
            "top_score": evidence[0]["score"] if evidence else None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    )
    if measure:
        result["trace"] = _trace(sem, kw, fused, reranked, packed, selected, use_rerank=use_rerank)
    return result


def _trace(
    sem: list[RoutedCandidate],
    kw: list[RoutedCandidate],
    fused: list[FusedCandidate],
    final: list[FusedCandidate],
    packed: list[FusedCandidate],
    selected: list[FusedCandidate],
    *,
    use_rerank: bool,
) -> RetrievalTrace:
    """生成各检索阶段的确定性快照；未开重排的档位中，`rerank` 段回落为融合结果。"""

    def snap(items: Sequence[DocCandidate]) -> list[TraceItem]:
        return [
            {"chunk_id": x["chunk_id"], "doc_id": x["doc_id"], "score": x["score"], "rank": i}
            for i, x in enumerate(corpus.det_sort(items), start=1)
        ]

    return {
        "recall_semantic": snap(sem),
        "recall_keyword": snap(kw),
        "fusion": snap(fused),
        "rerank": snap(final) if use_rerank else snap(fused),
        "pack": [x["chunk_id"] for x in corpus.det_sort(packed)],
        "top5": [x["chunk_id"] for x in selected],
    }


def _empty_pack(norm: NormalizedQuery, *, tier: int, measure: bool, t0: float) -> EvidencePack:
    """归一后无检索价值时的空包。字段骨架与正常路径同源（`_skeleton`）。"""
    result = _skeleton(norm, tier=tier, filters_applied={})
    result["query_status"] = "empty_query"
    result["stats"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if measure:
        result["trace"] = {
            "recall_semantic": [],
            "recall_keyword": [],
            "fusion": [],
            "rerank": [],
            "pack": [],
            "top5": [],
        }
    return result


async def arun_chain(
    query: str,
    *,
    tier: int = 1,
    top_k: int = 5,
    exact: bool = True,
    measure: bool = False,
    cache: dict[str, Any] | None = None,
    downweight_lam: float = 0.0,
    max_per_doc: int | None = None,
    context: RetrievalContext | None = None,
) -> EvidencePack:
    """执行分档检索链（支持 1–4 档与五段调用级缓存）。

    缓存按 `norm / vec / sem / kw / rerank` 五段组织，仅在对应阶段完成后写入，
    下游异常时不会写入半成品。

    Args:
        query: 用户原始查询。
        tier: 检索档位（1–4）。
        top_k: 证据条数上限（必须 >= 1）。
        exact: True 使用精确全扫描，False 使用 HNSW 近似检索。
        measure: True 时附加各阶段确定性快照 `trace`。
        cache: 可选跨调用共享缓存；None 时在本次调用内自建。
        downweight_lam: 近重复降权系数，`<= 0` 表示关闭。
        max_per_doc: 可选单文档块数配额。
        context: 显式检索依赖上下文；None 时使用 `DEFAULT_CONTEXT`。

    Returns:
        结构符合 `EvidencePack` 的证据包（`len(evidence) <= top_k`）。

    Raises:
        ValueError: `tier` 不在 1–4 或 `top_k < 1`。
        EmbeddingError: 查询向量编码失败。
        QdrantUnavailable: 向量库扫描或检索失败。
        RerankError: 重排服务调用失败。
    """
    if tier not in TIER_FEATURES:
        raise ValueError(f"tier 必须是 1–4，得到 {tier}")
    if top_k < 1:
        raise ValueError(f"top_k 必须 ≥ 1，得到 {top_k}")
    feat = TIER_FEATURES[tier]
    context = context if context is not None else DEFAULT_CONTEXT
    store = context.store
    cache = cache if cache is not None else {}
    t0 = time.perf_counter()

    # ① 归一（纯规则，同步）
    norms = cache.setdefault("norm", {})
    if query not in norms:
        norms[query] = normalize(query)
    norm = norms[query]

    if not has_content(norm["normalized"]):
        return _empty_pack(norm, tier=tier, measure=measure, t0=t0)

    # 语料预热放在空查询护栏之后：空查询不碰 Qdrant，
    # 避免冷缓存下的一句「请问一下」触发全量语料扫描。
    await store.warmup()

    query_vec = cache.get("vec", {}).get(norm["normalized"])
    if query_vec is None:
        query_vec = await context.embedder.embed_query(norm["normalized"])
        cache.setdefault("vec", {})[norm["normalized"]] = query_vec

    # ② 双路召回
    vfilter = None
    filters_applied = {}
    if feat["use_version_filter"] and norm["filters"]:
        vfilter = context.vectorstore.build_filter(**norm["filters"])
        filters_applied = dict(norm["filters"])
    sem_key = (norm["normalized"], exact, tuple(sorted(filters_applied.items())))
    sem = cache.get("sem", {}).get(sem_key)
    if sem is None:
        sem = await arecall_semantic(
            query_vec,
            top_k=RECALL_K,
            exact=exact,
            query_filter=vfilter,
            vectorstore=context.vectorstore,
        )
        cache.setdefault("sem", {})[sem_key] = sem
    routes: dict[RecallRoute, Sequence[Candidate]] = {"semantic": sem}
    kw = []
    if feat["use_keyword"]:
        kw_key = (
            norm["normalized"],
            tuple(norm["expanded_terms"]),
            tuple(sorted(filters_applied.items())),
        )
        kw = cache.get("kw", {}).get(kw_key)
        if kw is None:
            # BM25 是纯内存计算，无 await：不包 to_thread，省一次线程切换。
            kw = recall_keyword(norm, top_k=RECALL_K, filters=filters_applied or None, store=store)
            cache.setdefault("kw", {})[kw_key] = kw
        routes["keyword"] = kw

    # ③ RRF 融合
    fused = fuse(routes)

    # ④ 混合重排
    if feat["use_rerank"]:
        rk_key = (
            query,
            tuple((x["chunk_id"], round(x["score"], 8)) for x in fused[:RERANK_POOL]),
        )
        final = cache.get("rerank", {}).get(rk_key)
        if final is None:
            final = await arerank_stage(query, fused, store=store, reranker=context.reranker)
            cache.setdefault("rerank", {})[rk_key] = final
    else:
        final = fused

    # ⑤ 降权、截断、装包、证据投影与 trace
    return _finish(
        norm,
        tier=tier,
        filters_applied=filters_applied,
        sem=sem,
        kw=kw,
        fused=fused,
        final=final,
        use_rerank=feat["use_rerank"],
        top_k=top_k,
        max_per_doc=max_per_doc,
        downweight_lam=downweight_lam,
        measure=measure,
        t0=t0,
        store=store,
    )


async def aretrieve(
    query: str,
    *,
    top_k: int = 5,
    exact: bool = True,
    group_docs: int | None = None,
    max_per_doc: int | None = None,
    include_other_chunks: bool = True,
    context: RetrievalContext | None = None,
) -> EvidencePack:
    """产品检索入口：4 档全链 + 近重复降权 + 多意图并发拆分 + 文档分组展开。

    多意图或显式多地域查询会拆分为多个子查询，以独立调用缓存并发执行；任一子任务
    失败时取消并回收全部兄弟任务，再按原序轮转合并证据包。分组模式下 `top_k` 仅约束
    Stage 1 候选块数，最终证据条数由 `group_docs` 与 token 预算共同决定。

    Args:
        query: 用户原始查询。
        top_k: Stage 1 候选块数上限。
        exact: True 使用精确全扫描，False 使用 HNSW 近似检索。
        group_docs: 分组展开文档份数；0 表示不分组，None 时使用 `GROUP_DOC_LIMIT`。
        max_per_doc: 可选 Stage 1 单文档块数配额。
        include_other_chunks: True 展开整份文档其余块（离线基线默认）；False 仅保留命中块及相邻块。
        context: 显式检索依赖上下文；None 时使用 `DEFAULT_CONTEXT`。

    Returns:
        与单/多意图路径字段一致的 `EvidencePack`。
    """
    limit = GROUP_DOC_LIMIT if group_docs is None else group_docs
    context = context if context is not None else DEFAULT_CONTEXT
    store = context.store
    t0 = time.perf_counter()
    subs = split_intents(query)
    if len(subs) == 1:
        out = await arun_chain(
            query,
            tier=PRODUCT_TIER,
            top_k=top_k,
            exact=exact,
            measure=False,
            downweight_lam=DOWNWEIGHT_LAM,
            max_per_doc=max_per_doc,
            context=context,
        )
        return _group_by_docs(out, limit, include_other_chunks=include_other_chunks, store=store)
    # 显式建 task 以便任一子查询失败时取消并回收全部兄弟任务，避免留下孤儿下游调用
    tasks = [
        asyncio.create_task(
            arun_chain(
                s,
                tier=PRODUCT_TIER,
                top_k=top_k,
                exact=exact,
                measure=False,
                downweight_lam=DOWNWEIGHT_LAM,
                max_per_doc=max_per_doc,
                context=context,
            )
        )
        for s in subs
    ]
    try:
        packs = await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        # 回收被取消/已失败的任务，避免 "Task exception was never retrieved"
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    multi_limit = max(limit, min(len(subs), GROUP_DOC_LIMIT)) if limit > 0 else limit
    return _merge_packs(
        query,
        subs,
        list(packs),
        top_k,
        multi_limit,
        store=store,
        include_other_chunks=include_other_chunks,
        t0=t0,
    )


def _merge_packs(
    query: str,
    subs: list[str],
    packs: list[EvidencePack],
    top_k: int,
    group_limit: int,
    store: CorpusStore,
    *,
    include_other_chunks: bool = True,
    t0: float | None = None,
) -> EvidencePack:
    """轮转合并多个子查询的证据包，并统一经 `_group_by_docs` 展开以保持字段契约一致。"""
    norm = normalize(query)
    elapsed_ms = (
        round((time.perf_counter() - t0) * 1000, 1)
        if t0 is not None
        else round(max((p["stats"]["elapsed_ms"] for p in packs), default=0.0), 1)
    )
    live = [p for p in packs if p.get("query_status") == "ok"]
    if not live:
        empty = _skeleton(norm, tier=PRODUCT_TIER, filters_applied={})
        empty["query_status"] = "empty_query"
        empty["query"]["sub_queries"] = subs
        empty["stats"]["elapsed_ms"] = elapsed_ms
        return _group_by_docs(empty, group_limit, store=store)

    evidence = merge_evidence(live, top_k)
    sub_filters = [p["query"].get("filters_applied") or {} for p in live]
    filters: dict[str, str] = {
        k: v for k, v in sub_filters[0].items() if all(sf.get(k) == v for sf in sub_filters[1:])
    }
    result = _skeleton(norm, tier=PRODUCT_TIER, filters_applied=filters)
    result["query"]["sub_queries"] = subs
    result["evidence"] = evidence
    result["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    result["stats"].update(
        {
            "n_candidates": sum(p["stats"]["n_candidates"] for p in live),
            "n_evidence": len(evidence),
            "top_score": evidence[0]["score"] if evidence else None,
            "elapsed_ms": elapsed_ms,
        }
    )
    return _group_by_docs(
        result, group_limit, include_other_chunks=include_other_chunks, store=store
    )


async def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑一遍检索链并打印证据包与阶段快照。"""
    import argparse

    ap = argparse.ArgumentParser(description="检索链独立验证（不经图、不经模型）")
    ap.add_argument("query")
    ap.add_argument("--tier", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--ann", action="store_true", help="使用 HNSW 近似检索（默认 exact 全扫描）")
    ap.add_argument("--measure", action="store_true", help="附阶段快照")
    args = ap.parse_args(argv)

    out = await arun_chain(
        args.query, tier=args.tier, top_k=args.top_k, exact=not args.ann, measure=args.measure
    )
    q = out["query"]
    print(f"归一：{q['normalized']!r}")
    print(f"线索：{q['clues']}  过滤：{q['filters_applied'] or '无'}")
    if out["query_status"] == "empty_query":
        print(f"空查询（归一后无检索价值）→ 未检索，耗时 {out['stats']['elapsed_ms']} ms")
        return 0
    print(
        f"候选 {out['stats']['n_candidates']} → 装包 {out['stats']['n_evidence']}，"
        f"耗时 {out['stats']['elapsed_ms']} ms"
    )
    print()
    for e in out["evidence"]:
        print(f"[{e['rank']}] {e['doc_id']}《{e['doc_title']}》{e['version']} {e['status']}")
        print(f"    节：{e['section']}  分：{e['score']:.4f}  由：{'+'.join(e['hit_by'])}")
        head = e["content"].replace("\n", " ")[:60]
        print(f"    {head}…")
    print()
    print("来源：", "、".join(out["sources"]))
    if args.measure:
        t = out["trace"]
        for stage in ("recall_semantic", "recall_keyword", "fusion", "rerank"):
            n = len(t[stage])
            print(f"快照 {stage:<15} {n} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
