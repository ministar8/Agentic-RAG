"""档位链与产品入口：归一 → 双路召回 → RRF 融合 → 混合重排 → 降权 → 打包。

对上层只暴露 `aretrieve(query) -> EvidencePack`。三处 I/O 是 `await`
（查询编码、语义召回、重排）；其余阶段是纯 CPU 同步函数，保证 450 题基线
依赖的打包口径只有一份代码。

分档（每档只多开一个开关，R02）：
    1 归一 + 语义路 + 打包
    2 + 关键词路 + RRF 融合
    3 + 混合重排
    4 + 条件化版本过滤（仅查询问现行时，D25）
    产品配置 = 档 4 + 模板降权（U05）

查询改写不在检索链内；它属于编排层的决策，因为「是否重试」属于编排而非检索策略。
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

# 产品入口使用的档位。提为常量供编排层写进 meta.retrieval_tier，
# 使「这个答案用的哪档检索」可追溯，避免两处各写一个 4 而漂移。
PRODUCT_TIER = 4

TIER_FEATURES = {
    1: {"use_keyword": False, "use_rerank": False, "use_version_filter": False},
    2: {"use_keyword": True, "use_rerank": False, "use_version_filter": False},
    3: {"use_keyword": True, "use_rerank": True, "use_version_filter": False},
    4: {"use_keyword": True, "use_rerank": True, "use_version_filter": True},
}


def _skeleton(norm: NormalizedQuery, *, tier: int, filters_applied: dict[str, str]) -> EvidencePack:
    """证据包的公共骨架：空查询与正常查询共用同一份字段，避免两条路径漂移。

    `query_status` 是**包级**状态（`ok` / `empty_query`），与 `evidence[].status`
    （文档效力：现行有效 / 已废止）分属两个层级，不要混用。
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
    """检索链的后半段：降权 → top_k 截断 → 预算装包 → 证据投影 → trace。

    **纯同步、无 I/O**：降权、截断、装包、投影都是内存计算，包一层 `async` 只会
    多一个 await 点。把它抽出来的意义在于：450 题基线依赖的打包口径（保底块、
    单文档上限、预算缩放、确定性排序）只有一处代码，改异步不可能悄悄改掉它。
    """
    if downweight_lam > 0:
        final = downweight(final, downweight_lam, store=store)

    selected = _select_top_k(final, top_k, max_per_doc)
    packed = pack(selected, store=store)

    pack_sorted = corpus.det_sort(packed, "score") if packed else []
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
        result["trace"] = _trace(sem, kw, fused, final, packed, selected, use_rerank=use_rerank)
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
    """各阶段快照。未开重排的档，rerank 段落回融合结果（口径与旧版一致）。"""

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
    """检索链主体（唯一的实现）。

    三处 I/O 是 `await`：查询编码、语义召回、cross-encoder 重排；其余阶段
    全部是纯 CPU 同步函数（`_finish` / `_trace`），因此 450 题基线的打包口径
    只有一份代码，异步化不可能悄悄改掉它。

    缓存结构是 norm/vec/sem/kw/rerank 五段 dict；只缓存**已完成**的结果——
    await 期间失败不会写半成品进缓存。

    Args:
        query: 用户原始查询。
        tier: 档位 1–4。
        top_k: 证据条数上限。
        exact: True 全扫描，False HNSW。
        measure: True 附各阶段快照。
        cache: 跨调用共享的缓存；None 时本次调用内自建。
        downweight_lam: U05 降权系数，0 表示关闭。
        max_per_doc: 可选文档配额。
        context: 显式检索依赖；None 时使用默认组合入口。

    Returns:
        EvidencePack（`evidence` 条数 ≤ top_k）。

    Raises:
        ValueError: tier / top_k 非法。
        EmbeddingError / RerankError / QdrantUnavailable: 下游失败，不静默降级。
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

    # 语料缓存放在空查询护栏**之后**：与同步版对齐——空查询不碰 Qdrant。
    # 放前面会让冷缓存下的一句「请问一下」也触发 491 块全量扫描。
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
        rk_key = (query, tuple(x["chunk_id"] for x in fused[:RERANK_POOL]))
        final = cache.get("rerank", {}).get(rk_key)
        if final is None:
            final = await arerank_stage(query, fused, store=store, reranker=context.reranker)
            cache.setdefault("rerank", {})[rk_key] = final
    else:
        final = fused

    # ⑤⑥ 与同步链共用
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
    context: RetrievalContext | None = None,
) -> EvidencePack:
    """产品入口：tier 4 全链 + U05 降权 + 多意图分解 + 文档分组证据包。

    **多意图子查询并发跑**（显式建 task 再 gather）：这是检索链上唯一真正的
    延迟收益点——两个子查询各自要 embed + 检索 + 重排，串行是两倍等待，
    并发后取最大值。单意图路径只是一次 `arun_chain`。

    并发安全：各子查询用**独立的 cache dict**，避免共享 dict 在 await 交错时
    互相覆盖；语料缓存是只读共享，无写冲突。合并顺序按 `subs` 原序（gather 保序），
    因此 `merge_evidence` 的输入顺序可复现。

    分组模式下 `top_k` 只约束 Stage 1 候选块数，最终 evidence 条数由 `group_docs`
    与 token 预算决定；`group_docs=0` 回到旧口径。

    Args:
        query: 用户原始查询。
        top_k: Stage 1 候选块数上限。
        exact: True 全扫描。
        group_docs: 文档份数；0 回到旧口径，None 用 GROUP_DOC_LIMIT。
        max_per_doc: 可选 Stage 1 文档配额。
        context: 显式检索依赖；None 时使用默认组合入口。

    Returns:
        EvidencePack（字段集合在单/多意图两条路径上一致）。
    """
    limit = GROUP_DOC_LIMIT if group_docs is None else group_docs
    context = context if context is not None else DEFAULT_CONTEXT
    store = context.store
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
        return _group_by_docs(out, limit, store=store)
    # 显式建 task 而不是裸 gather：任一子查询失败时**取消兄弟任务**再传播。
    # 裸 gather 只传播第一个异常，其余任务继续在后台打 TEI/Qdrant——
    # 失败请求留下无人消费结果的下游调用，高并发下会放大故障。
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
    return _merge_packs(query, subs, list(packs), top_k, limit, store=store)


def _merge_packs(
    query: str,
    subs: list[str],
    packs: list[EvidencePack],
    top_k: int,
    group_limit: int,
    store: CorpusStore,
) -> EvidencePack:
    """把子查询的证据包合并成一个。

    两条路径都走 `_group_by_docs`，否则 `query` / `stats` 字段集合会不一致
    （`test_contract_fields_match_single_path` 守这条契约）。
    """
    norm = normalize(query)
    live = [p for p in packs if p.get("query_status") == "ok"]
    if not live:
        empty = _skeleton(norm, tier=PRODUCT_TIER, filters_applied={})
        empty["query_status"] = "empty_query"
        empty["query"]["sub_queries"] = subs
        return _group_by_docs(empty, group_limit, store=store)

    evidence = merge_evidence(live, top_k)
    filters: dict[str, str] = {}
    for p in live:
        filters.update(p["query"].get("filters_applied") or {})
    result = _skeleton(norm, tier=PRODUCT_TIER, filters_applied=filters)
    result["query"]["sub_queries"] = subs
    result["evidence"] = evidence
    result["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    result["stats"].update(
        {
            "n_candidates": sum(p["stats"]["n_candidates"] for p in live),
            "n_evidence": len(evidence),
            "top_score": evidence[0]["score"] if evidence else None,
            "elapsed_ms": round(sum(p["stats"]["elapsed_ms"] for p in live), 1),
        }
    )
    return _group_by_docs(result, group_limit, store=store)


async def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑一遍检索链并打印证据包与阶段快照。"""
    import argparse

    ap = argparse.ArgumentParser(description="检索链独立验证（不经图、不经模型）")
    ap.add_argument("query")
    ap.add_argument("--tier", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--ann", action="store_true", help="产品路径 HNSW（默认 exact）")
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
