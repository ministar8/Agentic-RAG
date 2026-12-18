"""RRF 多路融合与混合重排（在线检索链第 ③④ 步）。

提供纯 CPU 的无权重 RRF 融合（`fuse`）与异步 cross-encoder 混合重排（`arerank_stage`），
均保证 `(-score, chunk_id)` 确定性排序。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.retrieval.contracts import Candidate, FusedCandidate, RecallRoute
from src.retrieval.corpus import CorpusStore, det_sort
from src.retrieval.ports import Reranker

# RRF 平滑常数：单路贡献 1 / (RRF_K + rank)。
RRF_K = 60

# 进入 cross-encoder 重排的融合候选池大小。
RERANK_POOL = 20

# 混合重排权重：score = alpha * norm(rerank) + (1 - alpha) * norm(fusion)（池内 min-max）。
RERANK_BLEND_ALPHA = 0.6


def fuse(
    routes: Mapping[RecallRoute, Sequence[Candidate]], *, rrf_k: int | None = None
) -> list[FusedCandidate]:
    """未加权的普通 RRF：score = Σ 1/(k + rank)，`rank` 使用各路内部名次。

    `rank` 必须存在——缺失会让 RRF 退化成「命中路数投票」。
    同块被多路命中时分数自然叠加，`hit_by` 记录所有命中的召回路由。

    Args:
        routes: 路由名到该路候选序列的映射。
        rrf_k: RRF 平滑常数；None 时使用 `RRF_K`。

    Returns:
        按 `(-score, chunk_id)` 确定性排序的融合候选列表。
    """
    k = RRF_K if rrf_k is None else rrf_k
    acc: dict[str, FusedCandidate] = {}
    for route, hits in routes.items():
        for h in hits:
            item = acc.setdefault(
                h["chunk_id"],
                {
                    "chunk_id": h["chunk_id"],
                    "doc_id": h["doc_id"],
                    "score": 0.0,
                    "hit_by": [],
                },
            )
            item["score"] += 1.0 / (k + h["rank"])
            if route not in item["hit_by"]:
                item["hit_by"].append(route)
    return det_sort(list(acc.values()))


def _blend(pool_items: list[FusedCandidate], rr: list[float], alpha: float) -> list[FusedCandidate]:
    """将重排分与融合分在池内 min-max 归一后按 `alpha` 混合，并确定性排序。

    Args:
        pool_items: 待重排候选副本列表（原地更新 `score`）。
        rr: cross-encoder 返回的相关性分数，与 `pool_items` 一一对应。
        alpha: 重排分权重，`1 - alpha` 为 RRF 融合分权重。

    Returns:
        按混合分 `(-score, chunk_id)` 确定性排序后的候选列表。
    """
    if len(rr) != len(pool_items):
        raise ValueError(f"重排分数长度不匹配：期望 {len(pool_items)}，得到 {len(rr)}")
    rf = [it["score"] for it in pool_items]

    def minmax(vals: list[float]) -> list[float]:
        if len(vals) == 1:
            return [1.0]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        return [(v - lo) / span if span > 0 else 0.0 for v in vals]

    rr_n, rf_n = minmax(rr), minmax(rf)
    for it, rn, fn in zip(pool_items, rr_n, rf_n, strict=True):
        it["score"] = float(alpha * rn + (1 - alpha) * fn)
    return det_sort(pool_items)


def _rerank_pool(
    fused: list[FusedCandidate], pool: int | None, alpha: float | None, store: CorpusStore
) -> tuple[list[FusedCandidate], list[str], float]:
    """截取重排候选池并读取正文（浅拷贝候选，避免修改缓存共享的入参）。

    Args:
        fused: RRF 融合后的候选列表。
        pool: 候选池上限；None 时使用 `RERANK_POOL`。
        alpha: 混合权重；None 时使用 `RERANK_BLEND_ALPHA`。
        store: 提供块正文的已预热语料存储。

    Returns:
        `(pool_items, texts, alpha)` 三元组。
    """
    limit = RERANK_POOL if pool is None else pool
    resolved_alpha = RERANK_BLEND_ALPHA if alpha is None else alpha
    if limit <= 0 or not fused:
        return [], [], resolved_alpha
    pool_items = [x.copy() for x in fused[:limit]]
    meta = store.metadata()
    texts = [meta[c["chunk_id"]]["text"] for c in pool_items]
    return pool_items, texts, resolved_alpha


async def arerank_stage(
    query: str,
    fused: list[FusedCandidate],
    *,
    pool: int | None = None,
    blend_alpha: float | None = None,
    store: CorpusStore,
    reranker: Reranker,
) -> list[FusedCandidate]:
    """异步重排阶段：取融合前 `pool` 条候选，调用 cross-encoder 打分并与融合分混合。

    Args:
        query: 用户原始查询（保留自然语言语序供 cross-encoder 理解）。
        fused: RRF 融合后的候选列表（不会原地修改）。
        pool: 重排池大小；None 时使用 `RERANK_POOL`。
        blend_alpha: 重排分混合权重；None 时使用 `RERANK_BLEND_ALPHA`。
        store: 提供候选块正文的已预热语料存储。
        reranker: cross-encoder 重排端口实现。

    Returns:
        混合重排并确定性排序后的候选列表；输入为空时返回空列表。
    """
    pool_items, texts, alpha = _rerank_pool(fused, pool, blend_alpha, store)
    if not pool_items:
        return []
    return _blend(pool_items, await reranker.rerank(query, texts), alpha)
