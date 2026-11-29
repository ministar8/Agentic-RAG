"""RRF 融合与混合重排：把双路候选合成一个确定性排序。

融合是纯 CPU；重排只有 cross-encoder 调用是 `await`。α 混合公式只在这里
实现一份——重复实现的漂移只会体现在指标上，很难查。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.retrieval.contracts import Candidate, FusedCandidate, RecallRoute
from src.retrieval.corpus import CorpusStore, det_sort
from src.retrieval.ports import Reranker

RRF_K = 60  # RRF 常数
# 不要放大：50/50 实测产品 −1.77pp，见 recall_pool_scan.md。
RERANK_POOL = 20
# 重排分数混合（U02 定稿）：score = α·重排分 + (1−α)·融合分（池内 min-max 归一）。
# 实测：纯重排接管排序 −0.4pp、加相对阈值 −3.9pp（正确块被砍，档 3 的元凶）；
# 混合优于纯融合。设计当时档2→3 +1.32pp、叠加降权 0.7867→0.8056；
# 当前报告（H1 确定性修复后）档2→3 +0.91pp、降权 0.8003→0.8067。
# 数字随重排服务端抖动与排序口径变化，**以 data/eval/reports/retrieval_eval.md 为准**。
RERANK_BLEND_ALPHA = 0.6


def fuse(
    routes: Mapping[RecallRoute, Sequence[Candidate]], *, rrf_k: int | None = None
) -> list[FusedCandidate]:
    """未加权的普通 RRF：score = Σ 1/(k + rank)。rank 用各路内部名次。

    rank 必须存在——缺失会让 RRF 退化成「命中路数投票」（踩过的坑）。
    返回项带 score（融合分）与 hit_by（命中路名）；同块多路命中分数自然叠加。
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
    """把重排分与融合分按 α 混合（池内 min-max 归一），再确定性排序。

    混合公式是本文的检索策略（U02），抽出来单独一份，别在别处再写一遍——
    重复实现的漂移只会体现在指标上、很难查。
    """
    rf = [it["score"] for it in pool_items]

    def minmax(vals: list[float]) -> list[float]:
        lo, hi = min(vals), max(vals)
        span = hi - lo
        return [(v - lo) / span if span > 0 else 0.0 for v in vals]

    rr_n, rf_n = minmax(rr), minmax(rf)
    for it, rn, fn in zip(pool_items, rr_n, rf_n):
        it["score"] = float(alpha * rn + (1 - alpha) * fn)
    return det_sort(pool_items)


def _rerank_pool(
    fused: list[FusedCandidate], pool: int | None, alpha: float | None, store: CorpusStore
) -> tuple[list[FusedCandidate], list[str], float]:
    """重排的公共前置：取池、取正文、定 α。返回 (pool_items, texts, alpha)。

    不改入参（fused 元素可能是缓存共享的）。
    """
    pool_items = [x.copy() for x in fused[: RERANK_POOL if pool is None else pool]]
    if not pool_items:
        return [], [], RERANK_BLEND_ALPHA if alpha is None else alpha
    meta = store.metadata()
    texts = [meta[c["chunk_id"]]["text"] for c in pool_items]
    return pool_items, texts, RERANK_BLEND_ALPHA if alpha is None else alpha


async def arerank_stage(
    query: str,
    fused: list[FusedCandidate],
    *,
    pool: int | None = None,
    blend_alpha: float | None = None,
    store: CorpusStore,
    reranker: Reranker,
) -> list[FusedCandidate]:
    """异步重排。取池与混合公式复用 `_rerank_pool` / `_blend`，只换传输层。"""
    pool_items, texts, alpha = _rerank_pool(fused, pool, blend_alpha, store)
    if not pool_items:
        return []
    return _blend(pool_items, await reranker.rerank(query, texts), alpha)
