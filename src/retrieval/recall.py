"""双路召回（在线检索链第 ② 步）：语义路异步检索向量库，关键词路同步检索内存 BM25。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qdrant_client import models

from src.retrieval.contracts import Candidate, NormalizedQuery, RoutedCandidate
from src.retrieval.corpus import CorpusStore
from src.retrieval.ports import VectorStore

# 单路默认召回候选条数上限。
RECALL_K = 20


def _semantic_rows(raw: Sequence[Candidate]) -> list[RoutedCandidate]:
    """把向量库命中投影成候选条目（标注 route=semantic）。"""
    return [
        {
            "chunk_id": h["chunk_id"],
            "doc_id": h["doc_id"],
            "score": h["score"],
            "rank": h["rank"],
            "route": "semantic",
        }
        for h in raw
    ]


async def arecall_semantic(
    query_vec: np.ndarray,
    *,
    top_k: int,
    exact: bool,
    query_filter: models.Filter | None = None,
    vectorstore: VectorStore,
) -> list[RoutedCandidate]:
    """异步语义路召回，经由向量库适配器按确定性顺序返回带路由标记的候选。

    Args:
        query_vec: 编码后的查询向量。
        top_k: 语义召回条数上限。
        exact: True 使用全扫描精确检索，False 使用 HNSW 近似检索。
        query_filter: 可选元数据等值过滤器。
        vectorstore: 向量检索端口实现。

    Returns:
        标注 `route="semantic"` 的候选列表。
    """
    raw = await vectorstore.search(query_vec, exact=exact, top_k=top_k, query_filter=query_filter)
    return _semantic_rows(raw)


def recall_keyword(
    norm: NormalizedQuery,
    *,
    top_k: int,
    filters: dict[str, str] | None = None,
    store: CorpusStore,
) -> list[RoutedCandidate]:
    """关键词路召回：用 BM25 检索归一文本（拼入别名扩展词），并按元数据等值后置过滤。

    注意：过滤在 BM25 `top_k` 截断之后执行，启用 `filters` 时返回条数可能少于 `top_k`。

    Args:
        norm: 归一化后的查询对象。
        top_k: BM25 初筛条数上限。
        filters: 可选元数据字段等值过滤表（如 `{"status": "现行有效"}`）。
        store: 已预热的语料与 BM25 索引存储。

    Returns:
        标注 `route="keyword"` 且按过滤后顺序重编 `rank` 的候选列表。
    """
    q = norm["normalized"]
    if norm["expanded_terms"]:
        q = q + " " + " ".join(norm["expanded_terms"])
    hits = store.bm25_index().search(q, top_k=top_k)
    out: list[RoutedCandidate] = []
    meta = store.metadata()
    for h in hits:
        row = meta[h["chunk_id"]]
        if filters and any(row.get(k) != v for k, v in filters.items()):
            continue
        out.append(
            {
                "chunk_id": h["chunk_id"],
                "doc_id": row["doc_id"],
                "score": h["score"],
                "rank": len(out) + 1,
                "route": "keyword",
            }
        )
    return out
