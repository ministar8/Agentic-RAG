"""双路召回：语义路（await Qdrant）与关键词路（同步 BM25）。

语义路只有向量检索是 I/O；关键词路是纯内存计算，保持同步函数——包一层
`async` 只是让调用方多写一个 `await`，没有并发收益。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qdrant_client import models

from src.retrieval.contracts import Candidate, NormalizedQuery, RoutedCandidate
from src.retrieval.corpus import CorpusStore
from src.retrieval.ports import VectorStore

RECALL_K = 20  # 每路召回条数；放宽实测为负，见 recall_pool_scan.md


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
    """异步语义路召回。投影与排序口径复用 `_semantic_rows` 与向量库适配器。"""
    raw = await vectorstore.search(query_vec, exact=exact, top_k=top_k, query_filter=query_filter)
    return _semantic_rows(raw)


def recall_keyword(
    norm: NormalizedQuery,
    *,
    top_k: int,
    filters: dict[str, str] | None = None,
    store: CorpusStore,
) -> list[RoutedCandidate]:
    """关键词路召回：BM25 检索归一文本（含扩展词），可按元数据等值过滤。"""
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
