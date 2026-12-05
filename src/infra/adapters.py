"""基础设施适配器：把现有函数契约包装成检索端口。"""

from __future__ import annotations

import numpy as np
from qdrant_client import models

from src.infra import embeddings, reranker, vectorstore
from src.infra.vectorstore import ScannedChunk, VectorHit


class HttpEmbedder:
    """TEI embedding 适配器。"""

    async def embed_query(self, text: str) -> np.ndarray:
        """编码单条查询。"""
        return await embeddings.aembed_query(text)


class QdrantVectorStore:
    """Qdrant 检索与语料扫描适配器。"""

    def build_filter(self, **eq_fields: str | int | bool | None) -> models.Filter | None:
        """构造元数据等值过滤器。"""
        return vectorstore.build_filter(**eq_fields)

    async def search(
        self,
        query_vec: np.ndarray,
        *,
        exact: bool,
        top_k: int,
        query_filter: models.Filter | None = None,
    ) -> list[VectorHit]:
        """检索向量候选。"""
        return await vectorstore.asearch(
            query_vec, exact=exact, top_k=top_k, query_filter=query_filter
        )

    async def scan(self) -> list[ScannedChunk]:
        """扫描完整语料。"""
        return await vectorstore.ascan_points()


class HttpReranker:
    """TEI reranker 适配器。"""

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        """对候选正文打分。"""
        return await reranker.arerank_scores(query, texts)
