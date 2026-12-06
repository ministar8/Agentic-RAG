"""检索链依赖端口（Protocol）；具体基础设施实现由 `bootstrap` 注入。

本模块仅定义抽象接口，使检索逻辑与底层 HTTP / Qdrant 客户端解耦，并保持零框架依赖。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from qdrant_client import models

from src.retrieval.contracts import Candidate, ChunkRow


class Embedder(Protocol):
    """把查询文本编码为向量。"""

    async def embed_query(self, text: str) -> np.ndarray:
        """编码单条查询文本为向量。

        Args:
            text: 待编码的查询文本。

        Returns:
            一维浮点向量。
        """
        ...


class CorpusScanner(Protocol):
    """扫描向量库中的完整语料。"""

    async def scan(self) -> Sequence[ChunkRow]:
        """返回完整语料行。"""
        ...


class VectorStore(CorpusScanner, Protocol):
    """向量检索、过滤与语料扫描。"""

    def build_filter(self, **eq_fields: str | int | bool | None) -> models.Filter | None:
        """构造元数据等值过滤器。"""
        ...

    async def search(
        self,
        query_vec: np.ndarray,
        *,
        exact: bool,
        top_k: int,
        query_filter: models.Filter | None = None,
    ) -> Sequence[Candidate]:
        """按确定性顺序检索向量候选。

        Args:
            query_vec: 查询向量。
            exact: True 使用精确全扫描，False 使用 HNSW 近似检索。
            top_k: 返回候选数上限。
            query_filter: 可选元数据过滤条件。

        Returns:
            按 `(-score, chunk_id)` 排序且已编排 `rank` 的候选序列。
        """
        ...


class Reranker(Protocol):
    """对查询与候选正文打分。"""

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        """计算查询与各候选正文的相关性分数。

        Args:
            query: 原始查询文本。
            texts: 候选块正文列表。

        Returns:
            与 `texts` 等长、按原序对应的相关性分数列表。
        """
        ...
