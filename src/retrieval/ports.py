"""检索链依赖端口；具体实现由组合根注入。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from qdrant_client import models

from src.retrieval.contracts import Candidate, ChunkRow


class Embedder(Protocol):
    """把查询文本编码为向量。"""

    async def embed_query(self, text: str) -> np.ndarray:
        """编码单条查询。"""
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
        """按确定性顺序检索候选。"""
        ...


class Reranker(Protocol):
    """对查询与候选正文打分。"""

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        """返回与正文等长的相关性分数。"""
        ...
