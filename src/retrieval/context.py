"""一次检索调用显式持有的依赖集合。"""

from __future__ import annotations

from dataclasses import dataclass

from src.retrieval.corpus import CorpusStore
from src.retrieval.ports import Embedder, Reranker, VectorStore


@dataclass(frozen=True)
class RetrievalContext:
    """检索策略依赖的语料与三个 I/O 端口。"""

    store: CorpusStore
    embedder: Embedder
    vectorstore: VectorStore
    reranker: Reranker
