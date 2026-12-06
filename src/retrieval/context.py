"""检索调用上下文：封装单次检索所需的语料存储与 I/O 端口依赖。"""

from __future__ import annotations

from dataclasses import dataclass

from src.retrieval.corpus import CorpusStore
from src.retrieval.ports import Embedder, Reranker, VectorStore


@dataclass(frozen=True)
class RetrievalContext:
    """不可变的检索依赖集合，便于在调用边界显式传参或测试注入。

    Attributes:
        store: 内存语料存储（元数据回查表与 BM25 索引）。
        embedder: 查询向量编码端口。
        vectorstore: 向量检索、过滤与语料扫描端口。
        reranker: 候选重排打分端口。
    """

    store: CorpusStore
    embedder: Embedder
    vectorstore: VectorStore
    reranker: Reranker
