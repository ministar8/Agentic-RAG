"""检索模块的默认组合入口；服务与测试可创建独立上下文。"""

from __future__ import annotations

from src.infra.adapters import HttpEmbedder, HttpReranker, QdrantVectorStore
from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import WarmupResult
from src.retrieval.corpus import CorpusStore


def build_retrieval_context() -> RetrievalContext:
    """组装一套使用真实基础设施的检索依赖。"""
    vectorstore = QdrantVectorStore()
    return RetrievalContext(
        store=CorpusStore(scanner=vectorstore),
        embedder=HttpEmbedder(),
        vectorstore=vectorstore,
        reranker=HttpReranker(),
    )


DEFAULT_CONTEXT = build_retrieval_context()


async def awarmup() -> WarmupResult:
    """预热默认检索上下文。"""
    return await DEFAULT_CONTEXT.store.warmup()


def reset_caches() -> None:
    """重置默认检索上下文。"""
    DEFAULT_CONTEXT.store.reset()
