"""检索层的默认组合根。

`src/retrieval/` 内仅本模块允许导入 `src.infra.*`（由 `scripts/check_deps.py` 校验）。
服务或测试也可调用 `build_retrieval_context()` 创建隔离的依赖上下文。
"""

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


# 进程默认上下文（仅装配惰性适配器，模块导入时不触发 I/O）。
DEFAULT_CONTEXT = build_retrieval_context()


async def awarmup() -> WarmupResult:
    """预热默认检索上下文的语料与 BM25 索引缓存。"""
    return await DEFAULT_CONTEXT.store.warmup()
