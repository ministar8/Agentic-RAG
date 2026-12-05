"""基础设施层：配置、日志、外部服务客户端与持久化后端。

本文件刻意留空（不导出任何子模块），以隔离两类依赖：
- 零框架：`settings` / `logging` / `embeddings` / `reranker` / `vectorstore` / `adapters`
- 框架相关：`llm`（langchain-core）/ `checkpointer`（langgraph）

`retrieval/` 必须保持零框架（R20）；若在此处 re-export 框架模块，导入
`src.infra.vectorstore` 时便会隐式加载 langgraph。
调用方一律显式按子模块导入，如 `from src.infra import settings` 或
`from src.infra.vectorstore import asearch`。
"""

__all__: list[str] = []
