"""基础设施层：配置、日志、外部服务客户端。

**这个文件故意不 import 任何东西。** 本包同时装着两类模块：

- 零框架：`settings` / `logging` / `embeddings` / `vectorstore`
- 依赖框架：`llm`（langchain-core）/ `checkpointer`（langgraph）

`retrieval/` 需要 `vectorstore` 与 `settings`，而它必须保持零框架（R20）。
只要 `__init__.py` 里出现 `from .llm import ...` 或 `from .checkpointer import ...`，
一次 `import src.infra.vectorstore` 就会把 langgraph 拖进检索链——静态检查只能
事后发现，进程里已经加载完了。

所以约定：**依赖一律显式到模块**，`from src.infra import settings` /
`from src.infra.vectorstore import search`，不要 `from src.infra import *`。
"""

__all__: list[str] = []
