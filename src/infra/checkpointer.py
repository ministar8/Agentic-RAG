"""LangGraph checkpointer 工厂：会话状态**存在哪**，由这里决定。

为什么在 `infra/` 而不是 `memory/`：`memory/` 描述"记忆的语义"（短期会话、
长期偏好、什么该记），`infra/` 描述"用什么存"。换后端（内存 → SQLite →
Postgres）只改这一处，`memory/` 的语义层不受影响。

**评测与 CLI 不要挂 checkpointer。** 挂上之后 state 按 `thread_id` 累积：
同一线程跑第二题会带上一题的 `evidence` 与 `trace`（`trace` 是 `operator.add`），
指标和 trace 长度都会失真。所以 `graph.run()` 默认不挂，服务层才注入。

用法（服务层）::

    graph = build_graph(checkpointer=build_checkpointer())
    graph.invoke(
        {"question": q}, config={"configurable": {"thread_id": session_id}, "recursion_limit": 25}
    )
"""

from __future__ import annotations

import sqlite3

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from src.infra import settings as C


def build_checkpointer(kind: str | None = None) -> BaseCheckpointSaver[str]:
    """按类型返回 checkpointer：memory（默认，进程内）/ sqlite（持久化，重启不丢）。

    sqlite 分支惰性 import，memory 分支不拖 `langgraph-checkpoint-sqlite` 依赖。
    """
    name = (kind or C.CHECKPOINTER_KIND or "memory").strip().lower()
    if name == "memory":
        # InMemorySaver 是 1.x 的正名，MemorySaver 只是它的历史别名
        return InMemorySaver()
    if name == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        C.SESSION_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(C.SESSION_DB), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    raise ValueError(f"未知 checkpointer={name!r}（支持 memory / sqlite）")
