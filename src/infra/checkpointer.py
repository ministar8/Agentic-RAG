"""LangGraph checkpointer 工厂：会话状态**存在哪**，由这里决定。

为什么在 `infra/` 而不是 `memory/`：`memory/` 描述"记忆的语义"（短期会话、
长期偏好、什么该记），`infra/` 描述"用什么存"。换后端（内存 → SQLite →
Postgres）只改这一处，`memory/` 的语义层不受影响。

**只有异步 saver**：`AsyncSqliteSaver` 的读写都是 `await`，与图、工具、检索走
同一个事件循环；`InMemorySaver` 同时实现同步与异步协议，异步链只调用 `a*`
方法。同步 `SqliteSaver` 已删除——它在事件循环里会阻塞，留着就是让人误用。

**评测与 CLI 不要挂 checkpointer。** 挂上之后 state 按 `thread_id` 累积：
同一线程跑第二题会带上一题的 `pack` 与 `trace`（`trace` 是 `operator.add`），
指标和 trace 长度都会失真。所以 `agents.run.arun()` 默认不挂，服务层才注入。
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from src.infra import settings as C


async def build_checkpointer(kind: str | None = None) -> BaseCheckpointSaver[str]:
    """按类型返回 checkpointer：memory（默认，进程内）/ sqlite（持久化，重启不丢）。

    sqlite 分支惰性 import，memory 分支不拖 `aiosqlite` 依赖。

    Args:
        kind: memory / sqlite；None 时取 `C.CHECKPOINTER_KIND`，缺省 memory。

    Returns:
        已 `setup()` 完成的异步 saver。

    Raises:
        ValueError: `kind` 不在支持列表里。
    """
    name = (kind or C.CHECKPOINTER_KIND or "memory").strip().lower()
    if name == "memory":
        # InMemorySaver 是 1.x 的正名，MemorySaver 只是它的历史别名
        return InMemorySaver()
    if name == "sqlite":
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        C.SESSION_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(C.SESSION_DB))
        await conn.execute("PRAGMA journal_mode=WAL")
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        return saver
    raise ValueError(f"未知 checkpointer={name!r}（支持 memory / sqlite）")
