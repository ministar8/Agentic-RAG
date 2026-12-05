"""LangGraph checkpointer 工厂：管理会话状态的持久化后端。

与 `memory/` 分工：`memory/` 定义记忆投影语义，本模块负责存储后端选型与连接关闭。
仅提供异步 saver（`AsyncSqliteSaver` / `InMemorySaver`）；评测与单题 CLI 默认不注入
checkpointer，避免跨题累积 `messages`/`turn`/`history` 污染评测结果。
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from src.infra import settings as C


async def build_checkpointer(kind: str | None = None) -> BaseCheckpointSaver[str]:
    """按类型构造并初始化异步 checkpointer（默认 `sqlite`，测试可显式传 `memory`）。

    Args:
        kind: `"sqlite"`（惰性导入 `aiosqlite`）或 `"memory"`；None 时默认 `"sqlite"`。

    Raises:
        ValueError: `kind` 不在支持列表内。
    """
    name = (kind or "sqlite").strip().lower()
    if name == "memory":
        return InMemorySaver()
    if name == "sqlite":
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        C.SESSION_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(C.SESSION_DB))
        try:
            await conn.execute("PRAGMA journal_mode=WAL")
            saver = AsyncSqliteSaver(conn)
            await saver.setup()
            return saver
        except BaseException:
            await conn.close()
            raise
    raise ValueError(f"未知 checkpointer={name!r}（支持 memory / sqlite）")


async def aclose_checkpointer(saver: BaseCheckpointSaver[str]) -> None:
    """统一关闭 saver 底层连接（`BaseCheckpointSaver` 抽象本身无 close 方法）。"""
    conn = getattr(saver, "conn", None)
    if conn is not None:
        await conn.close()
