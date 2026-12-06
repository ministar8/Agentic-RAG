"""会话归属裁决与进程内占用标记。"""

from __future__ import annotations

import threading

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from src.agents.contracts import AgentConfigurable
from src.services.errors import SessionNotFound
from src.services.threads import run_db
from src.stores.sessions import DEFAULT_OWNER, SessionMeta, SessionStore

__all__ = [
    "DEFAULT_OWNER",
    "authorize_session",
    "is_claimed",
    "release",
    "try_claim",
]
# `DEFAULT_OWNER` 由 stores 定义（它同时是表结构的写入默认值），这里转出给 api：
# 归属的语义归 services，api 不该为了一个常量直接依赖 stores。

_busy_sessions: set[str] = set()
_busy_guard = threading.Lock()


def try_claim(session_id: str) -> bool:
    """抢占会话；已在处理中则返回 False，不排队。"""
    with _busy_guard:
        if session_id in _busy_sessions:
            return False
        _busy_sessions.add(session_id)
        return True


def release(session_id: str) -> None:
    """释放会话占用；重复调用无副作用。"""
    with _busy_guard:
        _busy_sessions.discard(session_id)


def is_claimed(session_id: str) -> bool:
    """会话当前是否被占用。"""
    with _busy_guard:
        return session_id in _busy_sessions


async def authorize_session(
    store: SessionStore,
    checkpointer: BaseCheckpointSaver[str] | None,
    owner: str,
    session_id: str,
) -> tuple[SessionMeta | None, CheckpointTuple | None]:
    """裁决会话归属并返回 `(meta, checkpoint_tuple)`；不存在或越权时抛 `SessionNotFound`。

    先查元数据表确认归属，避免越权请求触碰他人 checkpoint；命中元数据时不读
    checkpoint（返回 `(meta, None)`），旧会话无元数据时将已读取的 tuple 交给调用方复用。
    """
    meta = await run_db(store.get, owner, session_id)
    if meta is not None:
        return meta, None
    if await run_db(store.owner_of, session_id) is not None:
        raise SessionNotFound
    tup: CheckpointTuple | None = None
    if checkpointer is not None:
        configurable: AgentConfigurable = {"thread_id": session_id}
        tup = await checkpointer.aget_tuple({"configurable": dict(configurable)})
    if owner != DEFAULT_OWNER and tup is not None:
        raise SessionNotFound
    return None, tup
