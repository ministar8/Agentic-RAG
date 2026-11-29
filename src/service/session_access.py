"""会话归属裁决与进程内占用标记。"""

from __future__ import annotations

import threading

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.contracts import AgentConfigurable
from src.service.errors import SessionNotFound
from src.service.store import DEFAULT_OWNER, SessionMeta, SessionStore

_busy_threads: set[str] = set()
_busy_guard = threading.Lock()


def try_claim(thread_id: str) -> bool:
    """抢占会话；已在处理中则返回 False，不排队。"""
    with _busy_guard:
        if thread_id in _busy_threads:
            return False
        _busy_threads.add(thread_id)
        return True


def release(thread_id: str) -> None:
    """释放会话占用；重复调用无副作用。"""
    with _busy_guard:
        _busy_threads.discard(thread_id)


def is_claimed(thread_id: str) -> bool:
    """会话当前是否被占用。"""
    with _busy_guard:
        return thread_id in _busy_threads


async def thread_exists(checkpointer: BaseCheckpointSaver[str] | None, thread_id: str) -> bool:
    """Checkpoint 里有没有这个 thread。"""
    if checkpointer is None:
        return False
    configurable: AgentConfigurable = {"thread_id": thread_id}
    return await checkpointer.aget_tuple({"configurable": dict(configurable)}) is not None


async def authorize_session(
    store: SessionStore,
    checkpointer: BaseCheckpointSaver[str] | None,
    owner: str,
    thread_id: str,
) -> SessionMeta | None:
    """放行返回元数据；老 thread 返回 None，其余一律视为不存在。"""
    meta = store.get(owner, thread_id)
    if meta is not None:
        return meta
    if store.owner_of(thread_id) is not None:
        raise SessionNotFound
    if owner != DEFAULT_OWNER and await thread_exists(checkpointer, thread_id):
        raise SessionNotFound
    return None
