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
    """放行返回 `(元数据, 读到的 checkpoint)`；不存在或不属于调用方则抛 SessionNotFound。

    **顺序**：先查归属（两次 store 查询都走 `run_db`），确认不是别人的会话之后才读
    checkpoint。越权请求不会碰到对方的数据，也不会把读文件的成本花在一个 404 上。

    **为什么把 tuple 交出去**：判断老会话是否存在只能读 checkpoint；读都读了，调用方
    （详情、历史）正好要用它的 `turns` 与 `ts`——返回它就不用再读一次。元数据命中时
    不读 checkpoint，第二个元素为 `None`。

    只关心元数据的调用方（重命名、删除）忽略第二个元素即可。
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
