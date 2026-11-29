"""会话应用服务：CRUD、checkpoint 投影与删除流程，不依赖 HTTP。"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.contracts import AgentConfigurable
from src.memory.sessions import (
    DEFAULT_SESSION_LIMIT,
    SessionProjection,
    list_sessions,
    session_history,
)
from src.service.contracts import SessionDetailResponse, SessionRow
from src.service.errors import BadRequest, Conflict, SessionBusy, SessionNotFound
from src.service.session_access import (
    authorize_session,
    release,
    thread_exists,
    try_claim,
)
from src.service.store import DEFAULT_OWNER, SessionMeta, SessionStore, title_from_question


def _session_row(
    thread_id: str,
    meta: SessionMeta | None,
    projection: SessionProjection | None,
) -> SessionRow:
    """合并 store 元数据与 checkpoint 投影。"""
    last_question = projection["last_question"] if projection is not None else ""
    projected_at = projection["updated_at"] if projection is not None else ""
    row: SessionRow = {
        "thread_id": thread_id,
        "title": meta.title if meta else "",
        "last_question": last_question,
        "created_at": meta.created_at if meta else "",
        "updated_at": max(projected_at, meta.updated_at if meta else ""),
    }
    if not row["title"]:
        row["title"] = title_from_question(row["last_question"])
    return row


async def _delete_thread_state(cp: BaseCheckpointSaver[str], thread_id: str) -> bool:
    """删除 checkpoint；失败时保留 store 行，便于用户重试。"""
    configurable: AgentConfigurable = {"thread_id": thread_id}
    existed = await cp.aget_tuple({"configurable": dict(configurable)}) is not None
    async_deleter = getattr(cp, "adelete_thread", None)
    if async_deleter is not None:
        await async_deleter(thread_id)
        return existed
    sync_deleter = getattr(cp, "delete_thread", None)
    if sync_deleter is None:
        raise RuntimeError(f"checkpointer 不支持 delete_thread，无法安全删除 thread={thread_id}")
    sync_deleter(thread_id)
    return existed


class SessionService:
    """会话生命周期用例。"""

    def __init__(self, *, checkpointer: BaseCheckpointSaver[str], sessions: SessionStore) -> None:
        """接收 checkpoint 与会话元数据存储。"""
        self.checkpointer = checkpointer
        self.sessions = sessions

    def create(self, owner: str, title: str | None, thread_id: str | None) -> SessionMeta:
        """创建会话，并把归属冲突映射为 Conflict。"""
        try:
            return self.sessions.create(owner, title, thread_id)
        except ValueError as exc:
            if thread_id and self.sessions.owner_of(thread_id) not in (None, owner):
                raise Conflict("会话已存在") from exc
            raise BadRequest(str(exc)) from exc

    async def list(self, owner: str, limit: int = DEFAULT_SESSION_LIMIT) -> list[SessionRow]:
        """合并 store 与 checkpoint，按最近活跃倒序返回。"""
        if limit < 1:
            raise ValueError("limit 必须大于 0")
        projections = {
            p["thread_id"]: p for p in await list_sessions(self.checkpointer, limit=None)
        }
        owners = self.sessions.owners()
        rows = {
            meta.thread_id: _session_row(meta.thread_id, meta, projections.get(meta.thread_id))
            for meta in self.sessions.list(owner)
        }
        if owner == DEFAULT_OWNER:
            for tid, projection in projections.items():
                if owners.get(tid) not in (None, owner):
                    continue
                rows.setdefault(tid, _session_row(tid, None, projection))
        ordered = sorted(rows.values(), key=lambda row: row["updated_at"], reverse=True)
        return ordered[:limit]

    async def detail(self, owner: str, thread_id: str) -> SessionDetailResponse:
        """返回标题与最近历史；不存在的会话抛 SessionNotFound。"""
        meta = await authorize_session(self.sessions, self.checkpointer, owner, thread_id)
        history = await session_history(self.checkpointer, thread_id)
        if meta is None and not history:
            raise SessionNotFound
        question = str(history[-1].get("question") or "") if history else ""
        title = meta.title if meta else title_from_question(question)
        return {"thread_id": thread_id, "title": title, "history": history}

    async def rename(self, owner: str, thread_id: str, title: str) -> SessionMeta:
        """重命名；老 checkpoint 会话顺带补建 store 元数据。"""
        meta = await authorize_session(self.sessions, self.checkpointer, owner, thread_id)
        if meta is None and not await thread_exists(self.checkpointer, thread_id):
            raise SessionNotFound
        try:
            if meta is None:
                meta = self.sessions.create(owner, title, thread_id)
            else:
                meta = self.sessions.rename(owner, thread_id, title)
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        if meta is None:
            raise SessionNotFound
        return meta

    async def delete(self, owner: str, thread_id: str) -> None:
        """先占用会话再裁决归属，删除 checkpoint 与元数据，全程防止聊天穿插。"""
        if not try_claim(thread_id):
            raise SessionBusy("会话正在回答，请等这轮结束再删")
        try:
            meta = await authorize_session(self.sessions, self.checkpointer, owner, thread_id)
            if meta is None and not await thread_exists(self.checkpointer, thread_id):
                raise SessionNotFound
            await _delete_thread_state(self.checkpointer, thread_id)
            self.sessions.delete(owner, thread_id)
        finally:
            release(thread_id)
