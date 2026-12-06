"""会话应用服务：CRUD、checkpoint 投影与删除流程，不依赖 HTTP。"""

from __future__ import annotations

import logging

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.contracts import HistoryTurnItem
from src.memory.sessions import (
    DEFAULT_SESSION_LIMIT,
    SessionProjection,
    SessionSnapshot,
    list_sessions,
    session_snapshot,
    snapshot_from_tuple,
)
from src.services.access import (
    authorize_session,
    release,
    try_claim,
)
from src.services.dto import SessionDetailResponse, SessionMessagesResponse, SessionRow
from src.services.errors import BadRequest, Conflict, SessionBusy, SessionNotFound
from src.services.threads import run_db
from src.stores.runs import RunStore
from src.stores.sessions import (
    DEFAULT_OWNER,
    SessionMeta,
    SessionStore,
    clean_title,
    title_from_question,
)

logger = logging.getLogger(__name__)

# 列表接口的默认页大小：api 不该为了一个默认值直接 import memory 层，
# 由用例层转出——改默认值仍然只改这一处。
DEFAULT_LIST_LIMIT = DEFAULT_SESSION_LIMIT


def _merged_updated_at(projected_at: str, meta: SessionMeta | None) -> str | None:
    """列表与详情共用的时间口径：取 checkpoint 投影与元数据的较大者。

    老会话只有前者、新建会话两者都有；两者都为空才返回 `None`（不编空字符串，
    否则前端要同时处理 `""` 和 `null`）。
    """
    return max(projected_at, meta.updated_at if meta else "") or None


def _session_row(
    session_id: str,
    meta: SessionMeta | None,
    projection: SessionProjection | None,
) -> SessionRow:
    """合并 store 元数据与 checkpoint 投影。

    时间走 `_merged_updated_at`，与 `detail()` 同一套规则。
    """
    last_question = projection["last_question"] if projection is not None else ""
    projected_at = projection["updated_at"] if projection is not None else ""
    row: SessionRow = {
        "session_id": session_id,
        "title": meta.title if meta else "",
        "last_question": last_question,
        "created_at": meta.created_at if meta else None,
        "updated_at": _merged_updated_at(projected_at, meta),
    }
    if not row["title"]:
        row["title"] = title_from_question(row["last_question"])
    return row


async def _delete_session_state(cp: BaseCheckpointSaver[str], session_id: str) -> None:
    """删除 checkpoint；失败时保留 store 行，便于用户重试。"""
    async_deleter = getattr(cp, "adelete_thread", None)
    if async_deleter is not None:
        await async_deleter(session_id)
        return
    sync_deleter = getattr(cp, "delete_thread", None)
    if sync_deleter is None:
        raise RuntimeError(f"checkpointer 不支持 delete_thread，无法安全删除会话 {session_id}")
    sync_deleter(session_id)


class SessionService:
    """会话生命周期用例。"""

    def __init__(
        self,
        *,
        checkpointer: BaseCheckpointSaver[str],
        sessions: SessionStore,
        runs: RunStore | None = None,
    ) -> None:
        """接收 checkpoint、会话元数据存储与运行记录存储（后者可为 None）。"""
        self.checkpointer = checkpointer
        self.sessions = sessions
        self.runs = runs

    async def create(
        self, owner: str, title: str | None, session_id: str | None
    ) -> tuple[SessionMeta, bool]:
        """创建会话，返回 `(元数据, 本次是否新建)`，并把归属冲突映射为 Conflict。

        第二个值只服务 HTTP 语义：首次 201、幂等命中 200。放在服务层透传而不是让路由
        再查一次，是因为「查是否存在」与「插入」之间有窗口，只有插入那次能给出确定答案。

        异步 + `run_db`：本层所有同步 SQLite 调用都走线程池，不再依赖「路由恰好是 `def`
        所以跑在线程池里」这条隐含前提——那条前提一改（比如端点变 async），这里就会
        堵住整个事件循环。
        """
        if title is not None:
            try:
                title = clean_title(title)
            except ValueError as exc:
                raise BadRequest(str(exc)) from exc
        try:
            return await run_db(self.sessions.create_or_get, owner, title, session_id)
        except ValueError as exc:
            sid = session_id.strip() if session_id is not None else ""
            occupied = bool(sid) and await run_db(self.sessions.owner_of, sid) not in (
                None,
                owner,
            )
            if occupied:
                raise Conflict("会话已存在") from exc
            raise BadRequest(str(exc)) from exc

    async def list(self, owner: str, limit: int = DEFAULT_SESSION_LIMIT) -> list[SessionRow]:
        """合并元数据表与 checkpoint 投影，按最近活跃时间倒序返回。"""
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("limit 必须大于 0")
        metas = await run_db(self.sessions.list, owner)
        # 非默认用户不合并无元数据旧会话：无元数据时列表必空，跳过 checkpoint 扫描
        if not metas and owner != DEFAULT_OWNER:
            return []
        # 传 limit=None（仍受 scan_limit 封顶），避免多用户下其他用户的活跃会话挤掉当前用户投影
        projections = {
            p["session_id"]: p for p in await list_sessions(self.checkpointer, limit=None)
        }
        rows = {
            meta.session_id: _session_row(meta.session_id, meta, projections.get(meta.session_id))
            for meta in metas
        }
        if owner == DEFAULT_OWNER:
            # 归属映射只有合并老会话时才用得上：非 local 用户查它就是白扫一次全表
            owners = await run_db(self.sessions.owners)
            for tid, projection in projections.items():
                if owners.get(tid) not in (None, owner):
                    continue
                rows.setdefault(tid, _session_row(tid, None, projection))
        ordered = sorted(rows.values(), key=lambda row: row["updated_at"] or "", reverse=True)
        return ordered[:limit]

    async def authorize(self, owner: str, session_id: str) -> SessionMeta | None:
        """归属与存在性裁决：不存在或不属于当前用户时抛 `SessionNotFound`。

        命中元数据时直接返回供后续复用；仅存在 checkpoint 的旧会话返回 `None`。
        """
        meta, tup = await authorize_session(self.sessions, self.checkpointer, owner, session_id)
        if meta is None and tup is None:
            raise SessionNotFound
        return meta

    async def _authorize_with_snapshot(
        self, owner: str, session_id: str, *, include_evidence: bool = False
    ) -> tuple[SessionMeta | None, SessionSnapshot]:
        """先裁决再取快照；老会话复用授权时读到的 checkpoint，只读一次。

        顺序不能反过来：若先读快照再裁决，越权请求也会读一次对方的 checkpoint。
        元数据命中时授权没有读 checkpoint，这里读一次拿 turns/ts——那是业务本身需要的。
        """
        meta, tup = await authorize_session(self.sessions, self.checkpointer, owner, session_id)
        if meta is not None:
            return meta, await session_snapshot(
                self.checkpointer, session_id, include_evidence=include_evidence
            )
        if tup is None:
            raise SessionNotFound
        return None, snapshot_from_tuple(tup, include_evidence=include_evidence)

    async def detail(self, owner: str, session_id: str) -> SessionDetailResponse:
        """返回会话元数据与轮次数（不含消息）；不存在的会话抛 SessionNotFound。

        消息走 `messages()`，两个接口分开：打开会话只想知道标题和「有多少轮」，
        不需要顺带把正文搬一遍；历史分页也不该由详情接口决定窗口大小。
        """
        # 先裁决再取快照；老会话的 checkpoint 在裁决时已读过，这里复用，不再读第二次
        meta, snapshot = await self._authorize_with_snapshot(owner, session_id)
        turns = snapshot["turns"]
        if meta is None and not turns:
            # authorize 只保证「checkpoint 存在」；老 checkpoint 没有 `turns` 通道时
            # 同样视为没有可读历史——返回空详情会让前端以为会话被清空了。
            raise SessionNotFound
        question = str(turns[-1].get("question") or "") if turns else ""
        title = meta.title if meta else title_from_question(question)
        return {
            "session_id": session_id,
            "title": title,
            "turn_count": len(turns),
            "created_at": meta.created_at if meta else None,
            # 与列表同一套口径：老会话的更新时间来自 checkpoint，不是 null
            "updated_at": _merged_updated_at(snapshot["updated_at"], meta),
        }

    async def messages(
        self, owner: str, session_id: str, *, limit: int, before: int | None
    ) -> SessionMessagesResponse:
        """按轮分页返回消息，最新的在前（页内仍按 `turn` 升序）。

        `before` 是上一页最小 `turn`，即游标：只取比它更早的轮次。用 `turn` 而不是
        偏移量，因为 `turn` 由编排分配且单调——中间删过轮次也不会让翻页错位或重读。
        页内升序是为了让前端把整页 prepend 到列表头即可，不用自己反转。
        """
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("limit 必须大于 0")
        # 先裁决再取快照，旧会话复用裁决时读到的 checkpoint；历史分页按需投影证据
        _, snapshot = await self._authorize_with_snapshot(owner, session_id, include_evidence=True)
        turns = snapshot["turns"]
        # 缺整数 turn（含 bool 脏值）时按列表位置补序号，避免游标变成 None 或布尔值
        keyed: list[tuple[int, HistoryTurnItem]] = []
        for index, item in enumerate(turns):
            turn = item.get("turn")
            valid_turn = turn if isinstance(turn, int) and not isinstance(turn, bool) else index + 1
            keyed.append((valid_turn, item))
        older = keyed if before is None else [pair for pair in keyed if pair[0] < before]
        page = older[-limit:]
        has_more = len(older) > len(page)
        return {
            "messages": [item for _, item in page],
            "has_more": has_more,
            "next_cursor": page[0][0] if has_more and page else None,
            "turn_count": len(turns),
        }

    async def rename(self, owner: str, session_id: str, title: str) -> SessionMeta:
        """重命名；老 checkpoint 会话顺带补建 store 元数据。"""
        meta = await self.authorize(owner, session_id)
        try:
            if meta is None:
                meta = await run_db(self.sessions.create, owner, title, session_id)
            else:
                meta = await run_db(self.sessions.rename, owner, session_id, title)
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        if meta is None:
            raise SessionNotFound
        return meta

    async def delete(self, owner: str, session_id: str) -> None:
        """按“占用 → 裁决 → checkpoint → 运行记录 → 元数据”顺序删除会话。

        元数据最后删除，作为整套删除是否完成的判据；任一步失败重试均幂等。
        """
        if not try_claim(session_id):
            raise SessionBusy("会话正在回答，请等这轮结束再删")
        try:
            await self.authorize(owner, session_id)
            await _delete_session_state(self.checkpointer, session_id)
            removed_runs = (
                await run_db(self.runs.delete_session, session_id) if self.runs is not None else 0
            )
            await run_db(self.sessions.delete, owner, session_id)
            if removed_runs:
                logger.info("删除会话 %s 同时清掉 %d 条运行记录", session_id, removed_runs)
        finally:
            release(session_id)
