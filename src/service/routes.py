"""HTTP 路由：对话（SSE）+ 会话增删改查 + 元信息。

服务层只做 HTTP 映射：`done` 帧直接用 `to_response()` 投影，不新建第二份；
节点异常转 `error` 帧。边界校验做成依赖、在响应开始之前完成——SSE 端点一变
成生成器就开流，流开始之后的异常只能写成帧，写不出 4xx。

**错误契约统一**：非流式端点一律抛 `src.service.errors` 里的 `AppError` 子类，
由全局 handler 翻成 `{"code","message","request_id"}`；流内错误只能是帧，
所以帧里带同一份 `type`/`message`（`type` 用错误码，不是异常类名——类名会随重构改名）。

**会话两层真源**：消息/证据/trace 在 checkpoint（唯一真源）；标题与归属在
`sessions` 表（`store.py`）。列表 = 两者合并：checkpoint 负责「有哪些 thread、
最后问了什么、什么时候」，store 负责「叫什么、归谁」。只存在于 checkpoint 的
历史会话（本功能之前建的）用首问兜底当标题，不丢。

**对话即登记**：`/api/chat` 进来先 `_authorize()` 判归属，再 `touch()`。前端是
「先发消息、后建会话」，没有这一步侧栏永远空着；已有会话则只刷新活跃时间，
标题不会被覆盖。**先裁决再登记**：反过来的话，任何用户拿一个「只有 checkpoint、
没有 store 行」的 thread 发消息，`touch` 都会替他建行，直接改写归属并读到别人的历史。

**归属裁决只有一个入口**（`_authorize`）：store 有我的行 → 放行；行属于别人 → 404；
没有行但 checkpoint 存在（升级前的老 thread，没有归属信息）→ 只允许默认用户
`local` 认领，其他 owner 一律 404。checkpoint 里没有 owner 字段，所以「别人删了
store 行」与「老会话」在数据上不可区分，只能按这条规则收敛。
"""

from __future__ import annotations

import logging
import re
import threading
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel

from src.agents.response import to_response
from src.agents.run import astream
from src.infra import settings as C
from src.infra.llm import LLMError, build_chat_model
from src.memory.sessions import DEFAULT_SESSION_LIMIT, list_sessions, session_history
from src.service.errors import (
    AppError,
    BadRequest,
    Conflict,
    SessionBusy,
    SessionNotFound,
    request_id_of,
)
from src.service.health import preflight
from src.service.store import (
    DEFAULT_OWNER,
    SessionMeta,
    SessionStore,
    title_from_question,
)

logger = logging.getLogger(__name__)

router = APIRouter()
_MAX_QUESTION = 2000
_MAX_OWNER = 64
_OWNER_PATTERN = re.compile(r"[A-Za-z0-9._:@+-]{1,64}")

# 同一 thread_id 的占用标记。共享 checkpointer 下并发跑同一 thread 会互相覆盖
# state（实测 8 并发只剩 1 轮、且全部返回成功），所以按会话串行化。
#
# 用「集合 + 短锁」而不是 `asyncio.Lock`：这里从不需要排队（忙就回一帧错误），
# 只需要一次原子的「查 + 占」。`asyncio.Lock` 会在首次 await 时绑定事件循环，
# 跨 loop 复用直接 RuntimeError——测试里每个 TestClient 一个 loop，正好踩这个坑。
# 短锁只护住字典操作、不跨越任何 await，所以不会阻塞事件循环。
_busy_threads: set[str] = set()
_busy_guard = threading.Lock()


class ChatRequest(BaseModel):
    """POST /api/chat 请求体。"""

    question: str
    thread_id: str
    channel_id: str | None = None
    model: str | None = None


class SessionCreate(BaseModel):
    """POST /api/sessions 请求体。

    两个字段都可省：`title` 省了就是「新会话」；`thread_id` 省了服务端生成，
    前端已经有 UUID（本地先开聊的场景）就带上来，避免出现两个 ID。
    """

    title: str | None = None
    thread_id: str | None = None


class SessionRename(BaseModel):
    """PATCH /api/sessions/{thread_id} 请求体。"""

    title: str


def _try_claim(thread_id: str) -> bool:
    """抢占会话；已在处理中则返回 False（不排队，直接回错误帧）。"""
    with _busy_guard:
        if thread_id in _busy_threads:
            return False
        _busy_threads.add(thread_id)
        return True


def _release(thread_id: str) -> None:
    """释放会话占用。重复调用无副作用（discard 语义）。"""
    with _busy_guard:
        _busy_threads.discard(thread_id)


def owner_of(x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None) -> str:
    """调用方归属：带了 `X-User-Id` 就用它，否则落到单机演示的 `local`。

    本服务没有登录体系，头是**可选**的：不传就是本机唯一用户。加多用户时不改表结构，
    只改这里（以及一个真正校验身份的依赖）。头里的值会写进 `sessions.owner` 并参与
    列表筛选，所以限长度与字符集——不让任意长串进库。
    """
    raw = (x_user_id or "").strip()
    if not raw:
        return DEFAULT_OWNER
    if not _OWNER_PATTERN.fullmatch(raw):
        raise BadRequest(f"X-User-Id 不合法（1–{_MAX_OWNER} 位字母、数字或 . _ : @ + -）")
    return raw


def _check_uuid(value: str, field: str = "thread_id") -> str:
    """UUID 格式校验；不合法直接 400，不让它变成一个永远读不到的会话。"""
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as e:
        raise BadRequest(f"{field} 必须是 UUID") from e


async def _authorize(
    store: SessionStore,
    checkpointer: BaseCheckpointSaver[str] | None,
    owner: str,
    thread_id: str,
) -> SessionMeta | None:
    """归属裁决：放行返回元数据（老 thread 返回 None），否则一律 `SessionNotFound`。

    三条顺序不能换：
    1. store 里有我的行 → 放行（这是唯一带归属信息的真源）。
    2. 行存在但属于别人 → 404，**不看 checkpoint**。否则猜中 UUID 就能读/删别人的历史。
    3. 没有行但 checkpoint 存在 → 升级前的老 thread，没有归属信息，只允许默认用户
       认领；其他 owner 一律 404，避免「拿别人的 UUID 发一条消息就把会话抢过来」。
    都没有 → 真·新会话，任何 owner 都可以建。
    """
    meta = store.get(owner, thread_id)
    if meta is not None:
        return meta
    if store.owner_of(thread_id) is not None:
        raise SessionNotFound
    if owner != DEFAULT_OWNER and await _thread_exists(checkpointer, thread_id):
        raise SessionNotFound
    return None


async def _thread_exists(checkpointer: BaseCheckpointSaver[str] | None, thread_id: str) -> bool:
    """Checkpoint 里有没有这个 thread（老会话的唯一证据）。"""
    if checkpointer is None:
        return False
    return await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}}) is not None


def _error_frame(exc: Exception, request_id: str) -> ServerSentEvent:
    """流内错误帧：业务异常透传文案，其余只给通用文案（细节进日志）。

    已开流之后写不出 4xx，帧就是唯一出口；但帧同样不该回 SQL/路径原文——
    HTTP 侧那条「5xx 不回细节」的规矩在这里也要成立，否则换个出口就漏。
    """
    if isinstance(exc, AppError):
        code, message = exc.code, exc.message[:300]
    else:
        logger.error("流内未处理异常（request_id=%s）", request_id, exc_info=exc)
        code, message = "INTERNAL_ERROR", "服务器内部错误"
    return ServerSentEvent(
        event="error",
        data={"type": code, "message": message, "request_id": request_id},
    )


def _validate_chat(req: ChatRequest) -> None:
    """边界校验：超长 / 非 UUID / 非法模型选择 → 400，不开流。

    校验顺手把 `thread_id` 归一化写回：否则大写 UUID 会以原样进 store 与 checkpoint，
    小写 URL 就读不到；`_busy_threads` 也会因为大小写不同给出两把锁。
    """
    if len(req.question) > _MAX_QUESTION:
        raise BadRequest(f"question 超长（上限 {_MAX_QUESTION} 字符）")
    req.thread_id = _check_uuid(req.thread_id)
    try:
        build_chat_model(req.channel_id, req.model)
    except LLMError as e:
        raise BadRequest(str(e)) from e


def _checked(req: ChatRequest) -> ChatRequest:
    """把校验做成依赖：依赖在响应构建前跑完，所以 400 还能正常返回。"""
    _validate_chat(req)
    return req


async def stream_frames(
    req: ChatRequest,
    checkpointer: BaseCheckpointSaver[str] | None,
    store: SessionStore | None = None,
    owner: str = DEFAULT_OWNER,
    request_id: str = "-",
) -> AsyncIterator[ServerSentEvent]:
    """把 agent 事件流转成 SSE 帧：`delta` / `done` / `error`。

    单独抽成函数而不是写成端点内联，是为了让退化路径（占不到会话、图抛异常）
    也能被直接断言——内联在端点里就只能走 HTTP，测一次要起整个 ASGI 栈。

    **顺序**：先裁决归属、再抢占用、最后 `touch`。裁决必须在 `touch` 之前——否则
    `touch` 会替一个「无 store 行」的 thread 建行，归属当场改判，等于把别人的会话抢过来。
    """
    if store is not None:
        try:
            await _authorize(store, checkpointer, owner, req.thread_id)
        except Exception as e:  # noqa: BLE001 - 帧是流内唯一出口
            yield _error_frame(e, request_id)
            return

    if not _try_claim(req.thread_id):
        yield _error_frame(SessionBusy(), request_id)
        return

    # try 从 claim 之后开始：占用已拿到，任何退出路径都必须释放。
    # claim 失败的那条路径在上面就 return 了，不能落到这里——否则会误放别人的锁。
    try:
        if store is not None:
            meta = store.touch(owner, req.thread_id, req.question)
            if meta.owner != owner:
                # 理论上 `_authorize` 已经拦掉；留这一层是因为 touch 与 authorize 之间
                # 仍有并发窗口（别人刚建了行），不能靠「先判后写」就当它不会变。
                raise SessionNotFound
        async for kind, payload in astream(
            req.question,
            checkpointer=checkpointer,
            thread_id=req.thread_id,
            channel_id=req.channel_id,
            model=req.model,
        ):
            if kind == "token":
                yield ServerSentEvent(event="delta", data={"text": payload})
                continue
            resp = to_response(cast("dict[str, Any]", payload))
            resp["thread_id"] = req.thread_id
            yield ServerSentEvent(event="done", data=resp)
    except Exception as e:  # noqa: BLE001 - 节点异常统一转 error 帧
        yield _error_frame(e, request_id)
    finally:
        _release(req.thread_id)


def _session_row(
    thread_id: str,
    meta: SessionMeta | None,
    projection: dict[str, str] | None,
) -> dict[str, str]:
    """合并两条真源成一行：store 管标题/时间，checkpoint 管最后问题。"""
    proj = projection or {}
    row: dict[str, str] = {
        "thread_id": thread_id,
        "title": meta.title if meta else "",
        "last_question": proj.get("last_question", ""),
        "created_at": meta.created_at if meta else "",
        "updated_at": max(proj.get("updated_at", ""), meta.updated_at if meta else ""),
    }
    # 只存在于 checkpoint 的历史会话（本功能之前建的）用首问兜底当标题
    if not row["title"]:
        row["title"] = title_from_question(row["last_question"])
    return row


async def session_list(
    cp: BaseCheckpointSaver[str],
    store: SessionStore,
    owner: str,
    limit: int = DEFAULT_SESSION_LIMIT,
) -> list[dict[str, str]]:
    """会话列表：store 的元数据 ∪ checkpoint 投影，按最近活跃倒序。

    **为什么用并集而不只读 store**：升级前已经存在的会话只有 checkpoint，没有
    store 行；只读 store 会让老会话凭空消失。反过来只读 checkpoint 又没有标题。
    """
    projections = {p["thread_id"]: p for p in await list_sessions(cp, limit=None)}
    owners = store.owners()
    rows = {
        meta.thread_id: _session_row(meta.thread_id, meta, projections.get(meta.thread_id))
        for meta in store.list(owner)
    }
    if owner == DEFAULT_OWNER:
        # 只有「无主的老 thread（checkpoint 存在但没有 store 行）」才对默认用户可见；
        # 有主的一律不能混进来，否则别人的标题和最后问题会出现在我的列表里（点开还 404）
        for tid, proj in projections.items():
            if owners.get(tid) not in (None, owner):
                continue
            rows.setdefault(tid, _session_row(tid, None, proj))
    ordered = sorted(rows.values(), key=lambda r: r["updated_at"], reverse=True)
    return ordered[:limit]


async def _delete_thread_state(cp: BaseCheckpointSaver[str], thread_id: str) -> bool:
    """删掉该 thread 的全部 checkpoint；返回是否确实存在过。

    调用发生在删元数据**之前**：这里抛异常就整体 500，store 行还在，用户重试即可；
    反过来先删元数据，失败后会话会以「首问兜底标题」复活，比报错更难解释。

    删除能力按 saver 探测：`AsyncSqliteSaver` 只有 `adelete_thread`，`InMemorySaver`
    只有 `delete_thread`。探测不到就记一条 warning——不能让「删了会话但正文还在」
    悄悄发生。
    """
    existed = await cp.aget_tuple({"configurable": {"thread_id": thread_id}}) is not None
    async_deleter = getattr(cp, "adelete_thread", None)
    if async_deleter is not None:
        await async_deleter(thread_id)
        return existed
    sync_deleter = getattr(cp, "delete_thread", None)
    if sync_deleter is None:
        logger.warning(
            "checkpointer 不支持 delete_thread，thread=%s 的 checkpoint 未清理", thread_id
        )
        return existed
    sync_deleter(thread_id)
    return existed


@router.post("/api/chat", response_class=EventSourceResponse)
async def chat(
    request: Request,
    req: Annotated[ChatRequest, Depends(_checked)],
    owner: Annotated[str, Depends(owner_of)],
) -> AsyncIterator[ServerSentEvent]:
    """问答主入口：校验后流式跑图，SSE 输出 delta / done / error。"""
    async for frame in stream_frames(
        req,
        request.app.state.checkpointer,
        request.app.state.sessions,
        owner,
        request_id_of(request),
    ):
        yield frame


@router.get("/api/models")
def models() -> dict[str, Any]:
    """渠道 + 模型白名单（不含 base_url / 密钥），附默认配置标记。"""
    channels = [
        {"channel_id": cid, "label": cfg["label"], "models": list(cfg["models"])}
        for cid, cfg in C.CHANNEL_CONFIGS.items()
    ]
    provider = (C.LLM_PROVIDER or "stub").strip().lower()
    is_stub = provider == "stub"
    return {
        "channels": channels,
        "default": {"is_stub": is_stub, "model": None if is_stub else C.LLM_MODEL},
    }


@router.get("/api/health")
async def health() -> dict[str, Any]:
    """按需自检：非阻断、不预热、不发付费请求。"""
    checks = await preflight(strict=False, warmup=False, probe_llm=False)
    return {
        "ok": all(c.ok or not c.blocking for c in checks),
        "checks": [
            {
                "name": c.name,
                "ok": c.ok,
                "detail": c.detail,
                "elapsed_ms": c.elapsed_ms,
                "blocking": c.blocking,
            }
            for c in checks
        ],
    }


@router.post("/api/sessions", status_code=201)
def create_session(
    body: SessionCreate,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> dict[str, Any]:
    """新建会话：返回 thread_id 与标题，前端拿它开聊。"""
    tid = _check_uuid(body.thread_id) if body.thread_id else None
    try:
        meta = request.app.state.sessions.create(owner, body.title, tid)
    except ValueError as e:
        # 撞到别人的 thread_id：回 409 + 中性文案，别用 400 的「已被其他用户占用」
        # 去确认「这个 UUID 存在且属于别人」。
        if tid and request.app.state.sessions.owner_of(tid) not in (None, owner):
            raise Conflict("会话已存在") from e
        raise BadRequest(str(e)) from e
    return {"session": meta.as_dict()}


@router.get("/api/sessions")
async def sessions(
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
    limit: int = Query(DEFAULT_SESSION_LIMIT, ge=1, le=200),
) -> dict[str, Any]:
    """会话列表：标题 + 最后问题 + 活跃时间，最近活跃在前。"""
    cp = request.app.state.checkpointer
    out = await session_list(cp, request.app.state.sessions, owner, limit)
    return {"sessions": out}


@router.get("/api/sessions/{thread_id}")
async def session(
    thread_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> dict[str, Any]:
    """单会话详情：标题 + 历史（3 轮滑窗快照）；不存在返回 404。"""
    tid = _check_uuid(thread_id)
    cp = request.app.state.checkpointer
    store: SessionStore = request.app.state.sessions
    meta = await _authorize(store, cp, owner, tid)
    history = await session_history(cp, tid)
    if meta is None and not history:
        raise SessionNotFound
    # 标题与列表走同一套兜底：老会话用首问，而不是固定显示「新会话」
    question = ""
    if history:
        question = str(history[-1].get("question") or "")
    title = meta.title if meta else title_from_question(question)
    return {"thread_id": tid, "title": title, "history": history}


@router.patch("/api/sessions/{thread_id}")
async def rename_session(
    thread_id: str,
    body: SessionRename,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> dict[str, Any]:
    """重命名会话（只改标题，不动消息）。

    老会话（只有 checkpoint、没有 store 行）也允许改名：先裁决，通过后补建一行元数据，
    标题直接用这次请求的值。否则它在列表里可见、能点开、能继续问，唯独改不了名。
    """
    tid = _check_uuid(thread_id)
    store: SessionStore = request.app.state.sessions
    cp = request.app.state.checkpointer
    meta = await _authorize(store, cp, owner, tid)
    if meta is None and not await _thread_exists(cp, tid):
        raise SessionNotFound  # 拿一个 UUID 改名不能凭空建出会话
    try:
        if meta is None:
            meta = store.create(owner, body.title, tid)  # 顺手把老会话登记进 store
        else:
            meta = store.rename(owner, tid, body.title)
    except ValueError as e:
        raise BadRequest(str(e)) from e
    if meta is None:
        raise SessionNotFound
    return {"session": meta.as_dict()}


@router.delete("/api/sessions/{thread_id}", status_code=204)
async def delete_session(
    thread_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> Response:
    """删除会话：元数据 + 该 thread 的全部 checkpoint 一起删。

    顺序是**先 checkpoint 再元数据**：反过来的话，checkpoint 删除失败会留下一个
    已经被摘掉标题、但正文还在的会话（列表里以「首问兜底」复活），比 500 更糟。
    先删 checkpoint，失败就整体 500，store 行还在——用户重试即可。

    回答中的会话拒绝删除：此刻流还在跑，删完流一落盘就把会话写回来了。
    """
    tid = _check_uuid(thread_id)
    cp = request.app.state.checkpointer
    store: SessionStore = request.app.state.sessions
    meta = await _authorize(store, cp, owner, tid)
    if meta is None and not await _thread_exists(cp, tid):
        raise SessionNotFound  # 真·不存在（新建会话还没聊过也有 meta，走不到这里）
    # 用抢占而不是「判一下 busy」：判完到真删之间有窗口，别人刚好抢到会话，
    # 删完流一落盘就把会话写回来了。抢不到直接 409，抢到就一直占着删完再放。
    if not _try_claim(tid):
        raise SessionBusy("会话正在回答，请等这轮结束再删")
    try:
        await _delete_thread_state(cp, tid)
        store.delete(owner, tid)
    finally:
        _release(tid)
    return Response(status_code=204)


def register(app: FastAPI) -> None:
    """把路由挂到 app。"""
    app.include_router(router)
