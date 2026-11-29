"""HTTP 路由：对话（SSE）+ 会话增删改查 + 元信息。

服务层只做 HTTP 映射：聊天业务由 `ChatService` 执行，路由把 token/done/error
映射为 SSE 帧；边界校验做成依赖、在响应开始之前完成——SSE 端点一变
成生成器就开流，流开始之后的异常只能写成帧，写不出 4xx。

**错误契约统一**：非流式端点一律抛 `src.service.errors` 里的 `AppError` 子类，
由全局 handler 翻成 `{"code","message","request_id"}`；流内错误只能是帧，
所以帧里带同一份 `type`/`message`（`type` 用错误码，不是异常类名——类名会随重构改名）。

**会话两层真源**：消息/证据/trace 在 checkpoint（唯一真源）；标题与归属在
`sessions` 表（`store.py`）。列表 = 两者合并：checkpoint 负责「有哪些 thread、
最后问了什么、什么时候」，store 负责「叫什么、归谁」。只存在于 checkpoint 的
历史会话（本功能之前建的）用首问兜底当标题，不丢。

**对话即登记**：`/api/chat` 进来先 `authorize_session()` 判归属，再 `touch()`。前端是
「先发消息、后建会话」，没有这一步侧栏永远空着；已有会话则只刷新活跃时间，
标题不会被覆盖。**先裁决再登记**：反过来的话，任何用户拿一个「只有 checkpoint、
没有 store 行」的 thread 发消息，`touch` 都会替他建行，直接改写归属并读到别人的历史。

**归属裁决只有一个入口**（`authorize_session`）：store 有我的行 → 放行；行属于别人 → 404；
没有行但 checkpoint 存在（升级前的老 thread，没有归属信息）→ 只允许默认用户
`local` 认领，其他 owner 一律 404。checkpoint 里没有 owner 字段，所以「别人删了
store 行」与「老会话」在数据上不可区分，只能按这条规则收敛。
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, cast

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

from src.agents.contracts import ChatModelFactory
from src.infra import settings as C
from src.infra.llm import LLMError
from src.memory.sessions import DEFAULT_SESSION_LIMIT
from src.service.chat import ChatCommand, ChatService
from src.service.contracts import (
    HealthCheckResponse,
    HealthResponse,
    ModelChannel,
    ModelDefaults,
    ModelsResponse,
    SessionDetailResponse,
    SessionListResponse,
    SessionResponse,
)
from src.service.errors import AppError, BadRequest, request_id_of
from src.service.health import preflight
from src.service.store import DEFAULT_OWNER

logger = logging.getLogger(__name__)

router = APIRouter()
_MAX_QUESTION = 2000
_MAX_OWNER = 64
_OWNER_PATTERN = re.compile(r"[A-Za-z0-9._:@+-]{1,64}")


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


def _validate_chat(req: ChatRequest, model_factory: ChatModelFactory) -> None:
    """边界校验：超长 / 非 UUID / 非法模型选择 → 400，不开流。

    校验顺手把 `thread_id` 归一化写回：否则大写 UUID 会以原样进 store 与 checkpoint，
    小写 URL 就读不到；`_busy_threads` 也会因为大小写不同给出两把锁。
    """
    if len(req.question) > _MAX_QUESTION:
        raise BadRequest(f"question 超长（上限 {_MAX_QUESTION} 字符）")
    req.thread_id = _check_uuid(req.thread_id)
    try:
        model_factory(req.channel_id, req.model)
    except LLMError as e:
        raise BadRequest(str(e)) from e


def _checked(req: ChatRequest, request: Request) -> ChatRequest:
    """把校验做成依赖：依赖在响应构建前跑完，所以 400 还能正常返回。"""
    _validate_chat(req, request.app.state.model_factory)
    return req


async def stream_frames(
    req: ChatRequest,
    chat_service: ChatService,
    owner: str = DEFAULT_OWNER,
    request_id: str = "-",
) -> AsyncIterator[ServerSentEvent]:
    """把聊天应用事件映射为 SSE 帧。"""
    command = ChatCommand(
        question=req.question,
        thread_id=req.thread_id,
        channel_id=req.channel_id,
        model=req.model,
    )
    async for kind, payload in chat_service.stream(command, owner=owner):
        if kind == "token":
            yield ServerSentEvent(event="delta", data={"text": payload})
        elif kind == "done":
            yield ServerSentEvent(event="done", data=payload)
        else:
            yield _error_frame(cast("Exception", payload), request_id)


@router.post("/api/chat", response_class=EventSourceResponse)
async def chat(
    request: Request,
    req: Annotated[ChatRequest, Depends(_checked)],
    owner: Annotated[str, Depends(owner_of)],
) -> AsyncIterator[ServerSentEvent]:
    """问答主入口：校验后流式跑图，SSE 输出 delta / done / error。"""
    async for frame in stream_frames(
        req,
        request.app.state.chat_service,
        owner,
        request_id_of(request),
    ):
        yield frame


@router.get("/api/models")
def models() -> ModelsResponse:
    """渠道 + 模型白名单（不含 base_url / 密钥），附默认配置标记。"""
    channels: list[ModelChannel] = [
        {"channel_id": cid, "label": cfg["label"], "models": list(cfg["models"])}
        for cid, cfg in C.CHANNEL_CONFIGS.items()
    ]
    provider = (C.LLM_PROVIDER or "stub").strip().lower()
    is_stub = provider == "stub"
    default: ModelDefaults = {"is_stub": is_stub, "model": None if is_stub else C.LLM_MODEL}
    return {"channels": channels, "default": default}


@router.get("/api/health")
async def health(request: Request) -> HealthResponse:
    """按需自检：非阻断、不预热、不发付费请求。"""
    checks = await preflight(
        strict=False,
        warmup=False,
        probe_llm=False,
        retrieval_context=request.app.state.retrieval_context,
        model_factory=request.app.state.model_factory,
    )
    rows: list[HealthCheckResponse] = [
        {
            "name": c.name,
            "ok": c.ok,
            "detail": c.detail,
            "elapsed_ms": c.elapsed_ms,
            "blocking": c.blocking,
        }
        for c in checks
    ]
    return {"ok": all(c.ok or not c.blocking for c in checks), "checks": rows}


@router.post("/api/sessions", status_code=201)
def create_session(
    body: SessionCreate,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionResponse:
    """新建会话：返回 thread_id 与标题，前端拿它开聊。"""
    tid = _check_uuid(body.thread_id) if body.thread_id else None
    meta = request.app.state.session_service.create(owner, body.title, tid)
    return {"session": meta.as_dict()}


@router.get("/api/sessions")
async def sessions(
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
    limit: int = Query(DEFAULT_SESSION_LIMIT, ge=1, le=200),
) -> SessionListResponse:
    """会话列表：标题 + 最后问题 + 活跃时间，最近活跃在前。"""
    out = await request.app.state.session_service.list(owner, limit)
    return {"sessions": out}


@router.get("/api/sessions/{thread_id}")
async def session(
    thread_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionDetailResponse:
    """单会话详情：标题 + 历史（3 轮滑窗快照）；不存在返回 404。"""
    tid = _check_uuid(thread_id)
    return cast("SessionDetailResponse", await request.app.state.session_service.detail(owner, tid))


@router.patch("/api/sessions/{thread_id}")
async def rename_session(
    thread_id: str,
    body: SessionRename,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionResponse:
    """重命名会话（只改标题，不动消息）。

    老会话（只有 checkpoint、没有 store 行）也允许改名：先裁决，通过后补建一行元数据，
    标题直接用这次请求的值。否则它在列表里可见、能点开、能继续问，唯独改不了名。
    """
    tid = _check_uuid(thread_id)
    meta = await request.app.state.session_service.rename(owner, tid, body.title)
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
    await request.app.state.session_service.delete(owner, tid)
    return Response(status_code=204)


def register(app: FastAPI) -> None:
    """把路由挂到 app。"""
    app.include_router(router)
