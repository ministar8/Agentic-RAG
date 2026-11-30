"""HTTP 路由：SSE 聊天、会话 CRUD、模型与健康检查；业务逻辑由 service 层负责。"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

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
from src.service.errors import GENERIC_500_MESSAGE, AppError, BadRequest, request_id_of
from src.service.health import preflight
from src.service.session_service import SessionService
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
    """流内错误帧：4xx 透传业务文案，5xx 与未知异常脱敏，细节仅进日志。"""
    if isinstance(exc, AppError):
        code = exc.code
        if exc.status_code >= 500:
            logger.error("流内业务异常 %s（request_id=%s）", code, request_id, exc_info=exc)
            message = GENERIC_500_MESSAGE
        else:
            message = exc.message[:300]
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
    async for event in chat_service.stream(command, owner=owner):
        if event[0] == "token":
            yield ServerSentEvent(event="delta", data={"text": event[1]})
        elif event[0] == "done":
            yield ServerSentEvent(event="done", data=event[1])
        else:
            yield _error_frame(event[1], request_id)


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
    service: SessionService = request.app.state.session_service
    return await service.detail(owner, tid)


@router.patch("/api/sessions/{thread_id}")
async def rename_session(
    thread_id: str,
    body: SessionRename,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionResponse:
    """重命名会话；老 checkpoint 会话由 SessionService 补建元数据。"""
    tid = _check_uuid(thread_id)
    meta = await request.app.state.session_service.rename(owner, tid, body.title)
    return {"session": meta.as_dict()}


@router.delete("/api/sessions/{thread_id}", status_code=204)
async def delete_session(
    thread_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> Response:
    """删除会话；占用、归属与 checkpoint/元数据删除顺序由 SessionService 负责。"""
    tid = _check_uuid(thread_id)
    await request.app.state.session_service.delete(owner, tid)
    return Response(status_code=204)


def register(app: FastAPI) -> None:
    """把路由挂到 app。"""
    app.include_router(router)
