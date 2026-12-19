"""路由依赖：调用方归属、UUID 校验、请求体校验与响应前会话占用。

所有依赖均在响应头发出前执行，使参数非法、越权与会话忙可直接返回 400/404/409。
`claimed_session` 按“先占位再授权”执行，避免授权通过后在占用前被并发删除。
"""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, cast

from fastapi import Depends, Header, Request

from src.api.contracts import MessageCreate
from src.services.access import DEFAULT_OWNER, release, try_claim
from src.services.auth import AuthService
from src.services.chat import ChatService, validate_model_choice
from src.services.errors import (
    BadRequest,
    Forbidden,
    KnowledgeBackendError,
    SessionBusy,
    Unauthorized,
)
from src.services.knowledge import KnowledgeService
from src.services.sessions import SessionService

MAX_QUESTION = 2000
_MAX_OWNER = 64
# 长度上限只写一次：正则从常量拼出来，避免「文案说 64、正则只放 32」这类漂移
_OWNER_PATTERN = re.compile(rf"[A-Za-z0-9._:@+-]{{1,{_MAX_OWNER}}}")


def extract_bearer_token(authorization: str | None) -> str | None:
    """从 `Authorization: Bearer <token>` 请求头提取令牌；头存在但格式错误时抛 `Unauthorized`。"""
    if authorization is None:
        return None
    raw = authorization.strip()
    if not raw:
        raise Unauthorized("认证头格式错误")
    scheme, _, token = raw.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise Unauthorized("仅支持 Bearer 认证头")
    return token


def owner_of(
    request: Request,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> str:
    """解析调用方归属：鉴权启用时强制校验 Bearer JWT，关闭时兼容 `X-User-Id` 调试模式。"""
    auth_enabled = bool(getattr(request.app.state, "auth_enabled", True))
    auth_service: AuthService | None = getattr(request.app.state, "auth_service", None)
    token = extract_bearer_token(authorization)
    if auth_enabled:
        if not token:
            raise Unauthorized("请先登录")
        if auth_service is None:
            raise Unauthorized("认证服务未初始化")
        return auth_service.verify_access_token(token)
    if token is not None and auth_service is not None:
        return auth_service.verify_access_token(token)
    raw = (x_user_id or "").strip()
    if not raw:
        return DEFAULT_OWNER
    if not _OWNER_PATTERN.fullmatch(raw):
        raise BadRequest(f"X-User-Id 不合法（1–{_MAX_OWNER} 位字母、数字或 . _ : @ + -）")
    return raw


def require_admin(
    request: Request,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> str:
    """管理员权限守卫：鉴权启用时强制要求 `role == "admin"`，否则抛出 403 `Forbidden`。

    本地免登录调试模式（`auth_enabled=False`）下放行并返回调用方标识，
    但若显式携带了 Bearer JWT 则依然校验其管理员角色。
    """
    auth_enabled = bool(getattr(request.app.state, "auth_enabled", True))
    auth_service: AuthService | None = getattr(request.app.state, "auth_service", None)
    token = extract_bearer_token(authorization)
    if auth_enabled:
        if not token:
            raise Unauthorized("请先登录")
        if auth_service is None:
            raise Unauthorized("认证服务未初始化")
        user_id, role = auth_service.verify_access_claims(token)
        if role != "admin":
            raise Forbidden("仅管理员可执行此操作")
        return user_id
    if token is not None and auth_service is not None:
        user_id, role = auth_service.verify_access_claims(token)
        if role != "admin":
            raise Forbidden("仅管理员可执行此操作")
        return user_id
    return owner_of(request, authorization=None, x_user_id=x_user_id)


def get_auth_service(request: Request) -> AuthService:
    """从应用状态提取 `AuthService`（可通过 `dependency_overrides` 在测试中替换）。"""
    svc: AuthService | None = getattr(request.app.state, "auth_service", None)
    if svc is None:
        raise Unauthorized("认证服务未初始化")
    return svc


def get_chat_service(request: Request) -> ChatService:
    """从应用状态提取 `ChatService`（可通过 `dependency_overrides` 在测试中替换）。"""
    return cast(ChatService, request.app.state.chat_service)


def get_session_service(request: Request) -> SessionService:
    """从应用状态提取 `SessionService`（可通过 `dependency_overrides` 在测试中替换）。"""
    return cast(SessionService, request.app.state.session_service)


def get_knowledge_service(request: Request) -> KnowledgeService:
    """从应用状态提取 `KnowledgeService`，未初始化时返回 503 领域异常。"""
    svc: KnowledgeService | None = getattr(request.app.state, "knowledge_service", None)
    if svc is None:
        raise KnowledgeBackendError("知识库管理服务未初始化")
    return svc


def checked_uuid(value: str, field: str = "session_id") -> str:
    """UUID 格式校验；不合法直接 400，不让它变成一个永远读不到的会话。

    路径参数与请求体里的 `session_id` 共用这一处：两种来源的错必须给出同样的 400，
    否则「前端本地先开聊」那条路会漏掉格式检查。
    """
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as e:
        raise BadRequest(f"{field} 必须是 UUID") from e


def _validate_message(body: MessageCreate, request: Request) -> MessageCreate:
    """校验消息长度、`user_message_id` 格式与模型可用性（无副作用，返回归一化副本）。"""
    if len(body.question) > MAX_QUESTION:
        raise BadRequest(f"question 超长（上限 {MAX_QUESTION} 字符）")
    normalized = body
    if body.user_message_id is not None:
        normalized_uid = checked_uuid(body.user_message_id, "user_message_id")
        if normalized_uid != body.user_message_id:
            normalized = body.model_copy(update={"user_message_id": normalized_uid})
    validate_model_choice(request.app.state.model_factory, body.channel_id, body.model)
    return normalized


def checked_message(body: MessageCreate, request: Request) -> MessageCreate:
    """把请求体校验做成依赖：依赖在响应构建前跑完，所以 400 还能正常返回。

    模型选择的合法性与「提前构造一次客户端」都在 `services.chat.validate_model_choice`
    里：渠道名或模型名错在这里就 400，而不是等已经发出 200 与 SSE 头之后才在流里报错。
    """
    return _validate_message(body, request)


async def claimed_session(
    session_id: str,
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
) -> AsyncIterator[str]:
    """响应前完成 UUID 校验、抢占会话与归属授权，流结束后在 `finally` 统一释放占用。"""
    sid = checked_uuid(session_id)
    if not try_claim(sid):
        raise SessionBusy("会话正在回答，请等这轮结束再发")
    try:
        await session_service.authorize(owner, sid)
    except BaseException:
        # 授权失败就没有响应体要发了，这里必须立刻还回去，不能等 yield 之后的清理
        release(sid)
        raise
    try:
        yield sid
    finally:
        release(sid)
