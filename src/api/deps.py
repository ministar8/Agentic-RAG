"""路由依赖：调用方归属、UUID 校验、请求体校验与响应前会话占用。

所有依赖均在响应头发出前执行，使参数非法、越权与会话忙可直接返回 400/404/409。
`claimed_session` 按“先占位再授权”执行，避免授权通过后在占用前被并发删除。
"""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Header, Request

from src.api.contracts import MessageCreate
from src.services.access import DEFAULT_OWNER, release, try_claim
from src.services.chat import validate_model_choice
from src.services.errors import BadRequest, SessionBusy

MAX_QUESTION = 2000
_MAX_OWNER = 64
# 长度上限只写一次：正则从常量拼出来，避免「文案说 64、正则只放 32」这类漂移
_OWNER_PATTERN = re.compile(rf"[A-Za-z0-9._:@+-]{{1,{_MAX_OWNER}}}")


def owner_of(x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None) -> str:
    """解析调用方归属：缺省回退 `DEFAULT_OWNER`，传入时按白名单正则校验。"""
    raw = (x_user_id or "").strip()
    if not raw:
        return DEFAULT_OWNER
    if not _OWNER_PATTERN.fullmatch(raw):
        raise BadRequest(f"X-User-Id 不合法（1–{_MAX_OWNER} 位字母、数字或 . _ : @ + -）")
    return raw


def checked_uuid(value: str, field: str = "session_id") -> str:
    """UUID 格式校验；不合法直接 400，不让它变成一个永远读不到的会话。

    路径参数与请求体里的 `session_id` 共用这一处：两种来源的错必须给出同样的 400，
    否则「前端本地先开聊」那条路会漏掉格式检查。
    """
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as e:
        raise BadRequest(f"{field} 必须是 UUID") from e


def _validate_message(body: MessageCreate, request: Request) -> None:
    """校验消息长度、`user_message_id` 格式与模型可用性（空问题交由编排层返回 `empty_query`）。"""
    if len(body.question) > MAX_QUESTION:
        raise BadRequest(f"question 超长（上限 {MAX_QUESTION} 字符）")
    if body.user_message_id is not None:
        body.user_message_id = checked_uuid(body.user_message_id, "user_message_id")
    validate_model_choice(request.app.state.model_factory, body.channel_id, body.model)


def checked_message(body: MessageCreate, request: Request) -> MessageCreate:
    """把请求体校验做成依赖：依赖在响应构建前跑完，所以 400 还能正常返回。

    模型选择的合法性与「提前构造一次客户端」都在 `services.chat.validate_model_choice`
    里：渠道名或模型名错在这里就 400，而不是等已经发出 200 与 SSE 头之后才在流里报错。
    """
    _validate_message(body, request)
    return body


async def claimed_session(
    session_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> AsyncIterator[str]:
    """响应前完成 UUID 校验、抢占会话与归属授权，流结束后在 `finally` 统一释放占用。"""
    sid = checked_uuid(session_id)
    if not try_claim(sid):
        raise SessionBusy("会话正在回答，请等这轮结束再发")
    try:
        await request.app.state.session_service.authorize(owner, sid)
    except BaseException:
        # 授权失败就没有响应体要发了，这里必须立刻还回去，不能等 yield 之后的清理
        release(sid)
        raise
    try:
        yield sid
    finally:
        release(sid)
