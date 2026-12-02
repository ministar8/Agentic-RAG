"""路由依赖：调用方归属、会话 id 校验、请求体校验、会话占用。

依赖在**响应对象创建之前**执行，所以这里的异常还能变成真 HTTP 状态码（400/404/409）；
一旦进了流式生成器，同样的异常就只能写成 `error` 帧了。这是本模块存在的全部理由。

顺序纪律：`claimed_session` 先占位再授权。反过来会在「授权通过」与「占用」之间留下
一个删会话能插进来的窗口，导致这一轮往已删除的会话里写 checkpoint。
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
    """边界校验：超长 → 400；模型选择能否构造由 `services.chat` 判定。

    **空问题不在这里拦**：`agents.run.astream` 首行 `strip()` 后短路成
    `status="empty_query"` 的固定话术（见 `agents/response.empty_response`），
    边界上加「不能为空」等于把产品行为改成 400。

    `user_message_id` 带了就必须是 UUID（它要认领前端气泡）；这里顺手规范化后原样回显。
    """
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
    """路径上的会话：UUID → 占用 → 归属，三步都在响应构建**之前**跑完。

    这是本模块唯一能把「会话忙」变成 409 的位置：路由是异步生成器，FastAPI 先发 200
    与 `text/event-stream` 头再迭代，同样的异常放进生成器就只能写成 error 帧。

    清理也收敛在这里（`yield` 之后执行）；服务层收到 `claim=False` 就不再自己释放，
    「谁占用谁释放」只有一条路径。
    """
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
