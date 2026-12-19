"""SSE 帧映射：把服务层的聊天事件翻成 `start → (status | delta)* → (done | error)`。

放独立文件而不是塞在路由里，是因为这层映射会被两处复用（HTTP 端点、测试的
帧级断言），而且它不该知道 `Request`、依赖或状态码——只吃 `ChatCommand` 与异常对象。

帧的内容契约在 `contracts.py`（`SseStart` / `SseStatus` / `SseDelta` / `SseError`）；本模块只负责
「哪类异常给哪个 code、文案要不要脱敏」这一层判断。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import cast

from fastapi.sse import ServerSentEvent

from src.api.contracts import SseDelta, SseError, SseStart, SseStatus
from src.api.errors import GENERIC_500_MESSAGE, status_for
from src.services.access import DEFAULT_OWNER
from src.services.chat import (
    ChatCommand,
    ChatResponse,
    ChatService,
    ChatStart,
    LLMError,
)
from src.services.errors import ServiceError, SessionBusy

logger = logging.getLogger(__name__)

# SSE 协议版本：加字段不升版，改语义或删字段才升；前端按它决定能否识别整个流。
# v2：`message_id` 拆成 `user_message_id` / `assistant_message_id`（删了旧字段，故升版）。
PROTOCOL_VERSION = 2


def _is_timeout(exc: BaseException) -> bool:
    """沿异常链检查超时类型，并在消息中不区分大小写匹配 `timeout` / `timed out`。"""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError) or "timeout" in type(current).__name__.lower():
            return True
        current = current.__cause__ or current.__context__
    text = str(exc).lower()
    return "timeout" in text or "timed out" in text


def _llm_frame(exc: LLMError, request_id: str, run_id: str | None) -> ServerSentEvent:
    """模型故障帧：区分「超时」与「其他失败」，沿用异常自带的 `retryable`。

    超时看异常链上的 `TimeoutError` 或消息里的 `Timeout`（`_aopen` 把连接失败包成
    `_Transient` 时只留了类型名）。判宽无害：两个码都可重试，漏判只影响文案。

    可重试时只回通用文案：上游报错可能带 base_url、trace id 甚至密钥片段，这些只进日志。
    """
    code = "MODEL_TIMEOUT" if _is_timeout(exc) else "MODEL_ERROR"
    if exc.retryable:
        message = (
            "模型服务响应超时，请稍后重试"
            if code == "MODEL_TIMEOUT"
            else "模型服务暂不可用，请稍后重试"
        )
    else:
        # 不可重试的多是配置问题（缺 key、模型名错），原文对排查有用
        message = str(exc)[:300]
    payload: SseError = {
        "code": code,
        "message": message,
        "request_id": request_id,
        "run_id": run_id,
        "retryable": exc.retryable,
    }
    return ServerSentEvent(event="error", data=payload)


def error_frame(exc: Exception, request_id: str, run_id: str | None = None) -> ServerSentEvent:
    """流内错误帧：4xx 透传业务文案，5xx 与未知异常脱敏，细节仅进日志。

    `retryable` 只表达「原样重试有没有意义」：并发占用、5xx 与未知异常算可重试；
    参数错、会话不存在这类重试也没用的算不可重试。前端据此决定是否给「重新发送」。

    走到这里说明响应头早已发出（200 + text/event-stream），状态码不再可用——
    想让某类失败变成 4xx，唯一办法是把它挪回 `deps.py` 的依赖里。
    """
    if isinstance(exc, LLMError):
        logger.error("流内模型异常 %s（request_id=%s）", exc, request_id, exc_info=exc)
        return _llm_frame(exc, request_id, run_id)
    if isinstance(exc, ServiceError):
        code = exc.code
        status = status_for(exc)
        # 占用的 409 是可重试的（等这轮跑完再发）；其他 4xx 重试也没用
        retryable = status >= 500 or isinstance(exc, SessionBusy)
        if status >= 500:
            logger.error("流内业务异常 %s（request_id=%s）", code, request_id, exc_info=exc)
            message = GENERIC_500_MESSAGE
        else:
            message = exc.message[:300]
    else:
        logger.error("流内未处理异常（request_id=%s）", request_id, exc_info=exc)
        code, message, retryable = "INTERNAL_ERROR", GENERIC_500_MESSAGE, True
    payload: SseError = {
        "code": code,
        "message": message,
        "request_id": request_id,
        "run_id": run_id,
        "retryable": retryable,
    }
    return ServerSentEvent(event="error", data=payload)


async def stream_frames(
    command: ChatCommand,
    chat_service: ChatService,
    owner: str = DEFAULT_OWNER,
    request_id: str = "-",
    *,
    claim: bool = True,
) -> AsyncIterator[ServerSentEvent]:
    """把聊天应用事件映射为 SSE 帧：start → (status | delta)* → (done | error)，共用一个 run_id。

    `claim` 透传给服务层：HTTP 端点填 False（占用已在依赖里完成）；测试直接调
    `ChatService.stream` 时保持默认，由服务层自己占用与释放。
    `run_id` 只在收到 `start` 之后才有值；此前就抛错的帧带 `run_id=None`。
    """
    run_id: str | None = None
    async for kind, value in chat_service.stream(command, owner=owner, claim=claim):
        if kind == "start":
            started = cast(ChatStart, value)
            run_id = started.run_id
            payload: SseStart = {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "session_id": started.session_id,
                "run_id": started.run_id,
                "user_message_id": started.user_message_id,
                "assistant_message_id": started.assistant_message_id,
                "model": started.model,
            }
            yield ServerSentEvent(event="start", data=payload)
        elif kind == "status":
            yield ServerSentEvent(event="status", data=cast(SseStatus, value))
        elif kind == "token":
            delta: SseDelta = {"text": cast(str, value)}
            yield ServerSentEvent(event="delta", data=delta)
        elif kind == "done":
            yield ServerSentEvent(event="done", data=cast(ChatResponse, value))
        else:
            yield error_frame(cast(Exception, value), request_id, run_id)
