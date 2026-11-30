"""统一异常层：业务异常 + 全局 handler + 固定错误信封。

**为什么要自己一层异常**：`HTTPException` 把「业务语义」和「传输协议」写在同一处，
路由里就会出现 `raise HTTPException(404, "会话不存在")` 这种把中文塞进 `detail` 的写法，
前端拿到的还是 FastAPI 默认的 `{"detail": ...}`；端点各写各的，错误契约迟早分裂。

这里把三件事分开：

1. 业务异常（`AppError` 子类）只声明 `status_code` / `code` / `default_message`，不碰响应对象。
2. 全局 handler 把它们翻成固定信封 `{"code", "message", "request_id"}`；pydantic 的
   `RequestValidationError` 也归一成同一份（多一个 `errors` 明细），前端不必同时处理两种形状。
3. 兜底 handler：未预期异常一律 500 + `INTERNAL_ERROR`，只回通用文案，细节连同同一个
   `request_id` 进日志。把堆栈或 SQL 文案回给客户端是信息泄漏。

**5xx 一律不回业务文案**：`AppError` 基类的 `status_code` 就是 500，如果 handler 原样返回
`exc.message`，任何 `raise AppError(str(e))` 都会把内部细节泄给客户端。所以 status >= 500
时响应固定成通用文案，真实文案只进日志。4xx 才回业务文案——那些是「用户能改对」的提示。

`request_id` 由中间件在入口生成（客户端带了合法的 `X-Request-ID` 就沿用，否则按白名单
校验失败就重生成），既进错误信封、也回写响应头——用户报「出错了」时能直接对到日志行。
**500 是一个例外路径**：它由最外层的 `ServerErrorMiddleware` 生成响应，绕过了本中间件的
send 包装，所以兜底 handler 必须自己把响应头带上。
"""

from __future__ import annotations

import logging
import re
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# 客户端可自带的 request_id 只允许这几类字符：它会被回写进响应头、也会进日志，
# 空白/引号/控制字符一律不认（不靠传输层帮忙清洗）。
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,64}")
_HEADER_BYTES = REQUEST_ID_HEADER.lower().encode("ascii")
GENERIC_500_MESSAGE = "服务器内部错误"

# HTTP 状态码 → 错误码。业务异常自带 code，这里只服务框架抛出的 HTTPException。
_STATUS_CODES = {
    400: "INVALID_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    422: "INVALID_ARGUMENT",
    429: "TOO_MANY_REQUESTS",
}


class AppError(Exception):
    """业务异常基类：子类只改三个类属性，不用构造响应。"""

    status_code: int = 500
    code: str = "INTERNAL_ERROR"
    default_message: str = "服务器内部错误"

    def __init__(self, message: str | None = None) -> None:
        """`message` 覆盖默认文案；传 None 用子类的 `default_message`。"""
        self.message = message or self.default_message
        super().__init__(self.message)


class BadRequest(AppError):
    """请求参数不合法（校验、模型选择、UUID 格式等）。"""

    status_code = 400
    code = "INVALID_REQUEST"
    default_message = "请求参数不合法"


class SessionNotFound(AppError):
    """会话不存在，或不属于当前调用方。"""

    status_code = 404
    code = "SESSION_NOT_FOUND"
    default_message = "会话不存在或不属于当前用户"


class SessionBusy(AppError):
    """同一会话已有请求在处理中（不排队，直接拒绝）。"""

    status_code = 409
    code = "SESSION_BUSY"
    default_message = "该会话有请求正在处理中，请稍后重试"


class Conflict(AppError):
    """资源冲突（如 UUID 已被占用）；文案保持中性，不回「属于谁」。"""

    status_code = 409
    code = "CONFLICT"
    default_message = "资源已存在"


def request_id_of(request: Request) -> str:
    """取本次请求的 request_id；中间件没装时退化成短横线，不影响响应。"""
    return str(getattr(request.state, "request_id", "") or "-")


def _rid_headers(request: Request) -> dict[str, str]:
    """自行生成响应时补上 request_id 头（如 500 不走中间件的那条路径）。"""
    rid = request_id_of(request)
    return {} if rid == "-" else {REQUEST_ID_HEADER: rid}


def _body(code: str, message: str, request: Request, **extra: object) -> dict[str, object]:
    """固定错误信封：`code` / `message` / `request_id`，可选附加明细。"""
    return {"code": code, "message": message, "request_id": request_id_of(request), **extra}


class RequestIdMiddleware:
    """纯 ASGI 中间件：分配 request_id，写进 `request.state` 与响应头。

    写成 ASGI 中间件而不是 `BaseHTTPMiddleware`，是因为后者会再包一层
    任务组与流式响应，SSE 的断连语义（取消向下传播）要额外确认一遍才敢用。

    两处细节：客户端传来的 id 要过白名单（不合法就重生成）；写响应头时先摘掉同名头
    再追加，否则 handler 自己带了一个时（500 路径）会出现两个 `X-Request-ID`。
    """

    def __init__(self, app: ASGIApp) -> None:
        """包一层 ASGI 应用。"""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """生成/沿用 request_id，并在响应头回写。"""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = ""
        for name, value in scope.get("headers") or []:
            if name.lower() == _HEADER_BYTES:
                rid = value.decode("latin-1").strip()
                break
        if not _REQUEST_ID_PATTERN.fullmatch(rid):
            rid = uuid.uuid4().hex[:12]
        scope["state"] = {**(scope.get("state") or {}), "request_id": rid}

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                kept = [
                    (k, v) for k, v in (message.get("headers") or []) if k.lower() != _HEADER_BYTES
                ]
                kept.append((_HEADER_BYTES, rid.encode("latin-1")))
                message["headers"] = kept
            await send(message)

        await self.app(scope, receive, send_with_id)


async def _handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    """业务异常 → 契约信封；4xx 回业务文案，5xx 只回通用文案（细节进日志）。"""
    assert isinstance(exc, AppError)  # noqa: S101 - handler 只会收到该类型

    rid = request_id_of(request)
    if exc.status_code >= 500:
        logger.error(
            "业务异常 %s %s（request_id=%s）→ %s",
            request.url.path,
            exc.code,
            rid,
            exc.message,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_body(exc.code, GENERIC_500_MESSAGE, request),
            headers=_rid_headers(request),
        )
    logger.warning(
        "业务异常 %s %s（request_id=%s）→ %s", request.url.path, exc.code, rid, exc.message
    )
    return JSONResponse(status_code=exc.status_code, content=_body(exc.code, exc.message, request))


async def _handle_validation(request: Request, exc: Exception) -> JSONResponse:
    """Pydantic 校验失败 → 400，附字段级明细（前端能定位到哪个字段）。"""
    assert isinstance(exc, RequestValidationError)  # noqa: S101
    errors = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ())]
        # field 保留完整位置（body.title），source 单独给一段，前端想回填表单时不必再切字符串
        errors.append(
            {
                "source": loc[0] if loc else "",
                "field": ".".join(loc),
                "message": err.get("msg", ""),
            }
        )
    logger.info(
        "校验失败 %s（request_id=%s）%s",
        request.url.path,
        request_id_of(request),
        [item["field"] for item in errors],
    )
    return JSONResponse(
        status_code=400,
        content=_body("INVALID_ARGUMENT", "请求参数校验失败", request, errors=errors),
    )


async def _handle_http(request: Request, exc: Exception) -> JSONResponse:
    """框架层 HTTPException（路由不存在、方法不允许等）也走同一信封。

    `exc.headers` 必须透传：401 的 `WWW-Authenticate`、405 的 `Allow`、429 的
    `Retry-After` 都在里面，丢了客户端就不知道该怎么重试。
    """
    assert isinstance(exc, StarletteHTTPException)  # noqa: S101
    code = _STATUS_CODES.get(exc.status_code, "HTTP_ERROR")
    if exc.status_code >= 500:
        logger.error(
            "框架 HTTP 异常 %s %s（request_id=%s）→ %s",
            request.url.path,
            code,
            request_id_of(request),
            exc.detail,
            exc_info=exc,
        )
        message = GENERIC_500_MESSAGE
    else:
        message = str(exc.detail) if exc.detail else code
    return JSONResponse(
        status_code=exc.status_code,
        content=_body(code, message, request),
        headers=exc.headers,
    )


async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """兜底：细节只进日志，响应只给通用文案 + request_id。

    这里的响应由最外层 `ServerErrorMiddleware` 直接送出，绕过了中间件的 send 包装，
    所以 `X-Request-ID` 要自己带——否则 500 恰好是唯一没有排障 id 的响应。
    """
    logger.exception(
        "未处理异常 %s %s（request_id=%s）",
        request.method,
        request.url.path,
        request_id_of(request),
    )
    return JSONResponse(
        status_code=500,
        content=_body("INTERNAL_ERROR", GENERIC_500_MESSAGE, request),
        headers=_rid_headers(request),
    )


def install(app: FastAPI) -> None:
    """装上中间件与四类 handler（业务 / 校验 / 框架 HTTP / 兜底）。"""
    app.add_middleware(RequestIdMiddleware)
    app.add_exception_handler(AppError, _handle_app_error)
    app.add_exception_handler(RequestValidationError, _handle_validation)
    app.add_exception_handler(StarletteHTTPException, _handle_http)
    app.add_exception_handler(Exception, _handle_unexpected)
