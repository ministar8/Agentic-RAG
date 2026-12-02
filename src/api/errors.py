"""HTTP 异常层：领域异常 → 状态码 + 固定错误信封 + 全局 handler。

**分层**：领域异常（`src.services.errors.ServiceError`）只说「发生了什么」，不说「回哪个码」；
本文件是唯一的翻译处——用 `_STATUS_BY_ERROR` 把异常类型映成 HTTP 状态，再把两者编成信封。
换传输协议（CLI、队列消费者）时，服务层一行都不用改。

**为什么要自己一层异常**：`HTTPException` 把「业务语义」和「传输协议」写在同一处，
路由里就会出现 `raise HTTPException(404, "会话不存在")` 这种把中文塞进 `detail` 的写法，
前端拿到的还是 FastAPI 默认的 `{"detail": ...}`；端点各写各的，错误契约迟早分裂。

本文件做三件事：

1. 状态码映射：`status_for(exc)`，未登记的类型按 500 处理（新增领域异常必须来登记）。
2. 全局 handler 把它们翻成固定信封 `{"code", "message", "data", "request_id"}`；`data` 是
   唯一的结构化载荷槽（默认 `null`，校验失败放 `{"errors": [...]}`），不再往顶层加自定义键。
   pydantic 的 `RequestValidationError` 也归一成同一份，前端只处理一种形状。
3. 兜底 handler：未预期异常一律 500 + `INTERNAL_ERROR`，只回通用文案，细节连同同一个
   `request_id` 进日志。把堆栈或 SQL 文案回给客户端是信息泄漏。

**5xx 一律不回业务文案**：handler 若原样返回 `exc.message`，任何 `raise ServiceError(str(e))`
都会把内部细节泄给客户端——≥500 固定回通用文案，真实文案只进日志；4xx 才是「用户能改对」的提示。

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

from src.services.errors import (
    BadRequest,
    Conflict,
    RunCancelled,
    ServiceError,
    SessionBusy,
    SessionNotFound,
)

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# 客户端可自带的 request_id 只允许这几类字符：它会被回写进响应头、也会进日志，
# 空白/引号/控制字符一律不认（不靠传输层帮忙清洗）。
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,64}")
_HEADER_BYTES = REQUEST_ID_HEADER.lower().encode("ascii")
GENERIC_500_MESSAGE = "服务器内部错误"

# 领域异常 → HTTP 状态码。**新增 ServiceError 子类必须在这里登记**，否则按 500 处理。
# 499 是「客户端关闭请求」的惯例值，只参与 retryable 推导（要 <500 才不会被当成 5xx）；
# `_handle_service_error` 发响应前会把它归一到 500，HTTP 通道不会真的出现 499。
_STATUS_BY_ERROR: dict[type[ServiceError], int] = {
    BadRequest: 400,
    SessionNotFound: 404,
    SessionBusy: 409,
    Conflict: 409,
    RunCancelled: 499,
}

# HTTP 状态码 → 错误码。业务异常自带 code，这里只服务框架抛出的 HTTPException。
# 注意方向与 `_STATUS_BY_ERROR` 相反：那张表是「异常类型 → 码」，这张是「码 → 错误码」。
_CODE_BY_STATUS = {
    400: "INVALID_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    422: "INVALID_ARGUMENT",
    429: "TOO_MANY_REQUESTS",
    # 框架自己抛的 500 与兜底 handler 必须同一个 code：否则前端按 code 分支时，
    # 「同样的服务器内部错误」会分叉成 HTTP_ERROR / INTERNAL_ERROR 两条。
    500: "INTERNAL_ERROR",
}


def status_for(exc: ServiceError) -> int:
    """领域异常 → HTTP 状态码；沿 MRO 找最近的已登记类型，找不到按 500。

    按 MRO 而不是精确类型，是为了让「SessionNotFound 的子类」这类细分异常不必重复登记。
    """
    for cls in type(exc).__mro__:
        status = _STATUS_BY_ERROR.get(cls)
        if status is not None:
            return status
    return 500


def request_id_of(request: Request) -> str:
    """取本次请求的 request_id；中间件没装时退化成短横线，不影响响应。"""
    return str(getattr(request.state, "request_id", "") or "-")


def _rid_headers(request: Request) -> dict[str, str]:
    """自行生成响应时补上 request_id 头（如 500 不走中间件的那条路径）。"""
    rid = request_id_of(request)
    return {} if rid == "-" else {REQUEST_ID_HEADER: rid}


def _body(code: str, message: str, request: Request, data: object = None) -> dict[str, object]:
    """固定错误信封：`code` / `message` / `data` / `request_id`。

    字段集合恒定，`data` 无内容时也序列化成 `null`——客户端可以无条件读
    `body.data`，不用 hasOwnProperty 判断；要加明细就整体塞进 `data`，
    不要新开顶层键，否则信封会随 handler 增殖。
    """
    return {
        "code": code,
        "message": message,
        "data": data,
        "request_id": request_id_of(request),
    }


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


async def _handle_service_error(request: Request, exc: Exception) -> JSONResponse:
    """领域异常 → 契约信封；4xx 回业务文案，5xx 只回通用文案（细节进日志）。"""
    assert isinstance(exc, ServiceError)  # noqa: S101 - handler 只会收到该类型
    status = status_for(exc)
    if status == 499:
        # 499 只为了「取消算 4xx、retryable=False」而存在，HTTP 通道不发这个码：
        # 它是 nginx 的「客户端关闭请求」，由代理生成；应用自己发出去客户端无从判断。
        # 真走到这里说明取消被抛到了 SSE 生成器之外，属于调用方写错，按 500 处理，
        # code 仍保留 CANCELLED，日志里能看出真实原因。
        status = 500
    rid = request_id_of(request)
    if status >= 500:
        logger.error(
            "业务异常 %s %s（request_id=%s）→ %s",
            request.url.path,
            exc.code,
            rid,
            exc.message,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status,
            content=_body(exc.code, GENERIC_500_MESSAGE, request),
            headers=_rid_headers(request),
        )
    logger.warning(
        "业务异常 %s %s（request_id=%s）→ %s", request.url.path, exc.code, rid, exc.message
    )
    return JSONResponse(status_code=status, content=_body(exc.code, exc.message, request))


async def _handle_validation(request: Request, exc: Exception) -> JSONResponse:
    """Pydantic 校验失败 → 422，附字段级明细（前端能定位到哪个字段）。

    400 与 422 的分界是「错在语义还是错在形状」：`BadRequest`（UUID 格式、超长、模型
    不存在）说明形状没错、值不能用，回 400 `INVALID_REQUEST`；请求体/查询参数连类型、
    必填项都不符合 schema 时回 422 `INVALID_ARGUMENT`。两者信封相同，只有状态码与 code
    不同——前端按 `response.ok` 分流，不需要分别处理。
    """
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
        status_code=422,
        content=_body("INVALID_ARGUMENT", "请求参数校验失败", request, {"errors": errors}),
    )


async def _handle_http(request: Request, exc: Exception) -> JSONResponse:
    """框架层 HTTPException（路由不存在、方法不允许等）也走同一信封。

    `exc.headers` 必须透传：401 的 `WWW-Authenticate`、405 的 `Allow`、429 的
    `Retry-After` 都在里面，丢了客户端就不知道该怎么重试。
    """
    assert isinstance(exc, StarletteHTTPException)  # noqa: S101
    code = _CODE_BY_STATUS.get(exc.status_code, "HTTP_ERROR")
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
    """装上中间件与四类 handler（领域异常 / 校验 / 框架 HTTP / 兜底）。"""
    app.add_middleware(RequestIdMiddleware)
    app.add_exception_handler(ServiceError, _handle_service_error)
    app.add_exception_handler(RequestValidationError, _handle_validation)
    app.add_exception_handler(StarletteHTTPException, _handle_http)
    app.add_exception_handler(Exception, _handle_unexpected)
