"""领域异常：只声明「发生了什么」，不声明「该回哪个状态码」。

**为什么要和 HTTP 分开**：业务规则（会话不属于你、这一轮已结束）稳定，传输协议会变——
同一套用例既可能挂在 HTTP 后面，也可能被 CLI、定时任务或另一个服务直接调用。异常里写死
`status_code` 等于把 HTTP 语义焊进用例层：换个入口就得伪造响应对象，或者把状态码翻译回语义。

所以这里只留三样东西：`code`（稳定字符串，前端与日志都认它）、`default_message`（给用户看的
默认文案）、`message`（调用点覆盖的文案）。**HTTP 状态码由 `src.api.errors.status_for()` 映射**，
新增一种领域异常要同时去那张表登记，否则默认按 500 处理。

`code` 仍然是契约的一部分：SSE 的 error 帧、HTTP 错误信封、前端分支判断都用它，
改值等于改接口，需要同步文档与前端。
"""

from __future__ import annotations


class ServiceError(Exception):
    """领域异常基类：子类只改 `code` / `default_message`，不碰响应。"""

    code: str = "INTERNAL_ERROR"
    default_message: str = "服务器内部错误"

    def __init__(self, message: str | None = None) -> None:
        """`message` 覆盖默认文案；传 None 用子类的 `default_message`。"""
        self.message = message or self.default_message
        super().__init__(self.message)


class BadRequest(ServiceError):
    """请求参数不合法（校验、模型选择、UUID 格式等）。"""

    code = "INVALID_REQUEST"
    default_message = "请求参数不合法"


class SessionNotFound(ServiceError):
    """会话不存在，或不属于当前调用方。"""

    code = "SESSION_NOT_FOUND"
    default_message = "会话不存在或不属于当前用户"


class SessionBusy(ServiceError):
    """同一会话已有请求在处理中（不排队，直接拒绝）。"""

    code = "SESSION_BUSY"
    default_message = "该会话有请求正在处理中，请稍后重试"


class Conflict(ServiceError):
    """资源冲突（如 UUID 已被占用）；文案保持中性，不回「属于谁」。"""

    code = "CONFLICT"
    default_message = "资源已存在"


class RunCancelled(ServiceError):
    """用户主动取消了本轮回答；只在流内以 error 帧出现。

    它的 HTTP 语义是 499（客户端关闭请求，只在 `status_for` 里作为惯例值出现，不会真的发出）；
    关键是它必须映射到 <500，取消是用户的决定，`retryable` 自动推导为 False。
    """

    code = "CANCELLED"
    default_message = "已取消本轮回答"
