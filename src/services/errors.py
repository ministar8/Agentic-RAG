"""领域异常：声明业务失败原因与稳定错误码，不绑定 HTTP 状态码。

HTTP 状态码映射统一由 `src.api.errors.status_for()` 维护；新增子类时需同步登记，
否则默认按 500 处理。`code` 字段为前后端与日志共同消费的稳定契约。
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


class Unauthorized(ServiceError):
    """未提供认证凭证、凭证无效或已过期。"""

    code = "UNAUTHORIZED"
    default_message = "请先登录"


class Forbidden(ServiceError):
    """已认证但缺少目标操作所需权限（如非管理员操作知识库写入接口）。"""

    code = "FORBIDDEN"
    default_message = "需要管理员权限"


class SessionNotFound(ServiceError):
    """会话不存在，或不属于当前调用方。"""

    code = "SESSION_NOT_FOUND"
    default_message = "会话不存在或不属于当前用户"


class NotFound(ServiceError):
    """目标业务资源不存在（如知识库制度文档）。"""

    code = "NOT_FOUND"
    default_message = "请求的资源不存在"


class KnowledgeBackendError(ServiceError):
    """知识库向量化或向量库写入失败。"""

    code = "KNOWLEDGE_BACKEND_ERROR"
    default_message = "知识库底层服务暂不可用，请稍后重试"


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
