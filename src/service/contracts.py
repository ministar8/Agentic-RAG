"""服务 API 的稳定响应契约；运行时仍是普通字典。"""

from typing import TypedDict

from src.agents.contracts import HistoryItem


class SessionMetaResponse(TypedDict):
    """会话元数据响应。"""

    thread_id: str
    title: str
    created_at: str
    updated_at: str


class SessionRow(SessionMetaResponse):
    """会话列表中的一行。"""

    last_question: str


class SessionResponse(TypedDict):
    """创建或重命名会话的响应。"""

    session: SessionMetaResponse


class SessionListResponse(TypedDict):
    """会话列表响应。"""

    sessions: list[SessionRow]


class SessionDetailResponse(TypedDict):
    """单会话详情响应。"""

    thread_id: str
    title: str
    history: list[HistoryItem]


class ModelChannel(TypedDict):
    """一个可选模型渠道。"""

    channel_id: str
    label: str
    models: list[str]


class ModelDefaults(TypedDict):
    """默认模型配置标记。"""

    is_stub: bool
    model: str | None


class ModelsResponse(TypedDict):
    """模型选择接口响应。"""

    channels: list[ModelChannel]
    default: ModelDefaults


class HealthCheckResponse(TypedDict):
    """单项健康检查结果。"""

    name: str
    ok: bool
    detail: str
    elapsed_ms: float
    blocking: bool


class HealthResponse(TypedDict):
    """健康检查接口响应。"""

    ok: bool
    checks: list[HealthCheckResponse]
