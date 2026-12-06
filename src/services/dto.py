"""用例层数据契约：由服务层构造、`src.api.contracts` 原样转出并序列化。"""

from __future__ import annotations

from typing import Literal, TypedDict

from src.agents.contracts import HistoryTurnItem
from src.stores.sessions import SessionMetaResponse
from src.stores.users import UserPublicResponse

__all__ = [
    "AuthTokenResponse",
    "ModelChannelRow",
    "ModelsCatalog",
    "SessionDetailResponse",
    "SessionMessagesResponse",
    "SessionMetaResponse",
    "SessionRow",
    "UserPublicResponse",
]


class AuthTokenResponse(TypedDict):
    """登录、注册或刷新成功后的访问令牌载荷（Refresh Token 通过 HttpOnly Cookie 下发）。"""

    access_token: str
    token_type: Literal["Bearer"]
    expires_in: int
    user: UserPublicResponse


class SessionRow(TypedDict):
    """会话列表条目：元数据与最近问题摘要；缺失时间统一为 `None`（不返回空串）。"""

    session_id: str
    title: str
    last_question: str
    created_at: str | None
    updated_at: str | None


class SessionDetailResponse(TypedDict):
    """单会话元信息（不含消息正文，消息走分页接口）；时间口径与 `SessionRow` 一致。"""

    session_id: str
    title: str
    turn_count: int
    created_at: str | None
    updated_at: str | None


class SessionMessagesResponse(TypedDict):
    """会话历史分页响应；页内按 `turn` 升序排列。

    `before` / `next_cursor` 均为 1 起始轮次游标（严格取 `turn < before`），
    `has_more=False` 时 `next_cursor` 为 `None`；`turn_count` 为会话总轮数。
    `messages` 中 `evidence` 由读路径按需从 checkpoint `rag_search` artifact 投影。
    """

    messages: list[HistoryTurnItem]
    has_more: bool
    next_cursor: int | None
    turn_count: int


class ModelChannelRow(TypedDict):
    """一个可选的模型渠道：只有对外安全的字段，不含 base_url 与密钥。"""

    channel_id: str
    label: str
    models: list[str]


class ModelsCatalog(TypedDict):
    """可选模型目录 + 当前默认值。

    `is_stub` 单列而不是让前端去猜 `model is None`：stub 是「没接真模型」的显式状态，
    前端要据此提示「当前是演示模型」，这两种情况不该混成一个空值。
    """

    channels: list[ModelChannelRow]
    is_stub: bool
    default_model: str | None
