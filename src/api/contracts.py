"""HTTP 契约：错误信封、SSE 帧与请求体模型；运行时仍是普通字典。

**这里只放传输形状**：错误信封 `{"code","message","data","request_id"}`、SSE 帧、请求体模型。
成功响应是类型化载荷（`{"session": …}` / `{"sessions": […]}` / `{"run_id","cancelled"}` /
`{"messages","has_more","next_cursor","turn_count"}`），不套信封——前端拿 `response.ok` 分流。
业务 DTO（`SessionDetailResponse` 等）由服务层构造、定义在 `services/dto.py`，本模块只
re-export——让 services 为了一个 TypedDict 反过来 import api，分层就反了。

帧载荷也在这里声明，让路由、前端与测试引用同一份键集：
    start → SseStart   delta → SseDelta   done → ChatResponse   error → SseError
帧序：`start` 恰好 1 帧（归属与占用通过后）→ `delta` 0～N 帧 → `done` 或 `error` 恰好 1 帧。
保活是 FastAPI 在流空闲 15 秒后插入的注释行 `: ping`（`fastapi/sse.py:_PING_INTERVAL`）；
客户端按「整行以 `:` 开头」忽略，不要用子串匹配（`event: ping` 也含 `: ping`）。

**错误通道分界**：依赖层（`deps.checked_message` / `claimed_session`：长度、模型、UUID、
归属、占用）在响应构建前跑完 → 真 4xx（含 409）；生成器内部（图执行、模型调用）在 200
与响应头发出之后才跑 → 只能发 `error` 帧。想让某类失败变成状态码，只能挪进依赖层。
"""

from typing import TypedDict

from pydantic import BaseModel

from src.services.dto import (
    SessionDetailResponse,
    SessionMessagesResponse,
    SessionMetaResponse,
    SessionRow,
)

__all__ = [
    "CancelRunResponse",
    "HealthCheckResponse",
    "HealthResponse",
    "MessageCreate",
    "ModelChannel",
    "ModelDefaults",
    "ModelsResponse",
    "SessionCreate",
    "SessionDetailResponse",
    "SessionListResponse",
    "SessionMessagesResponse",
    "SessionMetaResponse",
    "SessionRename",
    "SessionResponse",
    "SessionRow",
    "SseDelta",
    "SseError",
    "SseStart",
]


class MessageCreate(BaseModel):
    """POST /api/sessions/{session_id}/messages 请求体。

    会话 id 在路径里，不在这里：归属校验、并发占用、取消与追踪都以路径上的会话为准，
    请求体只描述「发什么」。

    `user_message_id` 是**客户端生成的 UUID**（可选）：前端做乐观更新时先建一棵临时气泡，
    把这个 id 带上；服务端原样回显在 `start` 帧里，前端据此把临时气泡认领成正式消息，
    不必再渲染一次。不传则服务端代为生成。客户端重复提交同一个 id 时，靠它做去重。
    """

    question: str
    user_message_id: str | None = None
    channel_id: str | None = None
    model: str | None = None


class SessionCreate(BaseModel):
    """POST /api/sessions 请求体。

    两个字段都可省：`title` 省了就是「新会话」；`session_id` 省了服务端生成，
    前端已经有 UUID（本地先开聊的场景）就带上来，避免出现两个 ID。
    """

    title: str | None = None
    session_id: str | None = None


class SessionRename(BaseModel):
    """PATCH /api/sessions/{session_id} 请求体。"""

    title: str


class SseStart(TypedDict):
    """流开始：会话、运行与两条消息的身份信息。

    三个 id 各有落点，不能互相替代：

    - `run_id`：唯一可反查的 id。runs 表主键，贯穿 `start` → `done`/`error`，也是
      `POST /api/runs/{run_id}/cancel` 的入参。查库、对日志都用它。
    - `user_message_id`：提问那条消息的 id。客户端带了就原样回显，没带则服务端生成；
      前端用它认领乐观气泡，重复提交同一个 id 时据此去重。
    - `assistant_message_id`：本轮回答的 id，服务端生成；前端用它绑定流式卡片、重连去重。
    - `session_id`：等于 checkpoint 的 `thread_id`。

    两条消息 id 是**传输层标识**：不写 checkpoint、不落 runs 表、`done` 不重复下发
    （不落库的理由见 `services.chat.ChatStart`）。定位「这是哪一轮」请用 `run_id`。

    其余：`model` 是本轮模型（stub 时为 `stub`）；`request_id` 与响应头同值；
    `protocol_version` 加字段不升版，改/删字段才升（v2：`message_id` 拆成上面两个）。
    """

    protocol_version: int
    request_id: str
    session_id: str
    run_id: str
    user_message_id: str
    assistant_message_id: str
    model: str


class SseDelta(TypedDict):
    """一段增量答案文本。"""

    text: str


class SseError(TypedDict):
    """流内失败；`run_id` 在 start 之前就失败时为空。"""

    code: str
    message: str
    request_id: str
    run_id: str | None
    retryable: bool


class CancelRunResponse(TypedDict):
    """取消结果，全幂等：`cancelled=True` 表示确实掐到了一个在跑的运行。

    `False` 是「没有可取消的任务」（已结束、从没开始、或不属于当前用户），仍返回 200——
    它不是错误，前端连点「停止」拿到的就是它。真正的停止确认仍以原流的 `error` 帧为准。
    """

    run_id: str
    cancelled: bool


class SessionResponse(TypedDict):
    """创建或重命名会话的响应。

    `session` 来自会话表本身（两列都是 NOT NULL），所以这里的时间**不会**是 `None`；
    列表与详情允许 `None`，因为那两个接口可能只有 checkpoint。差异是有意的，
    类型也如实标着（`SessionMetaResponse` 的 `str` vs `SessionRow` 的 `str | None`）。
    """

    session: SessionMetaResponse


class SessionListResponse(TypedDict):
    """会话列表响应。

    `sessions` 每项的时间可空：只有 checkpoint 的老会话没有 `created_at`。
    """

    sessions: list[SessionRow]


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
