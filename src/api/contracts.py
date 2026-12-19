"""HTTP 传输契约：请求体模型、SSE 帧载荷与响应形状。

成功响应直接返回类型化载荷（不套信封），错误统一返回四键信封
`{"code", "message", "data", "request_id"}`；业务 DTO 由 `src.services.dto`
定义并在此转出。SSE 帧序为 `start`（1 帧）→ `(status | delta)`（0～N 帧）→ `done | error`（1 帧）。
"""

from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field

from src.services.dto import (
    AuthTokenResponse,
    ModelChannelRow,
    SessionDetailResponse,
    SessionMessagesResponse,
    SessionMetaResponse,
    SessionRow,
    UserPublicResponse,
)
from src.services.knowledge import (
    DocumentSummary,
    KnowledgeListResponse,
    KnowledgeMutationResponse,
)

__all__ = [
    "AuthLoginRequest",
    "AuthMeResponse",
    "AuthRegisterRequest",
    "AuthTokenResponse",
    "CancelRunResponse",
    "DocumentSummary",
    "ErrorEnvelope",
    "HealthCheckResponse",
    "HealthResponse",
    "KnowledgeDocumentUpsert",
    "KnowledgeListResponse",
    "KnowledgeMutationResponse",
    "KnowledgeStatusUpdate",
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
    "SseStatus",
    "UserPublicResponse",
    "ValidationErrorData",
    "ValidationErrorEnvelope",
    "ValidationErrorItem",
]


class _StrictRequest(BaseModel):
    """HTTP 请求体基类：拒绝未声明的多余字段，避免前端拼写错误被静默吞掉。"""

    model_config = ConfigDict(extra="forbid")


class AuthRegisterRequest(_StrictRequest):
    """`POST /api/auth/register` 注册请求体。"""

    username: str = Field(description="用户名（3–32 位字母、数字或 . _ -）")
    password: str = Field(description="登录密码（8–128 位字符）")


class AuthLoginRequest(_StrictRequest):
    """`POST /api/auth/login` 登录请求体。"""

    username: str = Field(description="已注册用户名")
    password: str = Field(description="登录密码")


class AuthMeResponse(TypedDict):
    """`GET /api/auth/me` 响应：当前登录用户与服务端鉴权开关状态。"""

    user: UserPublicResponse | None
    auth_enabled: bool


class MessageCreate(_StrictRequest):
    """`POST /api/sessions/{session_id}/messages` 请求体。

    `user_message_id` 为可选的客户端生成 UUID，原样回显于 `start` 帧供乐观气泡认领与去重。
    """

    question: str = Field(description="用户提问内容（上限 2000 字符）")
    user_message_id: str | None = Field(
        default=None, description="可选客户端消息 UUID，原样回显于 start 帧"
    )
    channel_id: str | None = Field(default=None, description="可选模型渠道标识")
    model: str | None = Field(default=None, description="可选模型名称（须在对应渠道白名单内）")


class SessionCreate(_StrictRequest):
    """POST /api/sessions 请求体。

    两个字段都可省：`title` 省了就是「新会话」；`session_id` 省了服务端生成，
    前端已经有 UUID（本地先开聊的场景）就带上来，避免出现两个 ID。
    """

    title: str | None = Field(default=None, description="可选会话标题，省略时默认为新会话")
    session_id: str | None = Field(
        default=None, description="可选客户端预生成 UUID，同 owner 重复提交时幂等返回"
    )


class SessionRename(_StrictRequest):
    """PATCH /api/sessions/{session_id} 请求体。"""

    title: str = Field(description="新的会话标题")


class KnowledgeDocumentUpsert(_StrictRequest):
    """POST /api/knowledge/documents 在线上传/更新制度文档请求体。"""

    doc_id: str = Field(description="制度唯一编号（1–32 位字母、数字、下划线或连字符，如 A101）")
    doc_title: str = Field(description="制度标题（上限 120 字符）")
    content: str = Field(description="Markdown 或纯文本正文（上限 200000 字符）")
    status: str = Field(default="现行有效", description="生效状态（现行有效 / 已废止）")
    version: str = Field(default="V1.0", description="版本号（上限 32 字符）")
    family: str = Field(default="", description="制度族分类（上限 64 字符）")
    effective_date: str = Field(default="", description="生效日期说明（上限 32 字符）")


class KnowledgeStatusUpdate(_StrictRequest):
    """PATCH /api/knowledge/documents/{doc_id}/status 切换文档状态请求体。"""

    status: str = Field(description="目标生效状态（现行有效 / 已废止）")


class SseStart(TypedDict):
    """SSE 流开始帧：承载协议版本、请求/会话/运行标识与流内消息标识。

    `run_id` 为 `runs` 表主键与取消接口入参；`user_message_id` / `assistant_message_id`
    仅作为流内传输标识供前端绑定气泡，不落库。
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


class SseStatus(TypedDict, total=False):
    """实时阶段进度事件：用于前端展示路由、检索、生成与核验状态。"""

    stage: str
    label: str
    n_docs: int
    n_evidence: int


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
    """创建或重命名会话的响应；时间戳来自元数据表非空列。"""

    session: SessionMetaResponse


class SessionListResponse(TypedDict):
    """会话列表响应。

    `sessions` 每项的时间可空：只有 checkpoint 的老会话没有 `created_at`。
    """

    sessions: list[SessionRow]


# 直接复用服务层对外安全 DTO，避免同构 TypedDict 重复定义与路由层逐项拷贝。
ModelChannel = ModelChannelRow


class ErrorEnvelope(TypedDict):
    """统一 HTTP 错误四键信封（覆盖 4xx / 5xx，替代 FastAPI 默认 detail 形状）。"""

    code: str
    message: str
    data: object | None
    request_id: str


class ValidationErrorItem(TypedDict):
    """422 参数校验失败中的单条字段明细。"""

    source: str
    field: str
    message: str


class ValidationErrorData(TypedDict):
    """422 响应信封的 `data` 载荷。"""

    errors: list[ValidationErrorItem]


class ValidationErrorEnvelope(TypedDict):
    """422 参数校验失败的四键错误信封（用于在 OpenAPI 中覆盖默认 HTTPValidationError）。"""

    code: str
    message: str
    data: ValidationErrorData
    request_id: str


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
