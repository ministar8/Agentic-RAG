"""HTTP 端点：认证、聊天（SSE）、会话 CRUD、知识库管理、模型列表、健康检查。

本文件仅负责声明路由、状态码、依赖注入与响应映射；业务规则在 `src.services`，
异常翻译在 `src.api.errors`，SSE 帧映射在 `src.api.sse`。成功响应直接返回类型化
载荷，错误统一走四键信封。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent

from src.api.contracts import (
    AuthLoginRequest,
    AuthMeResponse,
    AuthRegisterRequest,
    AuthTokenResponse,
    CancelRunResponse,
    HealthCheckResponse,
    HealthResponse,
    KnowledgeDocumentUpsert,
    KnowledgeListResponse,
    KnowledgeMutationResponse,
    KnowledgeStatusUpdate,
    MessageCreate,
    ModelDefaults,
    ModelsResponse,
    SessionCreate,
    SessionDetailResponse,
    SessionListResponse,
    SessionMessagesResponse,
    SessionRename,
    SessionResponse,
    ValidationErrorEnvelope,
)
from src.api.deps import (
    checked_message,
    checked_uuid,
    claimed_session,
    extract_bearer_token,
    get_auth_service,
    get_chat_service,
    get_knowledge_service,
    get_session_service,
    owner_of,
    require_admin,
)
from src.api.errors import request_id_of
from src.api.sse import stream_frames
from src.services import run_control
from src.services.auth import REFRESH_COOKIE_NAME, REFRESH_COOKIE_PATH, AuthService
from src.services.chat import ChatCommand, ChatService
from src.services.errors import BadRequest, Unauthorized
from src.services.health import preflight
from src.services.knowledge import KnowledgeService
from src.services.models import catalog
from src.services.sessions import DEFAULT_LIST_LIMIT, SessionService

router = APIRouter(
    responses={
        422: {
            "model": ValidationErrorEnvelope,
            "description": "请求参数校验失败（统一四键错误信封）",
        }
    }
)

# 历史分页默认页大小与上限（轮）。默认取「一屏多一点」，上限防一次拉爆整段历史。
MESSAGE_PAGE_LIMIT = 20
MESSAGE_PAGE_MAX = 100

# run_id 只挡长度、不校验 UUID：取消接口承诺「点了停止必有回应」，形状合规但查不到的 id
# 一律 False；只有长到不可能成立的输入才 400，既避免原样回显任意长串，也不把「没有任务」
# 误报成错误。
MAX_RUN_ID = 64


def _set_refresh_cookie(response: Response, token: str, *, max_age: int, secure: bool) -> None:
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=secure,
        path=REFRESH_COOKIE_PATH,
    )


def _clear_refresh_cookie(response: Response, *, secure: bool) -> None:
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=secure,
        path=REFRESH_COOKIE_PATH,
    )


@router.post("/api/auth/register", status_code=201)
async def register_user(
    body: AuthRegisterRequest,
    request: Request,
    response: Response,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> AuthTokenResponse:
    """注册新用户并返回 Access Token，同时通过 HttpOnly Cookie 下发 Refresh Token。"""
    payload, refresh_token = await auth.register(body.username, body.password)
    _set_refresh_cookie(
        response,
        refresh_token,
        max_age=auth.refresh_ttl_seconds,
        secure=bool(getattr(request.app.state, "cookie_secure", False)),
    )
    return payload


@router.post("/api/auth/login", status_code=200)
async def login_user(
    body: AuthLoginRequest,
    request: Request,
    response: Response,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> AuthTokenResponse:
    """校验用户名与密码并签发双 Token（Refresh Token 写入 HttpOnly Cookie）。"""
    payload, refresh_token = await auth.login(body.username, body.password)
    _set_refresh_cookie(
        response,
        refresh_token,
        max_age=auth.refresh_ttl_seconds,
        secure=bool(getattr(request.app.state, "cookie_secure", False)),
    )
    return payload


@router.post("/api/auth/refresh", status_code=200)
async def refresh_token(
    request: Request,
    response: Response,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> AuthTokenResponse:
    """凭 HttpOnly Refresh Cookie 轮换刷新双 Token。"""
    raw_cookie = request.cookies.get(REFRESH_COOKIE_NAME)
    payload, next_refresh = await auth.refresh(raw_cookie)
    _set_refresh_cookie(
        response,
        next_refresh,
        max_age=auth.refresh_ttl_seconds,
        secure=bool(getattr(request.app.state, "cookie_secure", False)),
    )
    return payload


@router.post("/api/auth/logout", status_code=204)
async def logout_user(
    request: Request,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> Response:
    """吊销当前 Refresh Token 并清除 Cookie（幂等）。"""
    await auth.logout(request.cookies.get(REFRESH_COOKIE_NAME))
    resp = Response(status_code=204)
    _clear_refresh_cookie(resp, secure=bool(getattr(request.app.state, "cookie_secure", False)))
    return resp


@router.get("/api/auth/me", status_code=200)
async def auth_me(
    request: Request,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> AuthMeResponse:
    """返回当前登录用户信息与服务端鉴权开关状态。"""
    auth_enabled = bool(getattr(request.app.state, "auth_enabled", True))
    token = extract_bearer_token(authorization)
    if not token:
        if auth_enabled:
            raise Unauthorized("请先登录")
        return {"user": None, "auth_enabled": False}
    user = await get_auth_service(request).current_user(token)
    return {"user": user, "auth_enabled": auth_enabled}


@router.post("/api/sessions/{session_id}/messages", response_class=EventSourceResponse)
async def send_message(
    request: Request,
    body: Annotated[MessageCreate, Depends(checked_message)],
    sid: Annotated[str, Depends(claimed_session)],
    owner: Annotated[str, Depends(owner_of)],
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
) -> AsyncIterator[ServerSentEvent]:
    """往会话发消息：占用与归属通过后流式跑图，SSE 输出 start/status/delta/done/error。

    错误分成两个通道，边界就是「响应头有没有发出」：
    - 依赖层（长度、模型选择、UUID、归属、占用）→ 真 HTTP 400/404/409，客户端拿到
      JSON 信封，不产生任何 SSE 帧；
    - 生成器内部（图执行、模型调用）→ 已是 200，只能发 `error` 帧。

    `chat_service.stream(claim=False)`：占用已由 `claimed_session` 完成，服务层只负责跑图。
    """
    command = ChatCommand(
        question=body.question,
        session_id=sid,
        channel_id=body.channel_id,
        model=body.model,
        user_message_id=body.user_message_id,
    )
    async for frame in stream_frames(
        command,
        chat_service,
        owner,
        request_id_of(request),
        claim=False,
    ):
        yield frame


@router.post("/api/runs/{run_id}/cancel", status_code=200)
async def cancel_run(
    run_id: str,
    owner: Annotated[str, Depends(owner_of)],
) -> CancelRunResponse:
    """取消一轮进行中的回答；幂等，且「没有可取消的任务」不算错误。

    有这一轮 → `cancelled=True`；已经结束 / 从没开始 / 不属于当前用户 → `cancelled=False`，
    状态码仍是 200——404 只会逼客户端写一段「可能没有」的容错代码。

    只做「找到句柄 + 触发取消」，不等待任务退出：同步等待会把取消请求也拖住几十秒，
    而取消本身是异步的。真正的确认是原流上那帧 `error(code="CANCELLED")`。

    `run_id` 只挡长度、不校验 UUID，理由见 `MAX_RUN_ID`。
    """
    if len(run_id) > MAX_RUN_ID:
        raise BadRequest(f"run_id 超长（上限 {MAX_RUN_ID} 字符）")
    return {"run_id": run_id, "cancelled": run_control.cancel(run_id, owner=owner)}


@router.get("/api/models")
def models() -> ModelsResponse:
    """渠道 + 模型白名单（不含 base_url / 密钥），附默认配置标记。

    `services.models.catalog()` 给出目录，这里只做形状映射——路由不读 `infra.settings`。
    """
    found = catalog()
    default: ModelDefaults = {"is_stub": found["is_stub"], "model": found["default_model"]}
    return {"channels": found["channels"], "default": default}


@router.get("/api/health")
async def health(request: Request) -> HealthResponse:
    """按需自检：非阻断、不预热、不发付费请求。"""
    checks = await preflight(
        strict=False,
        warmup=False,
        probe_llm=False,
        retrieval_context=request.app.state.retrieval_context,
        model_factory=request.app.state.model_factory,
    )
    rows: list[HealthCheckResponse] = [
        {
            "name": c.name,
            "ok": c.ok,
            "detail": c.detail,
            "elapsed_ms": c.elapsed_ms,
            "blocking": c.blocking,
        }
        for c in checks
    ]
    return {"ok": all(c.ok or not c.blocking for c in checks), "checks": rows}


@router.post(
    "/api/sessions",
    status_code=201,
    responses={200: {"description": "幂等命中：该 session_id 已存在，未新建"}},
)
async def create_session(
    body: SessionCreate,
    response: Response,
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
) -> SessionResponse:
    """新建会话；首次 201，幂等命中 200。

    `session_id` 可选：前端本地先开聊时会带一个 UUID 上来，避免服务端再生成一个。
    重复提交同一个 id（同一 owner）不会产生第二条，也不会改掉已有标题——这种情况下
    「没有新建资源」，按幂等语义回 200，而不是 201 让客户端以为又建了一个。
    """
    tid = checked_uuid(body.session_id) if body.session_id is not None else None
    meta, created = await session_service.create(owner, body.title, tid)
    if not created:
        # 装饰器上的 201 是「默认路径」；幂等命中在这里改写。FastAPI 会把注入的
        # Response 上的状态码合并进最终响应，响应体仍走 response_model 序列化。
        response.status_code = 200
    return {"session": meta.as_dict()}


@router.get("/api/sessions")
async def sessions(
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
    limit: Annotated[int, Query(ge=1, le=200)] = DEFAULT_LIST_LIMIT,
) -> SessionListResponse:
    """会话列表：标题 + 最后问题 + 活跃时间，最近活跃在前。"""
    out = await session_service.list(owner, limit)
    return {"sessions": out}


@router.get("/api/sessions/{session_id}")
async def session(
    session_id: str,
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
) -> SessionDetailResponse:
    """单会话元数据（标题、轮次数、时间）；消息走 `/messages`。不存在返回 404。"""
    return await session_service.detail(owner, checked_uuid(session_id))


@router.get("/api/sessions/{session_id}/messages")
async def session_messages(
    session_id: str,
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
    limit: Annotated[int, Query(ge=1, le=MESSAGE_PAGE_MAX)] = MESSAGE_PAGE_LIMIT,
    before: Annotated[int | None, Query(ge=1)] = None,
) -> SessionMessagesResponse:
    """历史消息分页：默认返回最新一页，传 `before=<next_cursor>` 按轮次严格往前翻页。

    读取全量 `turns` 日志并按需回填条款证据，与模型输入的 Token 双水位线去冗余滑窗无关。
    """
    tid = checked_uuid(session_id)
    return await session_service.messages(owner, tid, limit=limit, before=before)


@router.patch("/api/sessions/{session_id}")
async def rename_session(
    session_id: str,
    body: SessionRename,
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
) -> SessionResponse:
    """重命名会话；老 checkpoint 会话由 SessionService 补建元数据。"""
    meta = await session_service.rename(owner, checked_uuid(session_id), body.title)
    return {"session": meta.as_dict()}


@router.delete("/api/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: str,
    owner: Annotated[str, Depends(owner_of)],
    session_service: Annotated[SessionService, Depends(get_session_service)],
) -> Response:
    """删除会话：checkpoint、运行记录、元数据一起删，重复删除不会留下半死不活的状态。

    语义定死在服务层：`runs` 随会话删除（派生数据，留着只会污染全局统计）；任一步失败
    元数据仍在，重试从头再走一遍即可（各步本身幂等）。会话不存在或不属于当前用户都回
    404——不同状态码会变成「这个 UUID 有没有人用」的探针；正在回答回 409。
    """
    await session_service.delete(owner, checked_uuid(session_id))
    return Response(status_code=204)


@router.get("/api/knowledge/documents")
async def list_knowledge_documents(
    _owner: Annotated[str, Depends(owner_of)],
    knowledge: Annotated[KnowledgeService, Depends(get_knowledge_service)],
    status: Annotated[str | None, Query()] = None,
    keyword: Annotated[str | None, Query(max_length=100)] = None,
) -> KnowledgeListResponse:
    """列出知识库全部制度文档与统计（支持按状态与关键词筛选）。"""
    return await knowledge.list_documents(status=status, keyword=keyword)


@router.post("/api/knowledge/documents", status_code=201)
async def upload_knowledge_document(
    body: KnowledgeDocumentUpsert,
    _admin: Annotated[str, Depends(require_admin)],
    knowledge: Annotated[KnowledgeService, Depends(get_knowledge_service)],
) -> KnowledgeMutationResponse:
    """在线切分、向量化并增量写入 Qdrant，随后原子热刷新内存 BM25 与元数据（仅管理员）。"""
    return await knowledge.upload_document(
        doc_id=body.doc_id,
        doc_title=body.doc_title,
        content=body.content,
        status=body.status,
        version=body.version,
        family=body.family,
        effective_date=body.effective_date,
    )


@router.patch("/api/knowledge/documents/{doc_id}/status")
async def update_knowledge_document_status(
    doc_id: str,
    body: KnowledgeStatusUpdate,
    _admin: Annotated[str, Depends(require_admin)],
    knowledge: Annotated[KnowledgeService, Depends(get_knowledge_service)],
) -> KnowledgeMutationResponse:
    """在线切换制度文档状态（现行有效 / 已废止）并原子热刷新内存索引（仅管理员）。"""
    return await knowledge.update_status(doc_id, body.status)


@router.delete("/api/knowledge/documents/{doc_id}")
async def delete_knowledge_document(
    doc_id: str,
    _admin: Annotated[str, Depends(require_admin)],
    knowledge: Annotated[KnowledgeService, Depends(get_knowledge_service)],
) -> KnowledgeMutationResponse:
    """在线删除制度文档并原子热刷新内存索引（仅管理员）。"""
    return await knowledge.delete_document(doc_id)


async def _unknown_api(rest: str) -> Response:
    """未命中的 `/api/*`：明确回 404 信封，而不是让静态目录去回答。

    `main.create_app` 把 `frontend/dist/` 挂在 `/` 上，未命中的路径会继续落到它：
    GET 拿到的是静态资源的 "Not Found"，POST 更糟——StaticFiles 只接受 GET/HEAD，
    于是回 405「方法不允许」，把「没有这个接口」说成「方法写错了」。
    """
    raise HTTPException(status_code=404, detail="接口不存在")


def register(app: FastAPI) -> None:
    """把路由挂到 app；最后补一条 `/api/*` 兜底 404。

    顺序有讲究：兜底必须排在全部真实端点之后，否则会抢走 `/api/sessions/...`。
    `main.create_app` 在 `register` 之后才挂静态目录，所以这条路由也在静态之前生效。
    """
    app.include_router(router)
    app.add_api_route(
        "/api/{rest:path}",
        _unknown_api,
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"],
        include_in_schema=False,
    )
