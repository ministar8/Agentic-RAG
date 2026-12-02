"""HTTP 端点：聊天（SSE）、会话 CRUD、模型列表、健康检查。

本文件只做三件事：声明路由与状态码、把 `app.state` 上的服务接进依赖、把服务结果
原样交给响应模型。业务判断在 `services/`，SQL 在 `stores/`，异常到状态码的翻译在
`errors.py`，帧映射在 `sse.py`，依赖在 `deps.py`。

**成功响应不套信封**：创建/改名回 `{"session": …}`、列表回 `{"sessions": […]}`、
分页回 `{"messages", "has_more", "next_cursor", "turn_count"}`、取消失败也是 200。
只有错误走 `{"code","message","data","request_id"}` 四键信封——前端按 `response.ok` 分流。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent

from src.api.contracts import (
    CancelRunResponse,
    HealthCheckResponse,
    HealthResponse,
    MessageCreate,
    ModelChannel,
    ModelDefaults,
    ModelsResponse,
    SessionCreate,
    SessionDetailResponse,
    SessionListResponse,
    SessionMessagesResponse,
    SessionRename,
    SessionResponse,
)
from src.api.deps import checked_message, checked_uuid, claimed_session, owner_of
from src.api.errors import request_id_of
from src.api.sse import stream_frames
from src.services import run_control
from src.services.chat import ChatCommand
from src.services.errors import BadRequest
from src.services.health import preflight
from src.services.models import catalog
from src.services.sessions import DEFAULT_LIST_LIMIT, SessionService

router = APIRouter()

# 历史分页默认页大小与上限（轮）。默认取「一屏多一点」，上限防一次拉爆整段历史。
MESSAGE_PAGE_LIMIT = 20
MESSAGE_PAGE_MAX = 100

# run_id 只挡长度、不校验 UUID：取消接口承诺「点了停止必有回应」，形状合规但查不到的 id
# 一律 False；只有长到不可能成立的输入才 400，既避免原样回显任意长串，也不把「没有任务」
# 误报成错误。
MAX_RUN_ID = 64


@router.post("/api/sessions/{session_id}/messages", response_class=EventSourceResponse)
async def send_message(
    request: Request,
    body: Annotated[MessageCreate, Depends(checked_message)],
    sid: Annotated[str, Depends(claimed_session)],
    owner: Annotated[str, Depends(owner_of)],
) -> AsyncIterator[ServerSentEvent]:
    """往会话里发一条消息：占用与归属通过后流式跑图，SSE 输出 start / delta / done / error。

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
        request.app.state.chat_service,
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
    channels: list[ModelChannel] = [
        {"channel_id": c["channel_id"], "label": c["label"], "models": c["models"]}
        for c in found["channels"]
    ]
    default: ModelDefaults = {"is_stub": found["is_stub"], "model": found["default_model"]}
    return {"channels": channels, "default": default}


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
    request: Request,
    response: Response,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionResponse:
    """新建会话；首次 201，幂等命中 200。

    `session_id` 可选：前端本地先开聊时会带一个 UUID 上来，避免服务端再生成一个。
    重复提交同一个 id（同一 owner）不会产生第二条，也不会改掉已有标题——这种情况下
    「没有新建资源」，按幂等语义回 200，而不是 201 让客户端以为又建了一个。
    """
    tid = checked_uuid(body.session_id) if body.session_id else None
    meta, created = await request.app.state.session_service.create(owner, body.title, tid)
    if not created:
        # 装饰器上的 201 是「默认路径」；幂等命中在这里改写。FastAPI 会把注入的
        # Response 上的状态码合并进最终响应，响应体仍走 response_model 序列化。
        response.status_code = 200
    return {"session": meta.as_dict()}


@router.get("/api/sessions")
async def sessions(
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
    limit: int = Query(DEFAULT_LIST_LIMIT, ge=1, le=200),
) -> SessionListResponse:
    """会话列表：标题 + 最后问题 + 活跃时间，最近活跃在前。"""
    out = await request.app.state.session_service.list(owner, limit)
    return {"sessions": out}


@router.get("/api/sessions/{session_id}")
async def session(
    session_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionDetailResponse:
    """单会话元数据（标题、轮次数、时间）；消息走 `/messages`。不存在返回 404。"""
    service: SessionService = request.app.state.session_service
    return await service.detail(owner, checked_uuid(session_id))


@router.get("/api/sessions/{session_id}/messages")
async def session_messages(
    session_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
    limit: int = Query(MESSAGE_PAGE_LIMIT, ge=1, le=MESSAGE_PAGE_MAX),
    before: int | None = Query(None, ge=1),
) -> SessionMessagesResponse:
    """历史消息分页：默认返回最新一页，`before=<上一页 next_cursor>` 往前翻。

    `before` 是**轮次编号（turn，从 1 开始）**，不是偏移量：服务端取 `turn < before`
    的部分，所以相邻页不重不漏。前端应当把它当不透明游标——原样回传 `next_cursor`，
    不要自己 ±1，也不要按「已加载条数」计算。

    与模型上下文无关——模型只读 `history` 那 3 轮窗口，这里读的是全量 `turns` 日志。
    返回结构（`messages` / `has_more` / `next_cursor` / `turn_count`）的约定见
    `services.dto.SessionMessagesResponse`。
    """
    service: SessionService = request.app.state.session_service
    tid = checked_uuid(session_id)
    return await service.messages(owner, tid, limit=limit, before=before)


@router.patch("/api/sessions/{session_id}")
async def rename_session(
    session_id: str,
    body: SessionRename,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> SessionResponse:
    """重命名会话；老 checkpoint 会话由 SessionService 补建元数据。"""
    meta = await request.app.state.session_service.rename(
        owner, checked_uuid(session_id), body.title
    )
    return {"session": meta.as_dict()}


@router.delete("/api/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: str,
    request: Request,
    owner: Annotated[str, Depends(owner_of)],
) -> Response:
    """删除会话：checkpoint、运行记录、元数据一起删，重复删除不会留下半死不活的状态。

    语义定死在服务层：`runs` 随会话删除（派生数据，留着只会污染全局统计）；任一步失败
    元数据仍在，重试从头再走一遍即可（各步本身幂等）。会话不存在或不属于当前用户都回
    404——不同状态码会变成「这个 UUID 有没有人用」的探针；正在回答回 409。
    """
    await request.app.state.session_service.delete(owner, checked_uuid(session_id))
    return Response(status_code=204)


async def _unknown_api(rest: str) -> Response:
    """未命中的 `/api/*`：明确回 404 信封，而不是让静态目录去回答。

    `main.create_app` 把 `static/` 挂在 `/` 上，未命中的路径会继续落到它：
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
        methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        include_in_schema=False,
    )
