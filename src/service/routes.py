"""HTTP 路由 + SSE 帧封装（docs/03 §1）。

服务层只做 HTTP 映射：`done` 帧直接用 `to_response()` 投影，不新建第二份；
节点异常冒泡时转 `error` 帧。校验在进图之前，非法选择直接 400、不开流。

图是同步实现，所以执行放在独立线程里，主协程只做「搬运 + 心跳」。这样做有三
个原因：一是在异步生成器里直接跑会占住事件循环；二是交给 Starlette 的线程池
会被长链路长期占位；三是持锁请求的推进任务若也排在该池里，等锁的请求会把池
占满，形成真死锁。
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.infra import settings as C
from src.infra.llm import LLMError, build_chat_model
from src.memory.sessions import DEFAULT_SESSION_LIMIT, list_sessions, session_history
from src.service.health import preflight
from src.workflow.graph import stream
from src.workflow.response import to_response

router = APIRouter()
_MAX_QUESTION = 2000
# 检索 + 改写阶段可能十几秒没有 token，中间层与浏览器会当作空闲连接掐掉。
_HEARTBEAT_SECONDS = 15.0
_PING = ": ping\n\n"
# 少了这两个头，nginx 一类反代会把整条流缓冲完再发，「流式」等于没有。
_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

# 同一 thread_id 的串行锁。共享 checkpointer 下并发跑同一 thread 会互相覆盖
# state（实测 8 并发只剩 1 轮、且全部返回成功），所以按会话串行化。
# **只增不删**：单个 Lock 约 56 字节，按会话数线性增长可以忽略；回收要先判断
# 「有没有人在等」，那是竞态温床，不值得为这点内存换一个偶发 bug。
_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


class ChatRequest(BaseModel):
    """POST /api/chat 请求体。"""

    question: str
    thread_id: str
    channel_id: str | None = None
    model: str | None = None


def _sse(event: str, data: dict[str, Any]) -> str:
    """封装一帧 SSE（event + data）。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _lock_for(thread_id: str) -> threading.Lock:
    """取该会话的串行锁，不存在则创建。"""
    with _thread_locks_guard:
        lock = _thread_locks.get(thread_id)
        if lock is None:
            lock = _thread_locks[thread_id] = threading.Lock()
        return lock


def _validate_chat(req: ChatRequest) -> None:
    """边界校验：超长 / 非 UUID / 非法模型选择 → 400，不开流。"""
    if len(req.question) > _MAX_QUESTION:
        raise HTTPException(400, f"question 超长（上限 {_MAX_QUESTION} 字符）")
    try:
        uuid.UUID(req.thread_id)
    except (ValueError, TypeError, AttributeError) as e:
        raise HTTPException(400, "thread_id 必须是 UUID") from e
    try:
        build_chat_model(req.channel_id, req.model)
    except LLMError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    """问答主入口：校验后流式跑图，SSE 输出 delta / done / error。"""
    _validate_chat(req)
    graph = request.app.state.graph
    lock = _lock_for(req.thread_id)

    async def gen() -> AsyncIterator[str]:
        # 非阻塞抢锁。排队会让等锁的请求长期占住线程，持锁请求的下一帧排不上
        # 队就是死锁，所以忙时直接回一帧错误，让前端提示稍后重试。
        closed = threading.Event()
        if not lock.acquire(blocking=False):
            yield _sse(
                "error",
                {"type": "ThreadBusy", "message": "该会话有请求正在处理中，请稍后重试"},
            )
            return

        # try 紧贴 acquire：线程启动失败等异常也要放锁，否则该会话永久 ThreadBusy。
        started = False
        try:
            loop = asyncio.get_running_loop()
            box: asyncio.Queue[tuple[str, object]] = asyncio.Queue()

            def push(kind: str, payload: object) -> None:
                """从工作线程投递到事件循环；客户端已断开时静默丢弃。"""
                if closed.is_set():
                    return
                try:
                    loop.call_soon_threadsafe(box.put_nowait, (kind, payload))
                except RuntimeError:  # loop 已关闭
                    pass

            def worker() -> None:
                try:
                    for kind, payload in stream(
                        req.question,
                        graph=graph,
                        thread_id=req.thread_id,
                        channel_id=req.channel_id,
                        model=req.model,
                    ):
                        push(kind, payload)
                except Exception as e:  # noqa: BLE001 - 节点异常统一转 error 帧
                    push("error", e)
                finally:
                    push("end", None)
                    # 锁持有到图真正跑完，**不能**交给下面的生成器 finally：
                    # 客户端断连会立刻关闭生成器，而本线程仍在写 checkpoint。
                    # 提前放锁会让同会话新请求与孤儿 worker 并发覆盖状态、
                    # 静默丢轮次（实测断连后 history 只剩后一轮）。
                    # threading.Lock 允许跨线程释放。
                    lock.release()

            threading.Thread(target=worker, daemon=True, name="sse-chat").start()
            started = True
            while True:
                try:
                    kind, payload = await asyncio.wait_for(box.get(), timeout=_HEARTBEAT_SECONDS)
                except TimeoutError:
                    yield _PING
                    continue
                if kind == "end":
                    break
                if kind == "token":
                    yield _sse("delta", {"text": payload})
                elif kind == "error":
                    yield _sse(
                        "error",
                        {"type": type(payload).__name__, "message": str(payload)[:300]},
                    )
                else:
                    resp = to_response(cast("dict[str, Any]", payload))
                    resp["thread_id"] = req.thread_id
                    yield _sse("done", resp)
        finally:
            closed.set()
            # 只有线程没起来才由这里放锁；起来了就归 worker 的 finally 管。
            if not started:
                lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.get("/api/models")
def models() -> dict[str, Any]:
    """渠道 + 模型白名单（不含 base_url / 密钥），附默认配置标记。"""
    channels = [
        {"channel_id": cid, "label": cfg["label"], "models": list(cfg["models"])}
        for cid, cfg in C.CHANNEL_CONFIGS.items()
    ]
    provider = (C.LLM_PROVIDER or "stub").strip().lower()
    is_stub = provider == "stub"
    return {
        "channels": channels,
        "default": {"is_stub": is_stub, "model": None if is_stub else C.LLM_MODEL},
    }


@router.get("/api/health")
def health() -> dict[str, Any]:
    """按需自检：非阻断、不预热、不发付费请求。"""
    checks = preflight(strict=False, warmup=False, probe_llm=False)
    return {
        "ok": all(c.ok or not c.blocking for c in checks),
        "checks": [
            {
                "name": c.name,
                "ok": c.ok,
                "detail": c.detail,
                "elapsed_ms": c.elapsed_ms,
                "blocking": c.blocking,
            }
            for c in checks
        ],
    }


@router.get("/api/sessions")
def sessions(
    request: Request, limit: int = Query(DEFAULT_SESSION_LIMIT, ge=1, le=200)
) -> dict[str, Any]:
    """会话列表（checkpoint 读投影，最近活跃在前，默认最多 50 条）。"""
    return {"sessions": list_sessions(request.app.state.checkpointer, limit=limit)}


@router.get("/api/sessions/{thread_id}")
def session(thread_id: str, request: Request) -> dict[str, Any]:
    """单会话历史（3 轮滑窗快照）。"""
    try:
        uuid.UUID(thread_id)
    except (ValueError, TypeError, AttributeError) as e:
        raise HTTPException(400, "thread_id 必须是 UUID") from e
    return {
        "thread_id": thread_id,
        "history": session_history(request.app.state.checkpointer, thread_id),
    }


def register(app: FastAPI) -> None:
    """把路由挂到 app。"""
    app.include_router(router)
