"""组合根：把 infra / stores / services / api 接成可运行的应用，并给出 uvicorn 入口。

这是唯一允许同时 import 三层的地方——依赖注入需要一个知道全部实现的位置。
`api` 只认 services 的接口，`services` 只认 stores 的表操作，`stores` 只管 SQL；
本文件负责选实现（sqlite/memory）、定生命周期、装中间件，然后把 app 交出去。

启动：`python -m src.main --host --port`。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.api.errors import REQUEST_ID_HEADER
from src.api.errors import install as install_errors
from src.api.routes import register
from src.infra import settings as C
from src.infra.checkpointer import aclose_checkpointer, build_checkpointer
from src.infra.llm import build_chat_model
from src.infra.logging import setup_logging
from src.infra.security import resolve_jwt_secret
from src.infra.vectorstore import reset_async_client
from src.prompts.templates import validate_all as validate_prompts
from src.retrieval.bootstrap import build_retrieval_context
from src.retrieval.context import RetrievalContext
from src.services.auth import AuthService
from src.services.chat import ChatService
from src.services.health import preflight
from src.services.health import report as report_preflight
from src.services.knowledge import KnowledgeService
from src.services.sessions import SessionService
from src.services.threads import run_db
from src.stores.runs import build_run_store
from src.stores.sessions import build_session_store
from src.stores.users import build_user_store

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动：日志 → 提示词契约 → 严格自检（含僵尸运行清理）→ checkpointer + 会话表。

    图不在这里建：编排层按请求装配（渠道/模型是请求级参数），
    检索上下文、checkpointer 与会话元数据在启动时组装并跨请求共享。

    顺序有讲究：`validate_prompts` 与 `preflight` 都是本地校验/自检，放在建 checkpointer
    之前，配置错了就没必要先去开 checkpoint 库。唯一的例外是 run store：僵尸运行的清理
    并进了自检，所以它必须在 `preflight` 之前建好（会话库本来就是持久文件，不算新建）。
    """
    setup_logging()  # 内部 force=True，替换 uvicorn 已装的 handler
    cp: BaseCheckpointSaver[str] | None = None
    try:
        # 提示词契约是本地校验，放在网络自检之前：占位符/片段错了就没必要等 Qdrant 超时。
        # 不接这一步的话，改坏提示词要等到第一个用户请求才炸。
        validate_prompts()
        # run store 提前：`mark_stale_running` 作为非阻断项并入自检报告，避免“清理了但没人看见”
        runs = build_run_store()
        retrieval_context: RetrievalContext = build_retrieval_context()
        checks = await preflight(
            strict=True,
            retrieval_context=retrieval_context,
            model_factory=build_chat_model,
            cleanup_stale=runs.mark_stale_running,
        )
        logger.info("启动自检通过：\n%s", report_preflight(checks))
        cp = await build_checkpointer("sqlite")
        store = build_session_store()
        user_store = build_user_store()
        purged_tokens = await run_db(user_store.purge_expired_tokens)
        if purged_tokens:
            logger.info("启动清理过期 Refresh Token：%d 条", purged_tokens)
        auth_service = AuthService(
            users=user_store,
            secret=resolve_jwt_secret(),
            access_ttl_seconds=C.JWT_ACCESS_TTL_SECONDS,
            refresh_ttl_seconds=C.JWT_REFRESH_TTL_SECONDS,
        )
        app.state.retrieval_context = retrieval_context
        app.state.model_factory = build_chat_model
        app.state.auth_service = auth_service
        app.state.auth_enabled = C.AUTH_ENABLED
        app.state.cookie_secure = C.JWT_COOKIE_SECURE
        app.state.chat_service = ChatService(
            checkpointer=cp,
            sessions=store,
            retrieval_context=retrieval_context,
            model_factory=build_chat_model,
            runs=runs,
        )
        app.state.session_service = SessionService(checkpointer=cp, sessions=store, runs=runs)
        corpus_store = getattr(retrieval_context, "store", None)
        app.state.knowledge_service = (
            KnowledgeService(corpus_store) if corpus_store is not None else None
        )
        app.state.run_store = runs
        yield
    finally:
        try:
            if cp is not None:
                await aclose_checkpointer(cp)
        finally:
            await reset_async_client()


def create_app() -> FastAPI:
    """组装 FastAPI 应用：统一异常层 + API 路由 + 静态页（挂根路径）。"""
    app = FastAPI(title="Agentic-RAG", lifespan=lifespan)
    install_errors(app)  # 必须在注册路由之前：handler 是应用级配置，顺序无所谓，但先装更直观
    register(app)
    if C.CORS_ORIGINS:
        # 仅分域部署时挂载；通配符 "*" 按 CORS 规范不能与 allow_credentials=True 共存。
        origins = list(C.CORS_ORIGINS)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials="*" not in origins,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[REQUEST_ID_HEADER],
        )
    frontend_dist = C.ROOT / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    """启动入口：python -m src.main --host --port。"""
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Agentic-RAG HTTP 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
