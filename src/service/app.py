"""FastAPI 应用工厂 + 启动钩子 + uvicorn 入口。

service 是最上层：依赖 memory / infra，把图接成 HTTP。
路由实现见 routes.py；错误契约见 errors.py；本文件只负责组装、启动自检与生命周期。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.infra import settings as C
from src.infra.checkpointer import build_checkpointer
from src.infra.logging import setup_logging
from src.prompts import validate as validate_prompts
from src.service.errors import install as install_errors
from src.service.health import preflight
from src.service.routes import register
from src.service.store import build_session_store


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动：日志 → 提示词契约 → 严格自检 → checkpointer + 会话表；关闭时释放连接。

    图不在这里建：编排层按请求装配（渠道/模型是请求级参数），
    只有 checkpointer 与会话元数据需要跨请求共享——会话存在哪，与「用哪个模型」无关。

    顺序有讲究：`validate_prompts` 与 `preflight` 都是本地校验/自检，放在建库之前，
    配置错了就没必要先落一个 SQLite 文件出来。
    """
    setup_logging()  # 内部 force=True，替换 uvicorn 已装的 handler
    # 提示词契约是本地校验，放在网络自检之前：占位符/片段错了就没必要等 Qdrant 超时。
    # 不接这一步的话，改坏提示词要等到第一个用户请求才炸。
    validate_prompts()
    await preflight(strict=True)  # 阻断级失败不起服务
    cp = await build_checkpointer()
    store = build_session_store()
    app.state.checkpointer = cp
    app.state.sessions = store
    try:
        yield
    finally:
        conn = getattr(cp, "conn", None)
        if conn is not None:
            await conn.close()


def create_app() -> FastAPI:
    """组装 FastAPI 应用：统一异常层 + API 路由 + 静态页（挂根路径）。"""
    app = FastAPI(title="Agentic-RAG", lifespan=lifespan)
    install_errors(app)  # 必须在注册路由之前：handler 是应用级配置，顺序无所谓，但先装更直观
    register(app)
    static = C.ROOT / "static"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=str(static), html=True), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    """启动入口：python -m src.service.app --host --port。"""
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
