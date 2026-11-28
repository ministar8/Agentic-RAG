"""执行入口：一次问答 → 事件流（token / done）或最终响应。

**流式过滤规则只有一条**：带 `nostream` 标签的调用（意图路由）不产 token。
路由的输出是一段 JSON，混进答案流会让用户先看到 `{"intent":...}`。
这与参照项目给路由模型加 `tags=["nostream"]` 的做法一致，但过滤发生在
消息流的 metadata 上，而不是靠节点顺序猜。

图按调用现场装配：`channel_id` / `model` 是请求级参数，装配一次约毫秒级，
换来的是「换模型不重建会话状态」——checkpointer 由外部持有，与图实例解耦。

**只有一个异步出口**（`astream` / `arun`）：整条链的 I/O 都是 `await`，
同步版本删掉之后不会再有人把网络等待丢回线程池。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.infra.llm import build_chat_model

from .graph import RECURSION_LIMIT, build_graph
from .response import empty_response, to_response

logger = logging.getLogger(__name__)


def _is_router_noise(metadata: dict[str, Any]) -> bool:
    """路由调用不产 token。"""
    tags = metadata.get("tags") or []
    return "nostream" in tags


def _config(
    thread_id: str | None, recorder: list[dict], channel_id: str | None = None
) -> dict[str, Any]:
    """运行配置：会话 id（可选）+ 观测记录器 + 渠道（供 meta 溯源）+ 递归上限。"""
    configurable: dict[str, Any] = {"trace_recorder": recorder}
    if thread_id:
        configurable["thread_id"] = thread_id
    if channel_id:
        configurable["channel_id"] = channel_id
    return {"configurable": configurable, "recursion_limit": RECURSION_LIMIT}


def _answer_piece(payload: tuple[BaseMessage, dict[str, Any]]) -> str:
    """从 `messages` 模式的载荷里取答案增量；不是答案的帧一律返回空串。

    过滤规则只有这一份：`astream` 与 `arun` 都走它，避免两条出口在
    「什么算 token」上分叉——分叉的后果是流式有 token、非流式没有。
    """
    chunk, metadata = payload
    if _is_router_noise(metadata or {}):
        return ""
    # 只放行模型增量：`messages` 模式也会吐出 ToolMessage（工具返回的 JSON）
    # 与完整 AIMessage，不过滤就会把证据包原文当答案流打到前端。
    if not isinstance(chunk, AIMessageChunk):
        return ""
    if getattr(chunk, "tool_call_chunks", None):
        return ""  # 工具调用帧不是答案文本
    return getattr(chunk, "text", "") or ""


async def astream(
    question: str,
    *,
    checkpointer: BaseCheckpointSaver[str] | None = None,
    thread_id: str | None = None,
    channel_id: str | None = None,
    model: str | None = None,
) -> AsyncIterator[tuple[str, Any]]:
    """产出 `("token", str)` 与末尾 `("done", dict)` 的异步事件流。

    与同步版共用 `_config` / `_answer_piece` / `_is_router_noise`，只在「谁去推
    图」这一点上不同（`graph.astream` 而非 `graph.stream`）。

    **当前是刻意的中间态**：`OpenAICompatibleChat` 只实现同步 `_stream`，所以
    `BaseChatModel._astream` 的默认实现会把同步迭代器逐块丢进线程池
    （`run_in_executor`），token 能逐块流出，但每块一次线程切换。等
    `OpenAICompatibleChat` 补了 `_astream`（httpx 异步流）之后，这里一行不用改
    就变成零切换——调用方契约（产出二元组序列）已经定死。
    """
    text = (question or "").strip()
    if not text:
        yield ("done", {"status": "empty_query"})
        return

    chat = build_chat_model(channel_id, model)
    recorder: list[dict] = []
    graph = build_graph(chat, checkpointer)
    config = _config(thread_id, recorder, channel_id)
    final: dict[str, Any] | None = None

    async for ns, mode, payload in graph.astream(
        {"messages": [HumanMessage(content=text)]},
        config,
        stream_mode=["messages", "values"],
        # 内层 create_agent 是**子图**：不开 subgraphs 时它的 LLM 增量到不了外层，
        # 表现为「SSE 一帧 token 都没有、最后整段答案一次性出现」。
        subgraphs=True,
    ):
        if mode == "values":
            # 子图也会吐 values，但它的 state 只有 messages；只有根命名空间是终态
            if not ns and isinstance(payload, dict):
                final = payload
            continue
        piece = _answer_piece(payload)
        if piece:
            yield ("token", piece)

    yield ("done", dict(final or {}))


async def arun(
    question: str,
    *,
    checkpointer: BaseCheckpointSaver[str] | None = None,
    thread_id: str | None = None,
    channel_id: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """跑一轮并返回最终响应（CLI 与评测用，不需要 token 流）。"""
    result: dict[str, Any] = empty_response("no_output")
    async for kind, payload in astream(
        question,
        checkpointer=checkpointer,
        thread_id=thread_id,
        channel_id=channel_id,
        model=model,
    ):
        if kind == "done":
            result = to_response(payload)
    return result


async def _main() -> int:
    """命令行入口：不经服务、不经前端，单独验证路由与工具循环（闸门 2）。

    Returns:
        进程退出码；恒为 0，异常由 Python 默认处理。
    """
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m src.agents.run")
    parser.add_argument("query", help="用户问题")
    parser.add_argument("--channel-id", default=None, help="渠道；缺省走 settings")
    parser.add_argument("--model", default=None, help="模型；缺省走 settings")
    parser.add_argument("--thread-id", default=None, help="会话 id，多轮时传")
    parser.add_argument("--stream", action="store_true", help="逐 token 打印，而不是整段 JSON")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    kwargs = {"thread_id": args.thread_id, "channel_id": args.channel_id, "model": args.model}
    if args.stream:
        async for kind, payload in astream(args.query, **kwargs):
            if kind == "token":
                print(payload, end="", flush=True)
            else:
                print("\n---")
                print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return 0
    out = await arun(args.query, **kwargs)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
