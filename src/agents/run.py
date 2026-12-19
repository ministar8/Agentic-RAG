"""执行入口：一次问答 → 事件流（status / token / done）或最终响应。

流式过滤规则：带 `nostream` 标签的模型调用（如后台滚动摘要）不透传增量 token；
`policy` 最终答案直接走原生 `AIMessageChunk` 流式输出，`policy_node` 仅通过 `custom` 通道
推送工具检索与思考进度，终态再由 `finalize_node` 完成引用越界校验并写入 `done`。

图按调用现场装配：`channel_id` / `model` 是请求级参数，装配一次约毫秒级，
换来的是“换模型不重建会话状态”——checkpointer 由外部持有，与图实例解耦。

对外统一异步出口（`astream` / `arun`）：整条链的 I/O 均为 `await`，
避免同步包装把网络等待丢回线程池。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any, Literal, cast

import anyio
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.infra.llm import build_chat_model
from src.infra.logging import setup_logging
from src.retrieval.context import RetrievalContext
from src.tools.contracts import TraceRecorder

from .contracts import AgentConfigurable, ChatModelFactory, StreamStatus
from .graph import RECURSION_LIMIT, build_graph
from .response import ChatResponse, empty_response, to_response
from .schemas import AgentState

logger = logging.getLogger(__name__)

AgentToken = tuple[Literal["token"], str]
AgentStatus = tuple[Literal["status"], StreamStatus]
AgentDone = tuple[Literal["done"], dict[str, Any]]
AgentStreamEvent = AgentToken | AgentStatus | AgentDone


def _is_nostream(metadata: dict[str, Any]) -> bool:
    """带 `nostream` 标签的模型调用（如滚动摘要）不直接透传原始 token。"""
    tags = metadata.get("tags") or []
    return "nostream" in tags


def _config(
    session_id: str | None,
    recorder: TraceRecorder,
    channel_id: str | None = None,
    retrieval_context: RetrievalContext | None = None,
) -> RunnableConfig:
    """运行配置：会话 id（可选）+ 观测记录器 + 轮级证据/调用预算 + 渠道与递归上限。"""
    configurable: AgentConfigurable = {
        "trace_recorder": recorder,
        "evidence_recorder": [],
        "tool_call_budget": {"used": 0},
    }
    sid = (session_id or "").strip()
    cid = (channel_id or "").strip()
    if sid:
        # LangGraph 按 configurable["thread_id"] 给 checkpoint 分组，这是框架约定的键名；
        # 业务层统一叫 session_id，只在这一处做映射。
        configurable["thread_id"] = sid
    if cid:
        configurable["channel_id"] = cid
    if retrieval_context is not None:
        configurable["retrieval_context"] = retrieval_context
    return {
        "configurable": cast(dict[str, Any], configurable),
        "recursion_limit": RECURSION_LIMIT,
    }


def _answer_piece(payload: tuple[BaseMessage, dict[str, Any]]) -> str:
    """从 `messages` 模式的载荷里取答案增量；不是答案的帧一律返回空串。

    过滤规则只有这一份：`astream` 与 `arun` 都走它，避免两条出口在
    “什么算 token”上分叉——分叉的后果是流式有 token、非流式没有。
    """
    chunk, metadata = payload
    if _is_nostream(metadata or {}):
        return ""
    # 只放行模型增量：ToolMessage 的证据文本与完整 AIMessage 都不是答案 token。
    if not isinstance(chunk, AIMessageChunk):
        return ""
    if getattr(chunk, "tool_call_chunks", None):
        return ""  # 工具调用帧不是答案文本
    return getattr(chunk, "text", "") or ""


async def astream(
    question: str,
    *,
    checkpointer: BaseCheckpointSaver[str] | None = None,
    session_id: str | None = None,
    channel_id: str | None = None,
    model: str | None = None,
    retrieval_context: RetrievalContext | None = None,
    model_factory: ChatModelFactory | None = None,
) -> AsyncIterator[AgentStreamEvent]:
    """产出 `("status", ...)`、`("token", str)` 与末尾 `("done", AgentState)` 的异步事件流。

    `policy` 最终答案直接流式透传 `AIMessageChunk` 文本，工具检索与思考进度经 `custom` 通道推送，
    终态校验后随 `done` 返回完整状态。模型和工具链均为原生异步路径，不依赖同步回退。
    """
    text = (question or "").strip()
    if not text:
        yield ("done", {"status": "empty_query"})
        return

    sid = (session_id or "").strip()
    if checkpointer is not None and not sid:
        raise ValueError("使用 checkpointer 时必须提供非空 session_id")

    factory = model_factory if model_factory is not None else build_chat_model
    chat = factory(channel_id, model)
    recorder: TraceRecorder = []
    graph = build_graph(chat, checkpointer)
    config = _config(sid, recorder, channel_id, retrieval_context)
    initial: AgentState = {"messages": [HumanMessage(content=text)]}
    stream_modes: list[Literal["messages", "values", "custom"]] = [
        "messages",
        "values",
        "custom",
    ]
    final: AgentState | None = None

    graph_stream = graph.astream(
        initial,
        config,
        stream_mode=stream_modes,
        # 内层 create_agent 是子图：不开 subgraphs 时它的 LLM 增量到不了外层，
        # 表现为 SSE 无 token 增量、末尾整段答案一次性到达。
        subgraphs=True,
    )
    try:
        async for ns, mode, payload in graph_stream:
            if mode == "values":
                # 子图也会吐 values，但它的 state 只有 messages；只有根命名空间是终态
                if not ns and isinstance(payload, dict):
                    final = cast(AgentState, payload)
                continue
            if mode == "custom":
                if isinstance(payload, dict):
                    kind = payload.get("type")
                    if kind == "token":
                        text_piece = payload.get("text")
                        if isinstance(text_piece, str) and text_piece:
                            yield ("token", text_piece)
                    elif kind == "status":
                        status_payload = cast(
                            StreamStatus,
                            {k: v for k, v in payload.items() if k != "type"},
                        )
                        yield ("status", status_payload)
                continue
            piece = _answer_piece(cast(tuple[BaseMessage, dict[str, Any]], payload))
            if piece:
                yield ("token", piece)
    finally:
        aclose = getattr(graph_stream, "aclose", None)
        if callable(aclose):
            with anyio.CancelScope(shield=True):
                await aclose()

    yield ("done", dict(final or {}))


async def arun(
    question: str,
    *,
    checkpointer: BaseCheckpointSaver[str] | None = None,
    session_id: str | None = None,
    channel_id: str | None = None,
    model: str | None = None,
    retrieval_context: RetrievalContext | None = None,
    model_factory: ChatModelFactory | None = None,
) -> ChatResponse:
    """跑一轮并返回最终响应（CLI 与评测用，不需要 token 流）。"""
    result: ChatResponse = empty_response("generate_error")
    async for kind, payload in astream(
        question,
        checkpointer=checkpointer,
        session_id=session_id,
        channel_id=channel_id,
        model=model,
        retrieval_context=retrieval_context,
        model_factory=model_factory,
    ):
        if kind == "done":
            result = to_response(cast(AgentState, payload))
    return result


async def _main() -> int:
    """命令行入口：不经服务、不经前端，单独验证单循环 Agent 与工具调用（闸门 2）。

    Returns:
        进程退出码；恒为 0，异常由 Python 默认处理。
    """
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m src.agents.run")
    parser.add_argument("query", help="用户问题")
    parser.add_argument("--channel-id", default=None, help="渠道；缺省走 settings")
    parser.add_argument("--model", default=None, help="模型；缺省走 settings")
    parser.add_argument(
        "--session-id", default=None, help="可选 thread_id（CLI 单次调试不落盘，仅透传配置）"
    )
    parser.add_argument("--stream", action="store_true", help="逐 token 打印，而不是整段 JSON")
    args = parser.parse_args()

    setup_logging()
    kwargs = {"session_id": args.session_id, "channel_id": args.channel_id, "model": args.model}
    if args.stream:
        async for kind, payload in astream(args.query, **kwargs):
            if kind == "token":
                print(payload, end="", flush=True)
            elif kind == "status":
                label = payload.get("label") if isinstance(payload, dict) else None
                if label:
                    print(f"\n[status] {label}", flush=True)
            elif kind == "done":
                print("\n---")
                response = to_response(cast(AgentState, payload))
                print(json.dumps(response, ensure_ascii=False, indent=2, default=str))
        return 0
    out = await arun(args.query, **kwargs)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
