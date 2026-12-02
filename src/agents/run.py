"""执行入口：一次问答 → 事件流（token / done）或最终响应。

**流式过滤规则只有一条**：带 `nostream` 标签的调用（意图路由）不产 token。
policy 最终答案使用 AnswerDraft 结构化输出，rank 校验前不推送 token；校验后以完整
AIMessage 进入 done，避免用户先看到未校验的结构化 JSON 或错误引用。

图按调用现场装配：`channel_id` / `model` 是请求级参数，装配一次约毫秒级，
换来的是「换模型不重建会话状态」——checkpointer 由外部持有，与图实例解耦。

**只有一个异步出口**（`astream` / `arun`）：整条链的 I/O 都是 `await`，
同步版本删掉之后不会再有人把网络等待丢回线程池。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any, Literal, cast

from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.infra.llm import build_chat_model
from src.retrieval.context import RetrievalContext
from src.tools.contracts import TraceRecorder

from .contracts import AgentConfigurable, ChatModelFactory
from .graph import RECURSION_LIMIT, build_graph
from .response import ChatResponse, empty_response, to_response
from .schemas import AgentState

logger = logging.getLogger(__name__)

AgentToken = tuple[Literal["token"], str]
AgentDone = tuple[Literal["done"], dict[str, Any]]
AgentStreamEvent = AgentToken | AgentDone


def _is_router_noise(metadata: dict[str, Any]) -> bool:
    """路由调用不产 token。"""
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
    if session_id:
        # LangGraph 按 configurable["thread_id"] 给 checkpoint 分组，这是框架约定的键名；
        # 业务层统一叫 session_id，只在这一处做映射。
        configurable["thread_id"] = session_id
    if channel_id:
        configurable["channel_id"] = channel_id
    if retrieval_context is not None:
        configurable["retrieval_context"] = retrieval_context
    return {
        "configurable": cast(dict[str, Any], configurable),
        "recursion_limit": RECURSION_LIMIT,
    }


def _answer_piece(payload: tuple[BaseMessage, dict[str, Any]]) -> str:
    """从 `messages` 模式的载荷里取答案增量；不是答案的帧一律返回空串。

    过滤规则只有这一份：`astream` 与 `arun` 都走它，避免两条出口在
    「什么算 token」上分叉——分叉的后果是流式有 token、非流式没有。
    """
    chunk, metadata = payload
    if _is_router_noise(metadata or {}):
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
    """产出 `("token", str)` 与末尾 `("done", AgentState)` 的异步事件流。

    路由与答案共用 `_answer_piece` 的 token 过滤规则；当前 policy 结构化答案在校验前
    不产 token，校验后从 done 返回。模型和工具链均为原生异步路径，不依赖同步回退。
    """
    text = (question or "").strip()
    if not text:
        yield ("done", {"status": "empty_query"})
        return

    factory = model_factory if model_factory is not None else build_chat_model
    chat = factory(channel_id, model)
    recorder: TraceRecorder = []
    graph = build_graph(chat, checkpointer)
    config = _config(session_id, recorder, channel_id, retrieval_context)
    initial: AgentState = {"messages": [HumanMessage(content=text)]}
    stream_modes: list[Literal["messages", "values"]] = ["messages", "values"]
    final: AgentState | None = None

    async for ns, mode, payload in graph.astream(
        initial,
        config,
        stream_mode=stream_modes,
        # 内层 create_agent 是**子图**：不开 subgraphs 时它的 LLM 增量到不了外层，
        # 表现为「SSE 一帧 token 都没有、最后整段答案一次性出现」。
        subgraphs=True,
    ):
        if mode == "values":
            # 子图也会吐 values，但它的 state 只有 messages；只有根命名空间是终态
            if not ns and isinstance(payload, dict):
                final = cast(AgentState, payload)
            continue
        piece = _answer_piece(cast(tuple[BaseMessage, dict[str, Any]], payload))
        if piece:
            yield ("token", piece)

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
    parser.add_argument("--session-id", default=None, help="会话 id，多轮时传")
    parser.add_argument("--stream", action="store_true", help="逐 token 打印，而不是整段 JSON")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    kwargs = {"session_id": args.session_id, "channel_id": args.channel_id, "model": args.model}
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
