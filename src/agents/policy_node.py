"""policy 节点：裁剪模型上下文、流式推送工具进度，并把新增消息写回外层状态。"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, cast

import anyio
from langchain.agents import AgentState as LangChainAgentState
from langchain.agents.middleware.types import InputAgentState, OutputAgentState
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph.state import CompiledStateGraph

from src.agents.contracts import AgentConfigurable, AgentMeta
from src.prompts.templates import POLICY_ANSWER, prompt_fingerprint
from src.retrieval.chain import PRODUCT_TIER
from src.tools.contracts import MAX_TOOL_CALLS, POLICY_TOOL_NAMES

from .answer import normalize_answer_citations
from .messages import best_evidence_pack, build_policy_context_messages, last_answer_text
from .nodes import AgentNode
from .schemas import AgentState

logger = logging.getLogger(__name__)


def emit_stream_event(event: dict[str, Any]) -> None:
    """向 LangGraph `custom` 流通道推送阶段进度；非流式环境静默跳过。"""
    try:
        writer = get_stream_writer()
        writer(event)
    except Exception:
        return


def answer_system_prompt() -> str:
    """渲染并返回制度问答 Agent 的 system prompt。"""
    return POLICY_ANSWER.render_system(max_tool_calls=MAX_TOOL_CALLS)


_TOOL_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "rag_search": ("retrieving", "正在检索相关制度规程…"),
    "list_policy_catalog": ("catalog", "正在盘点制度目录与效力状态…"),
    "get_policy_document": ("reading", "正在精读指定制度原文…"),
    "compare_policy_versions": ("comparing", "正在比对制度版本与条款差异…"),
}

PolicyAgentGraph = CompiledStateGraph[
    LangChainAgentState[Any], Any, InputAgentState, OutputAgentState[Any]
]


def _extract_retrieval_messages(
    new_messages: list[BaseMessage],
) -> list[AIMessage | ToolMessage]:
    """提取本轮政策工具（`POLICY_TOOL_NAMES`）消息，并裁剪掉未配对的孤立 `tool_call_id`。"""
    matched_tool_ids = {
        message.tool_call_id
        for message in new_messages
        if isinstance(message, ToolMessage)
        and message.name in POLICY_TOOL_NAMES
        and message.tool_call_id
    }
    retrieval_messages: list[AIMessage | ToolMessage] = []
    for message in new_messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            rag_calls = [
                call
                for call in message.tool_calls
                if call.get("name") in POLICY_TOOL_NAMES and call.get("id") in matched_tool_ids
            ]
            if not rag_calls:
                continue
            if len(rag_calls) == len(message.tool_calls):
                retrieval_messages.append(message)
            else:
                extra = dict(message.additional_kwargs)
                extra.pop("tool_calls", None)
                retrieval_messages.append(
                    message.model_copy(update={"tool_calls": rag_calls, "additional_kwargs": extra})
                )
        elif isinstance(message, ToolMessage) and message.name in POLICY_TOOL_NAMES:
            retrieval_messages.append(message)
    return retrieval_messages


def make_policy_node(
    policy: PolicyAgentGraph,
    *,
    model: BaseChatModel | None = None,
) -> AgentNode:
    """裁剪历史输入、驱动内层工具 Agent 直接流式输出答案，并写回轮次控制与模型溯源。"""

    async def policy_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        configurable = cast(AgentConfigurable, config.get("configurable") or {})
        turn = int(state.get("turn") or 0) + 1
        started_at = datetime.now(UTC).isoformat()
        model_name = (
            getattr(model, "model", None) or getattr(model, "model_name", None) or ""
            if model is not None
            else ""
        )
        meta: AgentMeta = {
            "model": str(model_name),
            "channel_id": configurable.get("channel_id") or "",
            "retrieval_tier": PRODUCT_TIER,
            "prompt_sha": prompt_fingerprint(),
            "started_at": started_at,
        }
        window = build_policy_context_messages(
            state.get("messages") or [],
            summary=str(state.get("summary") or ""),
            summarized_turn=int(state.get("summarized_turn") or 0),
            turns=state.get("turns") or [],
        )
        policy_input = cast(InputAgentState, {"messages": window})
        result: dict[str, Any] = {}
        emitted_tool_calls: set[tuple[int | None, str]] = set()
        emitted_thinking = False
        step_count = 0

        if hasattr(policy, "astream"):
            policy_stream = policy.astream(policy_input, config, stream_mode=["messages", "values"])
            try:
                async for mode, payload in policy_stream:
                    if mode == "values":
                        if isinstance(payload, dict):
                            result = payload
                            step_count += 1
                            logger.info(
                                "policy 子图步进：step=%d messages=%d",
                                step_count,
                                len(payload.get("messages") or []),
                            )
                        continue
                    if not isinstance(payload, tuple) or not payload:
                        continue
                    msg = payload[0]
                    if isinstance(msg, ToolMessage) and msg.name in POLICY_TOOL_NAMES:
                        emitted_tool_calls.clear()
                        emitted_thinking = False
                        pack = best_evidence_pack([msg])
                        if pack is not None:
                            ev = pack.get("evidence") or []
                            srcs = pack.get("sources") or []
                            label = f"已命中 {len(srcs)} 份制度（{len(ev)} 条证据），正在生成回答…"
                            emit_stream_event(
                                {
                                    "type": "status",
                                    "stage": "retrieved",
                                    "label": label,
                                    "n_docs": len(srcs),
                                    "n_evidence": len(ev),
                                }
                            )
                    elif isinstance(msg, AIMessageChunk) and getattr(msg, "tool_call_chunks", None):
                        for tc in msg.tool_call_chunks:
                            name = tc.get("name")
                            idx = tc.get("index")
                            if isinstance(name, str) and name in _TOOL_STATUS_LABELS:
                                tool_key = (idx, name)
                                if tool_key not in emitted_tool_calls:
                                    emitted_tool_calls.add(tool_key)
                                    stage_name, stage_label = _TOOL_STATUS_LABELS[name]
                                    emit_stream_event(
                                        {
                                            "type": "status",
                                            "stage": stage_name,
                                            "label": stage_label,
                                        }
                                    )
                    elif isinstance(msg, AIMessageChunk):
                        extra = getattr(msg, "additional_kwargs", None)
                        if isinstance(extra, dict) and extra.get("reasoning"):
                            if not emitted_thinking:
                                emitted_thinking = True
                                emit_stream_event(
                                    {
                                        "type": "status",
                                        "stage": "thinking",
                                        "label": "模型正在深度思考…",
                                    }
                                )
            finally:
                aclose = getattr(policy_stream, "aclose", None)
                if callable(aclose):
                    with anyio.CancelScope(shield=True):
                        await aclose()

        if not result:
            result = cast(dict[str, Any], await policy.ainvoke(policy_input, config))
        result_messages = list(result["messages"])
        new_messages = result_messages[len(window) :]
        retrieval_messages = _extract_retrieval_messages(new_messages)
        evidence_pack = best_evidence_pack(retrieval_messages)
        n_evidence = len(evidence_pack.get("evidence") or []) if evidence_pack is not None else 0
        answer = normalize_answer_citations(last_answer_text(new_messages))

        logger.info(
            "第 %d 轮 policy 答案完成：chars=%d evidence=%d",
            turn,
            len(answer),
            n_evidence,
        )
        out_messages: list[BaseMessage] = list(retrieval_messages)
        if answer:
            out_messages.append(AIMessage(content=answer))
        return {
            "turn": turn,
            "route": "policy",
            "trace": [],
            "meta": meta,
            "messages": out_messages,
        }

    return policy_node
