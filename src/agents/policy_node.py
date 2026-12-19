"""policy 节点：限制模型上下文轮次，只把新增消息写回外层状态。"""

from __future__ import annotations

import logging
from typing import Any, cast

from langchain.agents import AgentState as LangChainAgentState
from langchain.agents.middleware.types import InputAgentState, OutputAgentState
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from src.prompts.templates import ANSWER_REPAIR, ANSWER_VALIDATION_REPAIR, POLICY_ANSWER
from src.tools.contracts import MAX_TOOL_CALLS, POLICY_TOOL_NAMES

from .answer import AnswerDraft, AnswerValidationError, render_answer
from .messages import best_evidence_pack, build_policy_context_messages
from .nodes import AgentNode
from .schemas import AgentState
from .stream_draft import DraftStreamParser, emit_stream_event

logger = logging.getLogger(__name__)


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
    LangChainAgentState[AnswerDraft], Any, InputAgentState, OutputAgentState[AnswerDraft]
]


def _extract_retrieval_messages(
    new_messages: list[BaseMessage],
) -> list[AIMessage | ToolMessage]:
    """提取本轮政策工具（`POLICY_TOOL_NAMES`）消息，并裁剪掉未配对或非业务工具调用。

    当模型在同一条 `AIMessage` 中同时发起政策工具与其他工具（如结构化输出
    `AnswerDraft`）调用时，直接保留原始 `AIMessage` 会在外层历史中留下无对应
    `ToolMessage` 的孤立 `tool_call_id`，导致后续轮次被 OpenAI 兼容接口拒绝。
    """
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


async def _repair_draft(
    repair_model: BaseChatModel,
    messages: list[BaseMessage],
    config: RunnableConfig,
    instruction: str,
) -> AnswerDraft:
    sys_prompt = answer_system_prompt()
    repair_messages = list(messages)
    if not any(
        message.type == "system" and getattr(message, "content", None) == sys_prompt
        for message in repair_messages
    ):
        repair_messages.insert(0, SystemMessage(content=sys_prompt))
    draft = await repair_model.with_structured_output(AnswerDraft).ainvoke(
        [*repair_messages, HumanMessage(content=instruction)], config
    )
    if not isinstance(draft, AnswerDraft):
        raise AnswerValidationError("policy 结构化修复未返回 AnswerDraft")
    return draft


def make_policy_node(policy: PolicyAgentGraph, repair_model: BaseChatModel) -> AgentNode:
    """限制模型上下文轮次，同时把完整对话留在外层 state。"""

    async def policy_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        window = build_policy_context_messages(
            state.get("messages") or [],
            summary=str(state.get("summary") or ""),
            summarized_turn=int(state.get("summarized_turn") or 0),
            turns=state.get("turns") or [],
        )
        policy_input = cast(InputAgentState, {"messages": window})
        result: dict[str, Any] = {}
        live_n_evidence = 0
        draft_parser: DraftStreamParser | None = None
        content_parser: DraftStreamParser | None = None
        draft_call_index: int | None = None
        emitted_tool_calls: set[tuple[int | None, str]] = set()
        emitted_generating = False

        if hasattr(policy, "astream"):
            async for mode, payload in policy.astream(
                policy_input, config, stream_mode=["messages", "values"]
            ):
                if mode == "values":
                    if isinstance(payload, dict):
                        result = payload
                    continue
                if not isinstance(payload, tuple) or not payload:
                    continue
                msg = payload[0]
                if isinstance(msg, ToolMessage) and msg.name in POLICY_TOOL_NAMES:
                    # 收到新工具结果代表下一轮生成开始，清空旧解析器以免沿用过期 live_n_evidence
                    content_parser = None
                    draft_parser = None
                    draft_call_index = None
                    emitted_tool_calls.clear()
                    pack = best_evidence_pack([msg])
                    if pack is not None:
                        ev = pack.get("evidence") or []
                        srcs = pack.get("sources") or []
                        if len(ev) > live_n_evidence:
                            live_n_evidence = len(ev)
                        emit_stream_event(
                            {
                                "type": "status",
                                "stage": "retrieved",
                                "label": (
                                    f"已命中 {len(srcs)} 份制度（{len(ev)} 条证据），正在生成回答…"
                                ),
                                "n_docs": len(srcs),
                                "n_evidence": len(ev),
                            }
                        )
                        emitted_generating = True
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
                                    {"type": "status", "stage": stage_name, "label": stage_label}
                                )
                        if name == "AnswerDraft" and (
                            draft_parser is None or idx != draft_call_index
                        ):
                            draft_call_index = idx
                            draft_parser = DraftStreamParser(n_evidence=live_n_evidence)
                            if not emitted_generating:
                                emit_stream_event(
                                    {
                                        "type": "status",
                                        "stage": "generating",
                                        "label": "正在整理结论与核验引文…",
                                    }
                                )
                                emitted_generating = True
                        if draft_parser is not None and (
                            name == "AnswerDraft" or (idx is not None and idx == draft_call_index)
                        ):
                            args_piece = tc.get("args")
                            if isinstance(args_piece, str) and args_piece:
                                delta = draft_parser.feed(args_piece)
                                if delta:
                                    emit_stream_event({"type": "token", "text": delta})
                elif isinstance(msg, AIMessageChunk):
                    text_piece = getattr(msg, "text", "") or ""
                    if text_piece:
                        if content_parser is None:
                            content_parser = DraftStreamParser(n_evidence=live_n_evidence)
                        delta = content_parser.feed(text_piece)
                        if delta:
                            emit_stream_event({"type": "token", "text": delta})

        if not result:
            result = cast(dict[str, Any], await policy.ainvoke(policy_input, config))
        result_messages = list(result["messages"])
        new_messages = result_messages[len(window) :]
        retrieval_messages = _extract_retrieval_messages(new_messages)
        evidence_pack = best_evidence_pack(retrieval_messages)
        n_evidence = len(evidence_pack.get("evidence") or []) if evidence_pack is not None else 0

        draft = result.get("structured_response")
        if not isinstance(draft, AnswerDraft):
            logger.warning("policy 未返回 AnswerDraft，启用一次无检索结构化修复")
            emit_stream_event(
                {"type": "status", "stage": "repairing", "label": "正在复核引文准确性…"}
            )
            draft = await _repair_draft(
                repair_model, result_messages, config, ANSWER_REPAIR.render_human()
            )

        try:
            answer = render_answer(draft, n_evidence)
        except AnswerValidationError as exc:
            logger.warning("policy AnswerDraft 校验失败，启用一次无检索结构化修复：%s", exc)
            emit_stream_event(
                {"type": "status", "stage": "repairing", "label": "正在复核引文准确性…"}
            )
            valid_range = f"1..{n_evidence}" if n_evidence else "空集"
            instruction = ANSWER_VALIDATION_REPAIR.render_human(
                error=str(exc), valid_range=valid_range
            )
            draft = await _repair_draft(repair_model, result_messages, config, instruction)
            answer = render_answer(draft, n_evidence)
        logger.info(
            "policy 结构化答案完成：claims=%d evidence=%d",
            len(draft.claims),
            n_evidence,
        )
        return {"messages": [*retrieval_messages, AIMessage(content=answer)]}

    return policy_node
