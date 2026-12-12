"""policy 节点：限制模型上下文轮次，只把新增消息写回外层状态。"""

from __future__ import annotations

import logging
from typing import Any, cast

from langchain.agents import AgentState as LangChainAgentState
from langchain.agents.middleware.types import InputAgentState, OutputAgentState
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from src.prompts.templates import ANSWER_REPAIR, ANSWER_VALIDATION_REPAIR

from .answer import AnswerDraft, AnswerValidationError, render_answer
from .messages import best_evidence_pack, build_policy_context_messages
from .nodes import AgentNode
from .prompt import answer_system_prompt
from .schemas import AgentState

logger = logging.getLogger(__name__)

PolicyAgentGraph = CompiledStateGraph[
    LangChainAgentState[AnswerDraft], Any, InputAgentState, OutputAgentState[AnswerDraft]
]


def _extract_retrieval_messages(
    new_messages: list[BaseMessage],
) -> list[AIMessage | ToolMessage]:
    """提取本轮 `rag_search` 检索消息，并裁剪掉未配对或非检索工具调用。

    当模型在同一条 `AIMessage` 中同时发起 `rag_search` 与其他工具（如结构化输出
    `AnswerDraft`）调用时，直接保留原始 `AIMessage` 会在外层历史中留下无对应
    `ToolMessage` 的孤立 `tool_call_id`，导致后续轮次被 OpenAI 兼容接口拒绝。
    """
    matched_tool_ids = {
        message.tool_call_id
        for message in new_messages
        if isinstance(message, ToolMessage)
        and message.name == "rag_search"
        and message.tool_call_id
    }
    retrieval_messages: list[AIMessage | ToolMessage] = []
    for message in new_messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            rag_calls = [
                call
                for call in message.tool_calls
                if call.get("name") == "rag_search" and call.get("id") in matched_tool_ids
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
        elif isinstance(message, ToolMessage) and message.name == "rag_search":
            retrieval_messages.append(message)
    return retrieval_messages


async def _repair_draft(
    repair_model: BaseChatModel,
    messages: list[BaseMessage],
    config: RunnableConfig,
    instruction: str,
) -> AnswerDraft:
    repair_messages = list(messages)
    if not any(message.type == "system" for message in repair_messages):
        repair_messages.insert(0, SystemMessage(content=answer_system_prompt()))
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
        )
        policy_input = cast(InputAgentState, {"messages": window})
        result = await policy.ainvoke(policy_input, config)
        result_messages = list(result["messages"])
        new_messages = result_messages[len(window) :]
        retrieval_messages = _extract_retrieval_messages(new_messages)
        evidence_pack = best_evidence_pack(retrieval_messages)
        n_evidence = len(evidence_pack.get("evidence") or []) if evidence_pack is not None else 0

        draft = result.get("structured_response")
        if not isinstance(draft, AnswerDraft):
            logger.warning("policy 未返回 AnswerDraft，启用一次无检索结构化修复")
            draft = await _repair_draft(
                repair_model, result_messages, config, ANSWER_REPAIR.render_human()
            )

        try:
            answer = render_answer(draft, n_evidence)
        except AnswerValidationError as exc:
            logger.warning("policy AnswerDraft 校验失败，启用一次无检索结构化修复：%s", exc)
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
