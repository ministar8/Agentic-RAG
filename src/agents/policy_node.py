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

from .answer import AnswerDraft, AnswerValidationError, render_answer
from .messages import recent_turn_messages
from .nodes import AgentNode
from .prompt import answer_system_prompt
from .schemas import AgentState

logger = logging.getLogger(__name__)

PolicyAgentGraph = CompiledStateGraph[
    LangChainAgentState[AnswerDraft], Any, InputAgentState, OutputAgentState[AnswerDraft]
]

_ANSWER_REPAIR_PROMPT = (
    "上一轮未返回 AnswerDraft。请仅根据以上对话与已有检索证据，立即输出 AnswerDraft；"
    "不得新增事实或重新检索，证据未覆盖的材料、流程等内容必须明确说明未检索到。"
)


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
        window = recent_turn_messages(state.get("messages") or [])
        policy_input = cast(InputAgentState, {"messages": window})
        result = await policy.ainvoke(policy_input, config)
        draft = result.get("structured_response")
        repaired = False
        if not isinstance(draft, AnswerDraft):
            logger.warning("policy 未返回 AnswerDraft，启用一次无检索结构化修复")
            draft = await _repair_draft(
                repair_model, list(result["messages"]), config, _ANSWER_REPAIR_PROMPT
            )
            repaired = True

        new_messages = list(result["messages"])[len(window) :]
        retrieval_messages: list[AIMessage | ToolMessage] = []
        n_evidence = 0
        for message in new_messages:
            if isinstance(message, AIMessage) and any(
                call.get("name") == "rag_search" for call in message.tool_calls
            ):
                retrieval_messages.append(message)
            elif isinstance(message, ToolMessage) and message.name == "rag_search":
                retrieval_messages.append(message)
                if isinstance(message.artifact, dict):
                    n_evidence = len(message.artifact.get("evidence") or [])
        try:
            answer = render_answer(draft, n_evidence)
        except AnswerValidationError as exc:
            if repaired:
                raise
            logger.warning("policy AnswerDraft 校验失败，启用一次无检索结构化修复：%s", exc)
            valid_range = f"1..{n_evidence}" if n_evidence else "空集"
            instruction = (
                f"上一轮 AnswerDraft 校验失败：{exc}。请仅修正 claim 与 evidence_ranks，"
                f"合法 rank 范围为 {valid_range}；不得新增事实或重新检索。"
            )
            draft = await _repair_draft(repair_model, list(result["messages"]), config, instruction)
            answer = render_answer(draft, n_evidence)
        logger.info(
            "policy 结构化答案完成：claims=%d evidence=%d",
            len(draft.claims),
            n_evidence,
        )
        return {"messages": [*retrieval_messages, AIMessage(content=answer)]}

    return policy_node
