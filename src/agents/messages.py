"""Agent 消息视图：轮次选择、文本读取与当前轮证据投影。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from src.retrieval.contracts import EvidencePack

MODEL_CONTEXT_TURNS = 3
ROUTER_CONTEXT_TURNS = 3
ROUTER_CONTEXT_MAX_CHARS = 2000


def recent_turn_messages(
    messages: Sequence[BaseMessage], n: int = MODEL_CONTEXT_TURNS
) -> list[BaseMessage]:
    """保留最近 n 个用户起始轮次；整轮切片以维持工具消息配对。"""
    if n < 1:
        raise ValueError("轮次窗口必须大于 0")
    starts = [index for index, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if not starts:
        raise ValueError("消息上下文缺少用户轮次边界")
    start = starts[max(0, len(starts) - n)]
    return list(messages[start:])


def current_turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """取最近一条用户消息之后的当前轮消息；没有用户轮次时返回空列表。"""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return list(messages[index + 1 :])
    return []


def recent_dialogue_context(
    messages: Sequence[BaseMessage],
    n: int = ROUTER_CONTEXT_TURNS,
    max_chars: int = ROUTER_CONTEXT_MAX_CHARS,
) -> str:
    """取当前问题之前的最近 n 轮问答文本，供路由承接指代。"""
    if n < 1:
        raise ValueError("轮次窗口必须大于 0")
    starts = [index for index, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if len(starts) < 2:
        return ""
    first = starts[max(0, len(starts) - 1 - n)]
    current = starts[-1]
    lines: list[str] = []
    for message in messages[first:current]:
        if isinstance(message, HumanMessage):
            lines.append(f"用户：{message.text}")
        elif message.type == "ai" and not getattr(message, "tool_calls", None):
            text = message.text if hasattr(message, "text") else str(message.content)
            if text.strip():
                lines.append(f"助手：{text.strip()}")
    return "\n".join(lines)[-max_chars:]


def last_human_text(messages: Sequence[BaseMessage]) -> str:
    """取最近一条用户消息文本。"""
    for message in reversed(messages):
        if message.type == "human":
            return message.text if hasattr(message, "text") else str(message.content)
    return ""


def last_answer_text(messages: Sequence[BaseMessage]) -> str:
    """取最近一条非工具调用的 AI 消息文本，即最终答案。"""
    for message in reversed(messages):
        if message.type != "ai":
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = message.text if hasattr(message, "text") else str(message.content)
        if text.strip():
            return text.strip()
    return ""


def latest_evidence_pack(messages: Sequence[BaseMessage]) -> EvidencePack | None:
    """从当前轮最近一次 rag_search ToolMessage 取累计证据包。"""
    for message in reversed(current_turn_messages(messages)):
        if not isinstance(message, ToolMessage) or message.name != "rag_search":
            continue
        if isinstance(message.artifact, dict):
            return cast(EvidencePack, message.artifact)
    return None
