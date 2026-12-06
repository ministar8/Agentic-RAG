"""Agent 系统提示词装配：从 `src.prompts.templates.POLICY_ANSWER` 注入运行参数。"""

from __future__ import annotations

from src.prompts.templates import POLICY_ANSWER
from src.tools.contracts import MAX_TOOL_CALLS


def answer_system_prompt() -> str:
    """渲染并返回制度问答 Agent 的 system prompt。"""
    return POLICY_ANSWER.render_system(max_tool_calls=MAX_TOOL_CALLS)
