"""共享节点契约与无需模型调用的固定回复节点。"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any, Protocol

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from .schemas import AgentState

SMALLTALK_REPLY = (
    "您好，我是对公账户运营制度问答助手，可以帮您查制度条款、账户类型、办理材料、流程与时限。"
    "请直接描述您要办理的业务。"
)
OFFTOPIC_REPLY = (
    "这个问题超出制度知识库的范围。我只能依据制度文档回答对公账户相关的业务问题；"
    "如需其他领域结论，请咨询对应专业人士。"
)
NON_POLICY_ROUTES: frozenset[str] = frozenset({"smalltalk", "offtopic"})
NON_POLICY_REPLIES: frozenset[str] = frozenset({SMALLTALK_REPLY, OFFTOPIC_REPLY})


class AgentNode(Protocol):
    """带运行配置的 LangGraph 节点契约。"""

    def __call__(
        self, state: AgentState, config: RunnableConfig
    ) -> dict[str, Any] | Awaitable[dict[str, Any]]:
        """执行节点并返回部分状态或异步结果。"""


def smalltalk_node(state: AgentState) -> dict[str, Any]:
    """闲聊固定回复：不调模型、不调检索，成本与延迟都可预期。"""
    return {
        "messages": [AIMessage(content=SMALLTALK_REPLY, additional_kwargs={"route": "smalltalk"})]
    }


def offtopic_node(state: AgentState) -> dict[str, Any]:
    """超范围固定拒答：说明边界与可回答范围，不给专业建议。"""
    return {
        "messages": [AIMessage(content=OFFTOPIC_REPLY, additional_kwargs={"route": "offtopic"})]
    }
