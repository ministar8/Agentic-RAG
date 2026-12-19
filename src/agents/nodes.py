"""共享节点契约与历史 checkpoint 兼容常量。"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig

from .schemas import AgentState

# 兼容早期带独立路由节点时落盘的 checkpoint 历史过滤，不再作为运行期节点使用。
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
