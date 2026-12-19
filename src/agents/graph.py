"""图装配：极简单循环 Agent（`policy`）+ 统一收尾（`finalize`）。

拓扑：

```
START → policy（Token 双水位线去冗余滑窗 + 批量摘要 → create_agent）→ finalize → END
```

核心取舍：

1. 不设独立 LLM 意图路由节点：寒暄回应、域外拒答与业务检索均由主 Agent 在单循环内自主决策；
2. 最终回答直接流式输出自然 Markdown + `[n]` 内联引用，不强绑 JSON 表单工具：首字延迟低、
   表达自由度高，同时由 `finalize_node` 用零耗时正则 `bad_citations()` 守住引用合法性底线；
3. 工具入参保持强结构化（Pydantic），子图不挂 checkpointer，外层 `recursion_limit` 作为硬刹车。
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.tools.agent_tools import rag_search
from src.tools.policy_tools import EXTRA_POLICY_TOOLS

from .finalize_node import make_finalize_node
from .policy_node import PolicyAgentGraph, answer_system_prompt, make_policy_node
from .schemas import AgentState

logger = logging.getLogger(__name__)

# 步数预算：外层 2 步 + 内层至多 4 轮工具（8 步）+ 收尾，防止异常模型无限循环。
# 工具调用上限由 tools.contracts.MAX_TOOL_CALLS 控制，这里提供框架级硬刹车。
RECURSION_LIMIT = 14

AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_policy_agent(model: BaseChatModel) -> PolicyAgentGraph:
    """内层：模型自主决定是否调用政策工具并直接流式输出 Markdown 答案的 Agent。"""
    from langchain.agents import create_agent

    base_tags = [t for t in (getattr(model, "tags", None) or []) if t != "nostream"]
    policy_model = model.model_copy(update={"tags": base_tags})
    return create_agent(
        model=policy_model,
        tools=[rag_search, *EXTRA_POLICY_TOOLS],
        system_prompt=answer_system_prompt(),
        checkpointer=False,
    )


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> AgentGraph:
    """装配外层图。`model` 每次调用可变（渠道/模型走请求参数），故不进缓存。"""
    policy = build_policy_agent(model)
    builder = StateGraph(AgentState)
    builder.add_node("policy", make_policy_node(policy, model=model))
    builder.add_node("finalize", make_finalize_node(model))

    builder.add_edge(START, "policy")
    builder.add_edge("policy", "finalize")
    builder.add_edge("finalize", END)
    graph = builder.compile(checkpointer=checkpointer)
    logger.info("Agent 图已装配：policy → finalize")
    return graph
