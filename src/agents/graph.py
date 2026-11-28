"""图装配：外层路由 + 内层 `create_agent`。

拓扑（模型驱动的部分只有一格）：

```
START → route ─┬─ policy_qa（create_agent：模型自主决定调工具）→ finalize → END
               ├─ chitchat（固定回复）────────────────────────→ finalize → END
               └─ out_of_scope（固定拒答）────────────────────→ finalize → END
```

三个刻意的取舍：

1. **子图不挂 checkpointer**：外层图已挂，`messages` 由外层持久化。给子图再挂一层
   会出现两份会话状态（参照项目 `create_agent(checkpointer=True)` 就是这样：重启后
   子图状态与业务库会话不同步）。
2. **`finalize` 单独成节点**：三条分支都要写 history / status，散在分支里迟早不一致。
3. **`recursion_limit` 单列**：工具循环是模型驱动的，没有业务级上限时框架级上限
   就是唯一刹车。给一个「最多两轮检索 + 一轮收尾」都够用的值，超了直接抛错。
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.tools.agent_tools import rag_search

from .nodes import chitchat_node, finalize_node, make_route_node, out_of_scope_node
from .prompt import answer_system_prompt
from .schemas import AgentState

logger = logging.getLogger(__name__)

# 步数预算：route + (工具轮 × 2) + finalize，再留余量。
# 工具轮每轮 2 步（agent 调用 + 工具执行），这里按「最多 3 次工具调用」封顶。
RECURSION_LIMIT = 25

_BRANCHES = ("policy_qa", "chitchat", "out_of_scope")


def build_policy_agent(model: BaseChatModel) -> CompiledStateGraph:
    """内层：模型自主决定是否检索的 agent。

    `create_agent` 只在 langchain 1.x 提供（`langchain.agents`）。缺失时直接报错，
    不做「自研 ReAct 兜底」——两套循环混用会让「谁调了工具」无法归因。
    """
    from langchain.agents import create_agent

    return create_agent(
        model=model,
        # 传工具对象 `rag_search`（StructuredTool），不是裸函数：它挂着异步的
        # `apolicy_search`，由工具节点 `await` 调用，检索的网络等待不占线程。
        tools=[rag_search],
        system_prompt=answer_system_prompt(),
    )


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> CompiledStateGraph:
    """装配外层图。`model` 每次调用可变（渠道/模型走请求参数），故不进缓存。"""
    policy = build_policy_agent(model)
    builder = StateGraph(AgentState)
    builder.add_node("route", make_route_node(model))
    builder.add_node("policy_qa", policy)
    builder.add_node("chitchat", chitchat_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route",
        _next_branch,
        {name: name for name in _BRANCHES},
    )
    for name in _BRANCHES:
        builder.add_edge(name, "finalize")
    builder.add_edge("finalize", END)
    graph = builder.compile(checkpointer=checkpointer)
    logger.info("Agent 图已装配：route → %s → finalize", " / ".join(_BRANCHES))
    return graph


def _next_branch(state: AgentState) -> str:
    """条件边只做翻译：route 节点已经写好 `route` 字段。"""
    name = state.get("route")
    return name if name in _BRANCHES else "policy_qa"
