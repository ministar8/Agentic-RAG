"""图装配：外层路由 + 内层 `create_agent`。

拓扑（模型驱动的部分只有一格）：

```
START → route ─┬─ policy（Token 双水位线去冗余滑窗 + 批量摘要 → create_agent）→ finalize → END
               ├─ smalltalk（固定回复）────────────────────────→ finalize → END
               └─ offtopic（固定拒答）────────────────────→ finalize → END
```

三个刻意的取舍：

1. 子图不挂 checkpointer：外层图已挂，`messages` 由外层全量持久化。policy 包装
   节点只裁剪模型输入，不删除历史；给子图再挂一层会出现两份会话状态。
2. `finalize` 单独成节点：三条分支都要写 `turns` / `status`（及超窗滚动摘要），
   散在分支里迟早不一致。
3. `recursion_limit` 单列：工具循环是模型驱动的，没有业务级上限时框架级上限
   就是唯一刹车。给一个“最多两轮检索 + 一轮收尾”都够用的值，超了直接抛错。
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.tools.agent_tools import rag_search
from src.tools.policy_tools import EXTRA_POLICY_TOOLS

from .answer import AnswerDraft
from .finalize_node import make_finalize_node
from .nodes import offtopic_node, smalltalk_node
from .policy_node import PolicyAgentGraph, answer_system_prompt, make_policy_node
from .route_node import make_route_node
from .schemas import AgentState, Intent

logger = logging.getLogger(__name__)

# 步数预算：route + (工具轮 × 2) + finalize，再留余量。
# 工具调用上限由 tools.contracts.MAX_TOOL_CALLS 控制，这里只提供框架级刹车。
RECURSION_LIMIT = 25

_BRANCHES: tuple[Intent, ...] = ("policy", "smalltalk", "offtopic")

AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_policy_agent(model: BaseChatModel) -> tuple[PolicyAgentGraph, BaseChatModel]:
    """内层：模型自主决定是否检索的 agent，并返回带 nostream 的修复模型。

    `create_agent` 只在 langchain 1.x 提供（`langchain.agents`）。缺失时直接报错，
    不做「自研 ReAct 兜底」——两套循环混用会让「谁调了工具」无法归因。
    policy 模型副本带 `policy_structured` 支持增量流式解析，修复模型带 `nostream`。
    """
    from langchain.agents import create_agent

    base_tags = list(getattr(model, "tags", None) or [])
    policy_tags = [t for t in base_tags if t != "nostream"]
    if "policy_structured" not in policy_tags:
        policy_tags.append("policy_structured")
    policy_model = model.model_copy(update={"tags": policy_tags})
    repair_tags = list(base_tags)
    if "nostream" not in repair_tags:
        repair_tags.append("nostream")
    repair_model = model.model_copy(deep=True, update={"tags": repair_tags})
    policy = create_agent(
        model=policy_model,
        # 传工具对象（StructuredTool），挂着原生异步协程：
        # 含语义/关键词检索 + 结构化目录盘点 + 编号精读 + 版本/制度对比四工具矩阵。
        tools=[rag_search, *EXTRA_POLICY_TOOLS],
        system_prompt=answer_system_prompt(),
        response_format=AnswerDraft,
        checkpointer=False,
    )
    return policy, repair_model


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> AgentGraph:
    """装配外层图。`model` 每次调用可变（渠道/模型走请求参数），故不进缓存。"""
    policy, policy_model = build_policy_agent(model)
    builder = StateGraph(AgentState)
    builder.add_node("route", make_route_node(model))
    builder.add_node("policy", make_policy_node(policy, policy_model))
    builder.add_node("smalltalk", smalltalk_node)
    builder.add_node("offtopic", offtopic_node)
    builder.add_node("finalize", make_finalize_node(model))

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


def _next_branch(state: AgentState) -> Intent:
    """条件边只做翻译：route 节点已经写好 `route` 字段。"""
    name = state.get("route")
    return name if name in _BRANCHES else "policy"
