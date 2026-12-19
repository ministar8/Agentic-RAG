"""工具层的静态数据契约（`TypedDict` / `Literal`，运行时仍是普通字典）。

定义三类结构：
- 路由与工具观测记录：`RouteTrace` / `ToolSuccessRecord` / `ToolErrorRecord` / `ToolTrace`
- 调用预算与记录器别名：`ToolCallBudget` / `TraceRecorder` / `EvidenceRecorder`
- 运行时注入配置：`ToolConfigurable`
"""

# 刻意不启用 from __future__ import annotations：
# TypedDict.__required_keys__ 依赖运行时求值注解。
from typing import Literal, NotRequired, TypedDict

from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import EvidencePack, QueryStatus

# 单轮问答允许调用 rag_search 的最大次数（保持向后兼容）。
MAX_TOOL_CALLS = 2
# 单轮问答允许调用结构化制度工具（catalog / document / compare）的总次数软上限。
MAX_STRUCTURED_TOOL_CALLS = 4

# 业务政策工具名集合（均产出可溯源的 EvidencePack 并接入统一引文校验）。
ToolNodeName = Literal[
    "rag_search",
    "list_policy_catalog",
    "get_policy_document",
    "compare_policy_versions",
]
POLICY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "rag_search",
        "list_policy_catalog",
        "get_policy_document",
        "compare_policy_versions",
    }
)

RouteAction = Literal["policy", "smalltalk", "offtopic"]
RouteSource = Literal["rule", "model", "fallback"]


class RouteTrace(TypedDict):
    """一次意图路由的观测记录。"""

    node: Literal["route"]
    turn: int
    action: RouteAction
    reason: str
    source: RouteSource


class ToolSuccessRecord(TypedDict):
    """一次成功工具调用在补轮次前的观测记录。"""

    node: ToolNodeName
    query: str
    ok: Literal[True]
    query_status: QueryStatus
    n_evidence: int
    sources: list[str]
    top_score: float | None
    elapsed_ms: float


class ToolErrorRecord(TypedDict):
    """一次失败工具调用在补轮次前的观测记录。"""

    node: ToolNodeName
    query: str
    ok: Literal[False]
    error: str
    elapsed_ms: float


class ToolSuccessTrace(ToolSuccessRecord):
    """一次成功工具调用的最终观测记录。"""

    turn: int


class ToolErrorTrace(ToolErrorRecord):
    """一次失败工具调用的最终观测记录。"""

    turn: int


ToolRecord = ToolSuccessRecord | ToolErrorRecord
ToolTrace = RouteTrace | ToolSuccessTrace | ToolErrorTrace
TraceRecorder = list[ToolRecord]
EvidenceRecorder = list[EvidencePack]


class ToolCallBudget(TypedDict):
    """当前轮已发生的工具调用次数；由 agents.run 注入，工具侧递增。"""

    used: int
    structured_used: NotRequired[int]


class ToolConfigurable(TypedDict, total=False):
    """工具从 RunnableConfig.configurable 读取的配置子集。"""

    trace_recorder: TraceRecorder
    retrieval_context: RetrievalContext
    evidence_recorder: EvidenceRecorder
    tool_call_budget: ToolCallBudget
