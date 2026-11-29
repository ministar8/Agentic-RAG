"""工具观测契约；运行时仍是普通字典。"""

# TypedDict 的运行时键集依赖真实注解，不能延迟求值。
from typing import Literal, TypedDict

from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import EvidencePack, QueryStatus

MAX_TOOL_CALLS = 2

RouteAction = Literal["policy_qa", "chitchat", "out_of_scope"]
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

    node: Literal["rag_search"]
    query: str
    ok: Literal[True]
    query_status: QueryStatus
    n_evidence: int
    sources: list[str]
    top_score: float | None
    elapsed_ms: float


class ToolErrorRecord(TypedDict):
    """一次失败工具调用在补轮次前的观测记录。"""

    node: Literal["rag_search"]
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
    """当前轮已发生的检索次数；由 agents.run 注入，工具侧递增。"""

    used: int


class ToolConfigurable(TypedDict, total=False):
    """工具从 RunnableConfig.configurable 读取的配置子集。"""

    trace_recorder: TraceRecorder
    retrieval_context: RetrievalContext
    evidence_recorder: EvidenceRecorder
    tool_call_budget: ToolCallBudget
