"""Agent 对外响应契约与状态投影。"""

# NotRequired 的运行时键集依赖真实注解，不能延迟求值。
from typing import Any, Literal, NotRequired, TypedDict, cast

from src.agents.contracts import AgentMeta, ResponseError, ResponseQuery
from src.agents.messages import (
    current_turn_messages,
    last_answer_text,
    last_human_text,
    latest_evidence_pack,
)
from src.agents.schemas import AgentState, Status
from src.retrieval.contracts import EvidenceItem
from src.tools.contracts import POLICY_TOOL_NAMES, RouteSource, RouteTrace, ToolTrace


class Verdict(TypedDict):
    """路由与模型自主调用的归因结论。"""

    mode: Literal["agent"]
    judge: RouteSource
    route: str
    reason: str


class ChatResponse(TypedDict):
    """一次问答对 CLI、SSE 与评测脚本的统一出口。"""

    answer: str
    status: Status
    sources: list[str]
    evidence: list[EvidenceItem]
    query: ResponseQuery
    trace: list[ToolTrace]
    errors: list[ResponseError]
    meta: AgentMeta
    verdict: Verdict
    session_id: NotRequired[str]
    # SSE 的 done 帧总会带上它，和 start 帧、runs 表的主键是同一个值；
    # CLI 的 arun 不落运行记录，所以这里不是必填。
    run_id: NotRequired[str]


def _response_errors(
    state: AgentState, status: Status, trace: list[ToolTrace]
) -> list[ResponseError]:
    """从终态与工具 trace 派生错误明细，按终态精确归因。"""
    if status not in ("retrieval_error", "generate_error", "citation_invalid"):
        return []
    turn = int(state.get("turn") or 0)
    if status == "citation_invalid":
        return [ResponseError(turn=turn, node="finalize", type="CitationOutOfRange")]
    if status == "generate_error":
        return [ResponseError(turn=turn, node="policy", type="EmptyAnswer")]
    errors = [
        ResponseError(
            turn=turn,
            node=str(item.get("node") or "rag_search"),
            type=str(item.get("error") or "ToolError"),
        )
        for item in trace
        if item.get("node") in POLICY_TOOL_NAMES and item.get("ok") is False
    ]
    if errors:
        return errors
    return [ResponseError(turn=turn, node="rag_search", type="RetrievalError")]


def to_response(state: AgentState) -> ChatResponse:
    """一次问答的对外响应；答案与证据从当前轮消息派生，错误从终态与 trace 派生。"""
    messages = list(state.get("messages") or [])
    pack: dict[str, Any] = dict(latest_evidence_pack(messages) or {})
    trace = list(state.get("trace") or [])
    route_trace = cast(
        RouteTrace, next((item for item in reversed(trace) if item.get("node") == "route"), {})
    )
    route = str(state.get("route") or route_trace.get("action") or "")
    meta = dict(state.get("meta") or {})
    if route:
        meta["route"] = route
    if route_trace.get("source") is not None:
        meta["route_source"] = route_trace["source"]
    answer = last_answer_text(current_turn_messages(messages))
    status = state.get("status") or "generate_error"
    if last_human_text(messages) and not answer and status not in ("empty_query", "generate_error"):
        status = "generate_error"
    source = route_trace.get("source")
    judge: RouteSource = (
        source if source in ("rule", "model", "fallback") else ("model" if route else "fallback")
    )
    return {
        "answer": answer,
        "status": status,
        "sources": list(pack.get("sources") or []),
        "evidence": list(pack.get("evidence") or []),
        "query": cast("ResponseQuery", dict(pack.get("query") or {})),
        "trace": trace,
        "errors": _response_errors(state, status, trace),
        "meta": cast("AgentMeta", meta),
        "verdict": {
            "mode": "agent",
            "judge": judge,
            "route": route,
            "reason": route_trace.get("reason", ""),
        },
    }


def empty_response(status: Status = "empty_query") -> ChatResponse:
    """没有跑图就结束的响应。键集与 `to_response` 保持一致。"""
    return {
        "answer": "",
        "status": status,
        "sources": [],
        "evidence": [],
        "query": {},
        "trace": [],
        "errors": [],
        "meta": {},
        "verdict": {"mode": "agent", "judge": "fallback", "route": "", "reason": ""},
    }
