"""收尾节点：派生终态、trace 与侧栏历史。"""

from __future__ import annotations

import logging
import re
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from src.agents.contracts import AgentConfigurable, HistoryItem
from src.retrieval.contracts import EvidencePack
from src.tools.contracts import (
    RouteAction,
    ToolErrorTrace,
    ToolSuccessTrace,
    ToolTrace,
    TraceRecorder,
)

from .answer import bad_citations
from .messages import (
    current_turn_messages,
    last_answer_text,
    last_human_text,
    latest_evidence_pack,
)
from .nodes import AgentNode
from .schemas import AgentState, Status, merge_turns
from .summarize import maybe_update_summary

logger = logging.getLogger(__name__)

_INSUFFICIENT_RE = re.compile(
    r"(?:知识库|资料|检索结果|现有证据|当前证据|本轮证据)[^。！？\n]{0,60}"
    r"(?:未检索到|没有检索到|未找到|没有找到|未覆盖|没有覆盖|未列示|没有列示|"
    r"不足(?!时|情况下)|不完整|无法支撑|不能支撑)"
    r"|(?:无法|不能)[^。！？\n]{0,12}(?:据以回答|"
    r"(?:确定|确认)[^。！？\n]{0,16}(?:答案|结论|依据|问题|具体(?:材料|流程|要求|标准|时限)))"
    r"|(?:^|[。！？\n])\s*(?:证据|资料)不足(?!时|情况下)"
)


def _admits_insufficient_evidence(answer: str) -> bool:
    """答案是否明确承认证据不足；只做终态标注，不触发检索或改写。"""
    return bool(_INSUFFICIENT_RE.search(answer or ""))


def _record_trace(records: TraceRecorder, turn: int) -> list[ToolTrace]:
    """工具调用记录 → 补上轮次的最终 trace。"""
    out: list[ToolTrace] = []
    for record in records:
        if record["ok"]:
            out.append(
                ToolSuccessTrace(
                    node=record["node"],
                    query=record["query"],
                    ok=True,
                    query_status=record["query_status"],
                    n_evidence=record["n_evidence"],
                    sources=record["sources"],
                    top_score=record["top_score"],
                    elapsed_ms=record["elapsed_ms"],
                    turn=turn,
                )
            )
        else:
            out.append(
                ToolErrorTrace(
                    node=record["node"],
                    query=record["query"],
                    ok=False,
                    error=record["error"],
                    elapsed_ms=record["elapsed_ms"],
                    turn=turn,
                )
            )
    return out


def _derive_status(
    route_name: str, records: TraceRecorder, pack: EvidencePack | None, answer: str
) -> Status:
    """终态判定。顺序即优先级：分支 → 检索 → 证据形态 → 模型是否明确承认证据不足。"""
    if route_name == "smalltalk":
        return "ok"
    if route_name == "offtopic":
        return "offtopic"
    if not answer:
        return "generate_error"
    if not records:
        return "no_retrieval"
    if pack is None:
        return "retrieval_error"
    status = pack.get("query_status")
    if status not in (None, "ok"):
        return "empty_query"
    if not pack.get("evidence"):
        return "no_evidence"
    if bad_citations(answer, len(pack["evidence"])):
        return "citation_invalid"
    if _admits_insufficient_evidence(answer):
        return "insufficient_evidence"
    return "ok"


def finalize_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """算出 status / trace / turns；答案与证据不复制进 state。"""
    turn = int(state.get("turn") or 1)
    configurable = cast(AgentConfigurable, config.get("configurable") or {})
    records: TraceRecorder = list(configurable.get("trace_recorder") or [])
    messages = list(state.get("messages") or [])
    pack = latest_evidence_pack(messages)
    answer = last_answer_text(current_turn_messages(messages))
    route_name = str(state.get("route") or "")
    status = _derive_status(route_name, records, pack, answer)
    sources = list(pack.get("sources") or []) if pack is not None else []
    n_evidence = len(pack.get("evidence") or []) if pack is not None else 0
    trace = list(state.get("trace") or []) + _record_trace(records, turn)
    entry: HistoryItem = {
        "turn": turn,
        "question": last_human_text(messages),
        "answer": answer,
        "sources": sources,
    }
    if route_name in ("policy", "smalltalk", "offtopic"):
        entry["route"] = cast(RouteAction, route_name)
    logger.info(
        "第 %d 轮终态：status=%s 证据=%d 工具调用=%d", turn, status, n_evidence, len(records)
    )
    return {
        "status": status,
        "trace": trace,
        "turns": [entry],
    }


def make_finalize_node(model: BaseChatModel) -> AgentNode:
    """构造异步收尾节点：派生终态并按需增量更新超窗早期轮次的滚动摘要。"""

    async def finalize_with_summary(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        result = finalize_node(state, config)
        all_turns = merge_turns(state.get("turns"), result["turns"])
        existing_summary = str(state.get("summary") or "")
        summarized_turn = int(state.get("summarized_turn") or 0)
        new_summary, new_summarized_turn = await maybe_update_summary(
            all_turns,
            existing_summary=existing_summary,
            summarized_turn=summarized_turn,
            model=model,
            config=config,
        )
        if new_summary != existing_summary or new_summarized_turn != summarized_turn:
            result["summary"] = new_summary
            result["summarized_turn"] = new_summarized_turn
        return result

    return finalize_with_summary
