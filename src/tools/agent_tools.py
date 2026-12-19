"""制度混合检索工具（`rag_search`）：与结构化制度工具组成 Agent 四工具矩阵。

设计要点：
- 参数面仅暴露 `query`，检索档位、降权与分组参数全部收口在 `retrieval.chain.aretrieve()`；
- 仅提供异步入口（`StructuredTool.coroutine`），避免在异步编排图中退回线程池执行；
- 观测记录、累计证据与调用预算经 `RunnableConfig.configurable` 注入，不写入 checkpointer state；
- 同一轮多次检索按 `chunk_id` 去重并接续分配 `rank`，`artifact` 始终持有累计 `EvidencePack`，
  调用次数受 `MAX_TOOL_CALLS` 硬限制。
"""

from __future__ import annotations

import time
from typing import cast

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.retrieval.chain import aretrieve
from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import EvidenceItem, EvidencePack
from src.tools.contracts import (
    MAX_TOOL_CALLS,
    EvidenceRecorder,
    ToolCallBudget,
    ToolConfigurable,
    ToolErrorRecord,
    ToolSuccessRecord,
    TraceRecorder,
)

# 在线 Agent 检索默认展开 Top 2 文档且仅保留命中块及相邻上下文（多意图自动放宽），
# 避免 4 份全文倾倒稀释模型注意力；450 题离线基线仍走 retrieval.chain 默认参数。
AGENT_GROUP_DOCS = 2


class ToolCallLimitError(RuntimeError):
    """当前轮检索次数已达上限。"""


class RagSearchInput(BaseModel):
    """模型可见的检索参数。"""

    query: str = Field(description="用制度业务术语表达的检索查询")


_DESCRIPTION = f"""在制度知识库中检索证据块，返回编号证据文本。

只有当问题涉及制度条款、账户类型、办理材料、流程、时限、审批权限时才调用。
同一轮最多调用 {MAX_TOOL_CALLS} 次：查询必须保留问题中全部显式地域、账户类型和业务动作；
多地比较首次查询就要覆盖所有地域，不得只写一个地域或替换账户类型。
第二次只在证据明显不含答案时补查仍缺失的地域或文档。

Args:
    query: 检索查询，用制度里的业务术语表达（如「开立基本存款账户 申请材料」）。

Returns:
    编号证据文本；首行给出 `query_status`，每条证据包含 `rank`、`doc_id`、
    `doc_title`、`section`、`version`、`status` 与正文。
"""


def _configurable(config: RunnableConfig | None) -> ToolConfigurable:
    """提取运行配置中的 `configurable` 字段；未注入时返回空字典。"""
    if not config:
        return {}
    return cast(ToolConfigurable, config.get("configurable") or {})


def _recorder(config: RunnableConfig | None) -> TraceRecorder | None:
    """取出本次调用的观测列表；未注入时返回 None（CLI 单跑也合法）。"""
    rec = _configurable(config).get("trace_recorder")
    return rec if isinstance(rec, list) else None


def _retrieval_context(config: RunnableConfig | None) -> RetrievalContext | None:
    """取出本次调用注入的检索上下文。"""
    context = _configurable(config).get("retrieval_context")
    return context if isinstance(context, RetrievalContext) else None


def _evidence_recorder(config: RunnableConfig | None) -> EvidenceRecorder | None:
    """取出本轮累计证据列表；未注入时退回单次调用语义。"""
    recorder = _configurable(config).get("evidence_recorder")
    return recorder if isinstance(recorder, list) else None


def _tool_call_budget(config: RunnableConfig | None) -> ToolCallBudget | None:
    """取出本轮检索预算。"""
    budget = _configurable(config).get("tool_call_budget")
    return budget if isinstance(budget, dict) else None


def _record_fail(rec: TraceRecorder | None, query: str, err: Exception, started: float) -> None:
    """将工具调用失败写入观测记录，避免异常被静默吞掉。"""
    if rec is None:
        return
    rec.append(
        ToolErrorRecord(
            node="rag_search",
            query=query,
            ok=False,
            error=type(err).__name__,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    )


def _record_ok(rec: TraceRecorder | None, query: str, pack: EvidencePack, started: float) -> None:
    """将成功检索的条数、来源、最高分与耗时写入观测记录。"""
    if rec is None:
        return
    stats = pack.get("stats") or {}
    rec.append(
        ToolSuccessRecord(
            node="rag_search",
            query=query,
            ok=True,
            query_status=pack["query_status"],
            n_evidence=len(pack.get("evidence") or []),
            sources=list(pack.get("sources") or []),
            top_score=stats.get("top_score"),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    )


def render_evidence_items(evidence: list[EvidenceItem]) -> str:
    """按证据条目的 `rank` 渲染编号文本，供工具输出与评测共用。

    Args:
        evidence: 待渲染的证据条目列表。

    Returns:
        拼接后的多行编号文本；列表为空时返回 `"（无）"`。
    """
    if not evidence:
        return "（无）"
    lines: list[str] = []
    for item in evidence:
        fields = [
            f"doc_id={item.get('doc_id', '')}",
            f"doc_title={item.get('doc_title', '')}",
            f"section={item.get('section', '')}",
            f"version={item.get('version', '')}",
            f"status={item.get('status', '')}",
        ]
        page = item.get("page_start")
        if page is not None:
            fields.append(f"page={page}")
        lines.append(f"[{item.get('rank', '?')}] " + " | ".join(fields))
        lines.append(str(item.get("content") or "").strip())
    return "\n".join(lines)


def render_evidence(pack: EvidencePack) -> str:
    """将证据包渲染为模型可读文本（检索统计与快照仅保留在 artifact 中）。

    Args:
        pack: 检索产出的证据包。

    Returns:
        以 `query_status=...` 开头、附带编号证据或未命中提示的文本。
    """
    status = pack.get("query_status") or "empty_query"
    evidence = pack.get("evidence") or []
    if status != "ok" or not evidence:
        return f"query_status={status}\n知识库中未检索到相关依据。"
    body = f"query_status={status}\nevidence:\n{render_evidence_items(evidence)}"
    stats = pack.get("stats") or {}
    other_docs = stats.get("other_candidate_docs")
    if isinstance(other_docs, list) and other_docs:
        hint = "、".join(str(item) for item in other_docs if item)
        if hint:
            body += f"\n\n其他相关制度（按需可用 get_policy_document 精读）：{hint}"
    return body


def _unique_evidence(packs: EvidenceRecorder) -> list[EvidenceItem]:
    """按 chunk_id 保留首次出现的证据，稳定跨检索去重。"""
    seen: set[str] = set()
    out: list[EvidenceItem] = []
    for pack in packs:
        for item in pack.get("evidence") or []:
            cid = item["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            out.append(item)
    return out


def _copy_with_rank(item: EvidenceItem, rank: int) -> EvidenceItem:
    """复制证据并重编 `rank`，同时隔离可变 `hit_by` 列表引用。"""
    copied = dict(item)
    copied["rank"] = rank
    if "hit_by" in item:
        copied["hit_by"] = list(item["hit_by"])
    return cast(EvidenceItem, copied)


def _new_unique_pack(pack: EvidencePack, existing: list[EvidenceItem]) -> EvidencePack:
    """只保留尚未出现过的块，并接在已有证据之后分配 rank。"""
    seen = {item["chunk_id"] for item in existing}
    new: list[EvidenceItem] = []
    for item in pack.get("evidence") or []:
        cid = item["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        new.append(_copy_with_rank(item, len(existing) + len(new) + 1))
    return cast(EvidencePack, {**pack, "evidence": new})


def merge_evidence_packs(packs: EvidenceRecorder) -> EvidencePack:
    """合并本轮多次检索的证据包，按 `chunk_id` 去重并重编连续 `rank`。

    Args:
        packs: 本轮已记录的非空证据包列表（按调用顺序排列）。

    Returns:
        以最新证据包元信息为基底、汇总全部去重证据与来源的累计 `EvidencePack`。

    Raises:
        ValueError: `packs` 为空列表。
    """
    if not packs:
        raise ValueError("packs 不能为空")
    latest = packs[-1]
    unique = _unique_evidence(packs)
    evidence = [_copy_with_rank(item, index) for index, item in enumerate(unique, start=1)]
    sources = list(
        dict.fromkeys(
            source
            for pack in packs
            if pack.get("evidence")
            for source in (
                pack.get("sources") or [item["doc_id"] for item in pack.get("evidence") or []]
            )
        )
    )
    status = "ok" if evidence else latest["query_status"]
    scores = [item["score"] for item in evidence if "score" in item]
    top_score = max(scores) if scores else None
    stats = {**(latest.get("stats") or {}), "n_evidence": len(evidence), "top_score": top_score}
    return cast(
        EvidencePack,
        {
            **latest,
            "query_status": status,
            "evidence": evidence,
            "sources": sources,
            "stats": stats,
        },
    )


async def apolicy_search(query: str, config: RunnableConfig) -> tuple[str, EvidencePack | None]:
    """异步执行制度检索工具，返回模型可读文本与累计 `EvidencePack` artifact。

    Args:
        query: 制度检索查询。
        config: 框架注入的运行配置，通过 `configurable` 传递观测器、上下文与调用预算。

    Returns:
        `(rendered_text, cumulative_pack)` 二元组；多轮检索间证据 `rank` 连续递增。
        超额且尚无已完成证据时（如单步并发超过预算上限），记录 `ToolCallLimitError`
        并返回软提示与 `None` artifact，避免未捕获异常中断同批次在途检索。
    """
    started = time.perf_counter()
    rec = _recorder(config)
    evidence_recorder = _evidence_recorder(config)
    budget = _tool_call_budget(config)
    used = budget.get("used", 0) if budget is not None else 0
    if budget is not None and used >= MAX_TOOL_CALLS:
        err = ToolCallLimitError(f"同一轮最多检索 {MAX_TOOL_CALLS} 次")
        _record_fail(rec, query, err, started)
        if evidence_recorder:
            cumulative = merge_evidence_packs(evidence_recorder)
            return (
                f"query_status={cumulative['query_status']}\n"
                "同一轮检索次数已达上限，请基于已有证据回答。",
                cumulative,
            )
        return (
            "同一轮检索次数已达上限，请基于本轮其他检索返回的结果回答。",
            None,
        )
    if budget is not None:
        budget["used"] = used + 1
    try:
        pack = await aretrieve(
            query,
            group_docs=AGENT_GROUP_DOCS,
            include_other_chunks=False,
            context=_retrieval_context(config),
        )
    except Exception as e:
        _record_fail(rec, query, e, started)
        raise
    _record_ok(rec, query, pack, started)
    if evidence_recorder is None:
        return render_evidence(pack), pack
    existing = _unique_evidence(evidence_recorder)
    numbered = _new_unique_pack(pack, existing)
    evidence_recorder.append(numbered)
    cumulative = merge_evidence_packs(evidence_recorder)
    if pack.get("evidence") and not numbered["evidence"]:
        return (
            f"query_status={numbered['query_status']}\n"
            "本轮检索未返回新增证据，请使用已有证据回答。",
            cumulative,
        )
    return render_evidence(numbered), cumulative


rag_search = StructuredTool.from_function(
    coroutine=apolicy_search,
    name="rag_search",
    description=_DESCRIPTION,
    args_schema=RagSearchInput,
    response_format="content_and_artifact",
)
