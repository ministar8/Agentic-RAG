"""检索工具：Agent 可见的唯一能力面。

**签名里只有 `query`**。`top_k` / `group_docs` / 分档 / 降权系数全部封在
`retrieval.chain.aretrieve()` 的默认值里——它们是**实验条件**，一旦暴露给
模型，模型就会用它调参，450 题的指标立刻不可比。参照项目把 `k` 作为工具参数
让模型传，正是这一类失败（召回量随模型心情变化，且无法复现）。

**只有一个异步入口**：`StructuredTool` 只挂 `coroutine`，检索内部是「HTTP
向量化 + Qdrant 检索 + HTTP 重排」，三段都是网络等待；同步工具在异步图里会被
`ToolNode` 丢进 `run_in_executor`，一个请求白占一个线程。整条链已经是异步的，
同步入口没有调用方，留着只会诱使后来者走回线程池。

观测点在工具内部而不是外部：调用了几次、每次返回什么形态，只有工具自己知道。
记录写进 `config.configurable["trace_recorder"]`（由 `agents.run` 注入），
不进 state——观测对象不该被 checkpointer 固化。

同一轮的多次检索共享 `evidence_recorder`：按 chunk_id 去重后，新证据接续分配 rank；
ToolMessage artifact 保存累计证据包，`tool_call_budget` 将调用次数硬限制为 `MAX_TOOL_CALLS`。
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


def _recorder(config: RunnableConfig | None) -> TraceRecorder | None:
    """取出本次调用的观测列表；未注入时返回 None（CLI 单跑也合法）。"""
    if not config:
        return None
    configurable = cast(ToolConfigurable, config.get("configurable") or {})
    rec = configurable.get("trace_recorder")
    return rec if isinstance(rec, list) else None


def _retrieval_context(config: RunnableConfig | None) -> RetrievalContext | None:
    """取出本次调用注入的检索上下文。"""
    if not config:
        return None
    configurable = cast(ToolConfigurable, config.get("configurable") or {})
    context = configurable.get("retrieval_context")
    return context if isinstance(context, RetrievalContext) else None


def _evidence_recorder(config: RunnableConfig | None) -> EvidenceRecorder | None:
    """取出本轮累计证据列表；未注入时退回单次调用语义。"""
    if not config:
        return None
    configurable = cast(ToolConfigurable, config.get("configurable") or {})
    recorder = configurable.get("evidence_recorder")
    return recorder if isinstance(recorder, list) else None


def _tool_call_budget(config: RunnableConfig | None) -> ToolCallBudget | None:
    """取出本轮检索预算。"""
    if not config:
        return None
    configurable = cast(ToolConfigurable, config.get("configurable") or {})
    budget = configurable.get("tool_call_budget")
    return budget if isinstance(budget, dict) else None


def _record_fail(rec: TraceRecorder | None, query: str, err: Exception, started: float) -> None:
    """失败也留痕：工具静默失败是「模型答不出」类 bug 最常见的伪装。"""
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
    """成功留痕：条数、来源、top 分、耗时，够复盘「这次调用够不够用」。"""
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
    """按证据自身 rank 渲染编号条目，供生产工具与评测共用。"""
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
    """渲染模型可见证据；检索统计与阶段 trace 只留在 artifact。"""
    status = pack.get("query_status") or "empty_query"
    evidence = pack.get("evidence") or []
    if status != "ok" or not evidence:
        return f"query_status={status}\n知识库中未检索到相关依据。"
    return f"query_status={status}\nevidence:\n{render_evidence_items(evidence)}"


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


def _new_unique_pack(pack: EvidencePack, existing: list[EvidenceItem]) -> EvidencePack:
    """只保留尚未出现过的块，并接在已有证据之后分配 rank。"""
    seen = {item["chunk_id"] for item in existing}
    new: list[EvidenceItem] = []
    for item in pack.get("evidence") or []:
        cid = item["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        new.append(cast(EvidenceItem, {**item, "rank": len(existing) + len(new) + 1}))
    return cast(EvidencePack, {**pack, "evidence": new})


def merge_evidence_packs(packs: EvidenceRecorder) -> EvidencePack:
    """合并本轮证据；按 chunk_id 去重并重新生成稳定连续 rank。"""
    latest = packs[-1]
    unique = _unique_evidence(packs)
    evidence = [
        cast(EvidenceItem, {**item, "rank": index}) for index, item in enumerate(unique, start=1)
    ]
    sources = list(dict.fromkeys(source for pack in packs for source in pack.get("sources") or []))
    status = "ok" if evidence else latest["query_status"]
    stats = {**(latest.get("stats") or {}), "n_evidence": len(evidence)}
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


async def apolicy_search(query: str, config: RunnableConfig) -> tuple[str, EvidencePack]:
    """唯一入口：`agents.run.arun()` / `astream()`（CLI 与 SSE 服务）都用它。

    Args:
        query: 检索查询。
        config: 框架注入的运行配置，携带本次调用的观测记录器；调用方不要自己传。

    Returns:
        模型可见证据文本与累计 EvidencePack artifact；编号在本次问答的多轮检索间连续。
    """
    started = time.perf_counter()
    rec = _recorder(config)
    evidence_recorder = _evidence_recorder(config)
    budget = _tool_call_budget(config)
    if budget is not None and budget["used"] >= MAX_TOOL_CALLS:
        err = ToolCallLimitError(f"同一轮最多检索 {MAX_TOOL_CALLS} 次")
        _record_fail(rec, query, err, started)
        if evidence_recorder:
            cumulative = merge_evidence_packs(evidence_recorder)
            return (
                f"query_status={cumulative['query_status']}\n"
                "同一轮检索次数已达上限，请基于已有证据回答。",
                cumulative,
            )
        raise err
    if budget is not None:
        budget["used"] += 1
    try:
        pack = await aretrieve(query, context=_retrieval_context(config))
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
