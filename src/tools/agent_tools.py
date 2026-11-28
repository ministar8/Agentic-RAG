"""检索工具：Agent 可见的唯一能力面。

**签名里只有 `query`**。`top_k` / `group_docs` / 分档 / 降权系数全部封在
`retrieval.pipeline.aretrieve()` 的默认值里——它们是**实验条件**，一旦暴露给
模型，模型就会用它调参，450 题的指标立刻不可比。参照项目把 `k` 作为工具参数
让模型传，正是这一类失败（召回量随模型心情变化，且无法复现）。

**只有一个异步入口**：`StructuredTool` 只挂 `coroutine`，检索内部是「HTTP
向量化 + Qdrant 检索 + HTTP 重排」，三段都是网络等待；同步工具在异步图里会被
`ToolNode` 丢进 `run_in_executor`，一个请求白占一个线程。整条链已经是异步的，
同步入口没有调用方，留着只会诱使后来者走回线程池。

观测点在工具内部而不是外部：调用了几次、每次返回什么形态，只有工具自己知道。
记录写进 `config.configurable["trace_recorder"]`（由 `agents.run` 注入），
不进 state——观测对象不该被 checkpointer 固化。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from src.retrieval.pipeline import aretrieve

_DESCRIPTION = """在制度知识库中检索证据块，返回 EvidencePack。

只有当问题涉及制度条款、账户类型、办理材料、流程、时限、审批权限时才调用。
同一轮最多调用两次：第一次用用户原话，第二次只在证据明显不含答案时换更具体的说法。

Args:
    query: 检索查询，用制度里的业务术语表达（如「开立基本存款账户 申请材料」）。

Returns:
    EvidencePack：`evidence`（编号证据，含 rank/doc_id/section/content）、
    `sources`、`query_status`、`stats`。
"""


def _recorder(config: RunnableConfig | None) -> list[dict] | None:
    """取出本次调用的观测列表；未注入时返回 None（CLI 单跑也合法）。"""
    if not config:
        return None
    rec = (config.get("configurable") or {}).get("trace_recorder")
    return rec if isinstance(rec, list) else None


def _record_fail(rec: list[dict] | None, query: str, err: Exception, started: float) -> None:
    """失败也留痕：工具静默失败是「模型答不出」类 bug 最常见的伪装。"""
    if rec is None:
        return
    rec.append(
        {
            "node": "rag_search",
            "query": query,
            "ok": False,
            "error": type(err).__name__,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    )


def _record_ok(rec: list[dict] | None, query: str, pack: dict, started: float) -> None:
    """成功留痕：条数、来源、top 分、耗时，够复盘「这次调用够不够用」。"""
    if rec is None:
        return
    stats = pack.get("stats") or {}
    rec.append(
        {
            "node": "rag_search",
            "query": query,
            "ok": True,
            "query_status": pack.get("query_status"),
            "n_evidence": len(pack.get("evidence") or []),
            "sources": list(pack.get("sources") or []),
            "top_score": stats.get("top_score"),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "pack": pack,
        }
    )


async def apolicy_search(query: str, config: RunnableConfig) -> dict[str, Any]:
    """唯一入口：`agents.run.arun()` / `astream()`（CLI 与 SSE 服务）都用它。

    Args:
        query: 检索查询。
        config: 框架注入的运行配置，携带本次调用的观测记录器；调用方不要自己传。

    Returns:
        EvidencePack。
    """
    started = time.perf_counter()
    rec = _recorder(config)
    try:
        pack = await aretrieve(query)
    except Exception as e:
        _record_fail(rec, query, e, started)
        raise
    _record_ok(rec, query, pack, started)
    return pack


rag_search = StructuredTool.from_function(
    coroutine=apolicy_search,
    name="rag_search",
    description=_DESCRIPTION,
    infer_schema=True,
)
