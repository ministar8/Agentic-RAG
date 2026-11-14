"""retrieve：显式调用 `rag_search`。

检索次数只在这里 +1，是「调了几次」的唯一事实来源。检索层抛错时**不重试**
——基础设施故障不是查询问题，重试只会把错误记成「改写没起作用」。

**只写 `pack`**：`evidence` / `sources` 都是 pack 的投影，出口处现取。存副本
必然与 pack 分叉（某一轮 pack 被覆盖了、副本没跟上），这是 state 设计的硬规则。

**失败用 `pack=None` 表达，不写 `status`**：status 是终态标签，只由 generate 写；
assess 靠 `pack is None` 区分「没拿到包」与「拿到空包」——后者是空证据，含义不同。
"""

from __future__ import annotations

import time

from src.tools.rag_search import rag_search
from src.workflow.nodes._common import entry
from src.workflow.state import GraphState


def retrieve(state: GraphState) -> dict:
    """显式调用 rag_search 取证据包；检索次数只在这里自增，故障不重试。

    `group_docs` 由 assess 在扩覆盖时抬升（`decision="expand"`），本节点只透传：
    None 表示跟随产品默认，其余值原样交给 `rag_search`。这一条让「判据发现证据
    不足 → 同一份候选多取几份文档」成为一次真实检索，仍满足
    「一次工具调用 = 一次 attempt」的计数契约。
    """
    t0 = time.perf_counter()
    q = state.get("query", "")
    attempts = int(state.get("attempts") or 0) + 1
    turn = int(state.get("turn") or 0)
    group_docs = state.get("group_docs")
    args: dict = {"query": q}
    if group_docs is not None:
        args["group_docs"] = int(group_docs)

    try:
        pack = rag_search.invoke(args)
    except Exception as e:  # noqa: BLE001 - 检索层异常统一收口成状态，供上层路由
        return {
            "attempts": attempts,
            "pack": None,
            "errors": [
                {
                    "turn": turn,
                    "node": "retrieve",
                    "attempt": attempts,
                    "type": type(e).__name__,
                    "message": str(e)[:300],
                }
            ],
            "trace": [
                entry(
                    state,
                    "retrieve",
                    "call_tool",
                    f"检索失败：{type(e).__name__}（不重试、不生成）",
                    t0,
                    query=q,
                    group_docs=group_docs,
                    error=str(e)[:300],
                )
            ],
        }

    evidence = list(pack.get("evidence") or [])
    sources = list(pack.get("sources") or [])
    return {
        "attempts": attempts,
        "pack": pack,
        "trace": [
            entry(
                state,
                "retrieve",
                "call_tool",
                f"第 {attempts} 次检索：{len(evidence)} 块 / {len(sources)} 份文档",
                t0,
                query=q,
                group_docs=group_docs,
                query_status=pack.get("query_status"),
                top_score=(pack.get("stats") or {}).get("top_score"),
            )
        ],
    }
