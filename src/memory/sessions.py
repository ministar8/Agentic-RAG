"""会话读投影：从 checkpoint 单一真源投影会话列表与历史。

只读，不写状态；**不另建会话索引表**——第二份索引迟早与 checkpoint 漂移。
service 路由消费，前端侧栏渲染。短期会话语义见 `state.history`（3 轮滑窗）；
长期记忆不在本轮（`long_term/` 留空占位）。
"""

from __future__ import annotations

from typing import TypedDict, cast

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.contracts import AgentConfigurable, HistoryItem
from src.agents.messages import last_human_text

# 侧栏默认看到的会话数。它是「最近活跃」视图，不是全量导出。
DEFAULT_SESSION_LIMIT = 50


class SessionProjection(TypedDict):
    """checkpoint 投影出的会话列表字段。"""

    thread_id: str
    last_question: str
    updated_at: str


async def list_sessions(
    cp: BaseCheckpointSaver[str], limit: int | None = DEFAULT_SESSION_LIMIT
) -> list[SessionProjection]:
    """按 thread 去重取最新 checkpoint，投影 {thread_id, last_question, updated_at}。

    `alist(None)` 枚举全部步骤级 checkpoint（每轮多条），按 ts 显式比较取每 thread
    最新，不依赖后端枚举顺序；结果按 updated_at 降序（最近活跃在前）。

    `limit` 只截断**返回**，不减少扫描量：要判断每个 thread 的最新一条，必须扫
    全表。传 None 表示不限。真正的降本需要「先取 thread 列表、再按 thread 取
    尾部」的两段式查询，等会话规模上来再做。
    """
    if limit is not None and limit < 1:
        raise ValueError("limit 必须大于 0，或显式传 None")
    latest: dict[str, tuple[str, SessionProjection]] = {}
    async for tup in cp.alist(None):
        cfg = cast(AgentConfigurable, tup.config.get("configurable") or {})
        thread_id = cfg.get("thread_id")
        if not thread_id:
            continue
        ts = tup.checkpoint.get("ts") or ""
        cv = tup.checkpoint["channel_values"]
        row: SessionProjection = {
            "thread_id": thread_id,
            "last_question": last_human_text(cv.get("messages") or []),
            "updated_at": ts,
        }
        if thread_id not in latest or ts > latest[thread_id][0]:
            latest[thread_id] = (ts, row)
    rows = [row for _, row in sorted(latest.values(), key=lambda item: item[0], reverse=True)]
    return rows if limit is None else rows[:limit]


async def session_history(cp: BaseCheckpointSaver[str], thread_id: str) -> list[HistoryItem]:
    """取该会话最新 state 的 history（3 轮滑窗后的快照）；无会话返回空列表。"""
    configurable: AgentConfigurable = {"thread_id": thread_id}
    tup = await cp.aget_tuple({"configurable": dict(configurable)})
    if tup is None:
        return []
    return list(tup.checkpoint["channel_values"].get("history") or [])
