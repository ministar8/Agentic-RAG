"""会话读投影：从 checkpoint 单一真源投影会话列表与历史。

只读，不写状态；**不另建会话索引表**——第二份索引迟早与 checkpoint 漂移。
service 路由消费，前端侧栏渲染。短期会话语义见 `state.history`（3 轮滑窗，只喂模型）；
`state.turns` 是只追加的全量日志，供 `GET /api/sessions/{id}/messages` 分页。长期记忆不在本轮
（`long_term/` 留空占位）。
"""

from __future__ import annotations

from typing import TypedDict, cast

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from src.agents.contracts import AgentConfigurable, HistoryItem
from src.agents.messages import last_human_text

# 侧栏默认看到的会话数。它是「最近活跃」视图，不是全量导出。
DEFAULT_SESSION_LIMIT = 50

# 单次投影最多看多少条 checkpoint。checkpoint 每轮写多条（步骤级），轮次多的会话会
# 把条数放大；这是兜底上界，防止「会话很少但轮次很多」时退化成全表扫描。
DEFAULT_SCAN_LIMIT = 2000


class SessionProjection(TypedDict):
    """checkpoint 投影出的会话列表字段。"""

    session_id: str
    last_question: str
    updated_at: str


async def list_sessions(
    cp: BaseCheckpointSaver[str],
    limit: int | None = DEFAULT_SESSION_LIMIT,
    *,
    scan_limit: int = DEFAULT_SCAN_LIMIT,
) -> list[SessionProjection]:
    """按会话去重取最新 checkpoint，投影 {session_id, last_question, updated_at}。

    **顺序是契约**：`BaseCheckpointSaver.alist` 按 `checkpoint_id DESC` 枚举（新的在前），
    所以某个会话第一次出现的那条就是它最新的一条。据此可以在收满 `limit` 个会话时
    立即停止——后面出现的会话只会更旧，反正也要被截断。这让侧栏的读开销从「全表」
    降到「约 limit 个会话的步骤数」。

    `scan_limit` 是兜底：会话很少但轮次很多时（比如只有一个会话跑了几百轮），
    `limit` 永远收不满，靠它给扫描条数封顶。截断意味着极冷会话可能不出现在列表里，
    这对「最近活跃」视图是可接受的；要全量导出就显式传更大的值。

    **只看根图 namespace**：子图也会往同一个 `thread_id` 写 checkpoint，它的
    `channel_values` 是子图 state（不含对话），`ts` 还可能比根图更新——一起算的话，
    侧栏副标题会在流式进行中突然变空，更新时间也会和只读根图的详情接口对不上。
    """
    if limit is not None and limit < 1:
        raise ValueError("limit 必须大于 0，或显式传 None")
    if scan_limit < 1:
        raise ValueError("scan_limit 必须大于 0")
    latest: dict[str, tuple[str, SessionProjection]] = {}
    async for tup in cp.alist(None, limit=scan_limit):
        cfg = cast(AgentConfigurable, tup.config.get("configurable") or {})
        if cfg.get("checkpoint_ns"):
            continue  # 子图 checkpoint：不是这一轮对话的终态
        session_id = cfg.get("thread_id")  # LangGraph 的键名；对外的会话 id 就是它
        if not session_id:
            continue
        ts = tup.checkpoint.get("ts") or ""
        cv = tup.checkpoint["channel_values"]
        row: SessionProjection = {
            "session_id": session_id,
            "last_question": last_human_text(cv.get("messages") or []),
            "updated_at": ts,
        }
        if session_id not in latest or ts > latest[session_id][0]:
            latest[session_id] = (ts, row)
        # 收满一页就停：后续会话更旧，不会进入 top-limit
        if limit is not None and len(latest) >= limit:
            break
    rows = [row for _, row in sorted(latest.values(), key=lambda item: item[0], reverse=True)]
    return rows if limit is None else rows[:limit]


class SessionSnapshot(TypedDict):
    """单会话的最新快照：全量轮次 + checkpoint 时间戳。"""

    turns: list[HistoryItem]
    updated_at: str


def snapshot_from_tuple(tup: CheckpointTuple | None) -> SessionSnapshot:
    """把一条 checkpoint tuple 投影成快照；`None` 视为空。

    授权阶段为判断「老会话是否存在」已经读过 tuple，调用方直接复用这份结果，
    不必再读第二次；这里不做任何 IO，纯投影。
    """
    if tup is None:
        return {"turns": [], "updated_at": ""}
    values = tup.checkpoint["channel_values"]
    items = list(values.get("turns") or values.get("history") or [])
    return {
        "turns": sorted(items, key=lambda item: item.get("turn") or 0),
        "updated_at": tup.checkpoint.get("ts") or "",
    }


async def session_snapshot(cp: BaseCheckpointSaver[str], session_id: str) -> SessionSnapshot:
    """取该会话最新 state 的全量轮次与时间戳；没有会话返回空快照。

    时间戳与 `list_sessions` 的投影同口径（`checkpoint["ts"]`）：详情页据此与列表对齐，
    否则老会话会出现「列表里有更新时间、点进去变 null」。

    轮次取 `turns` 通道的全量日志：`history` 只是最近 3 轮的窗口，拿它做分页永远翻不到
    更早的轮次。老 checkpoint 没有 `turns` 通道（该通道是本版新增），退回窗口里那几条
    ——比返回空白有用，且不会假装自己更完整。

    只查一次 `aget_tuple`：轮次与时间来自同一条 checkpoint，分两次查会读到两个版本。
    """
    configurable: AgentConfigurable = {"thread_id": session_id}
    return snapshot_from_tuple(await cp.aget_tuple({"configurable": dict(configurable)}))
