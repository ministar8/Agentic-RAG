"""会话读投影：从 checkpoint 单一真源投影会话列表与单会话历史。

只读不写状态，不另建独立索引表，避免与 checkpoint 漂移。
`state.history` 保存最近 3 轮摘要（服务旧快照兜底与侧栏），`state.turns` 保存
全量轮次记录（供历史分页接口消费）；长期记忆模块见 `long_term/` 占位包。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict, cast

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.contracts import AgentConfigurable, HistoryItem, HistoryTurnItem
from src.agents.messages import last_human_text, project_turn_evidence

# 侧栏默认返回的最近活跃会话数（非全量导出）。
DEFAULT_SESSION_LIMIT = 50

# 单次枚举扫描的 checkpoint 上界，避免单会话轮次过多时退化为全表扫描。
DEFAULT_SCAN_LIMIT = 2000


class SessionProjection(TypedDict):
    """checkpoint 投影出的会话列表条目。"""

    session_id: str
    last_question: str
    updated_at: str


def _turn_sort_key(item: HistoryItem) -> tuple[int, int]:
    """按整数 `turn` 升序排序；缺失或非整数（含 `bool`）排在前面并保持原序。"""
    turn = item.get("turn")
    if isinstance(turn, int) and not isinstance(turn, bool):
        return (1, turn)
    return (0, 0)


def _copy_turn_item(item: HistoryItem) -> HistoryTurnItem:
    """浅拷贝轮次条目并隔离 `sources` 列表，避免修改返回结果时污染 checkpoint。"""
    copied = dict(item)
    sources = copied.get("sources")
    if isinstance(sources, list):
        copied["sources"] = list(sources)
    return cast(HistoryTurnItem, copied)


async def list_sessions(
    cp: BaseCheckpointSaver[str],
    limit: int | None = DEFAULT_SESSION_LIMIT,
    *,
    scan_limit: int = DEFAULT_SCAN_LIMIT,
) -> list[SessionProjection]:
    """按会话去重取最新根图 checkpoint，投影最近活跃会话列表。

    持久化后端（如 `AsyncSqliteSaver`）按 `checkpoint_id` 全局降序枚举，集满 `limit` 个
    不同会话即早停；`InMemorySaver` 按线程插入序枚举，不早停以免丢掉最新活跃会话。
    全路径均使用 `aclosing` 关闭异步生成器，确保提前退出或异常时立即释放底层锁与游标；
    仅统计根图（跳过带 `checkpoint_ns` 的子图快照）。

    Args:
        cp: LangGraph checkpointer 实例。
        limit: 最多返回的会话数；传 `None` 表示不按会话数截断（仍受 `scan_limit` 限制）。
        scan_limit: 单次最多扫描的 checkpoint 条数上限。

    Returns:
        按 `updated_at` 降序排列的会话摘要列表。

    Raises:
        ValueError: `limit`（非 `None` 时）或 `scan_limit` 非正整数（含 `bool`）。
    """
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ValueError("limit 必须大于 0，或显式传 None")
    if isinstance(scan_limit, bool) or scan_limit < 1:
        raise ValueError("scan_limit 必须大于 0")
    can_stop_early = limit is not None and not isinstance(cp, InMemorySaver)
    latest: dict[str, tuple[str, SessionProjection]] = {}
    stream = cp.alist(None, limit=scan_limit)
    try:
        async for tup in stream:
            cfg: Mapping[str, Any] = tup.config.get("configurable") or {}
            if cfg.get("checkpoint_ns"):
                continue  # 跳过子图 checkpoint，仅保留根图会话状态
            session_id = cfg.get("thread_id")  # 框架键名 thread_id 对应业务侧 session_id
            if not isinstance(session_id, str) or not session_id.strip():
                continue
            ts = tup.checkpoint.get("ts") or ""
            cv = tup.checkpoint.get("channel_values") or {}
            row: SessionProjection = {
                "session_id": session_id,
                "last_question": last_human_text(cv.get("messages") or []),
                "updated_at": ts,
            }
            if session_id not in latest or ts > latest[session_id][0]:
                latest[session_id] = (ts, row)
            if can_stop_early and limit is not None and len(latest) >= limit:
                break
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()
    rows = [row for _, row in sorted(latest.values(), key=lambda item: item[0], reverse=True)]
    return rows if limit is None else rows[:limit]


class SessionSnapshot(TypedDict):
    """单会话的最新快照：全量轮次与 checkpoint 时间戳。"""

    turns: list[HistoryTurnItem]
    updated_at: str


def snapshot_from_tuple(
    tup: CheckpointTuple | None, *, include_evidence: bool = False
) -> SessionSnapshot:
    """将单条 checkpoint tuple 纯投影为会话快照，不执行任何 I/O。

    Args:
        tup: 已读取的 checkpoint tuple；为 `None` 时返回空快照。
        include_evidence: 为 `True` 时从 `messages` 中的 `rag_search` artifact
            按需回填每轮条款证据；元信息接口保持 `False` 以减少开销。

    Returns:
        按 `turn` 升序排列的会话快照（与 checkpoint 内部对象隔离）。
    """
    if tup is None:
        return {"turns": [], "updated_at": ""}
    values = tup.checkpoint.get("channel_values") or {}
    raw_items = values.get("turns") or values.get("history") or []
    items: list[HistoryItem] = [
        cast(HistoryItem, item) for item in raw_items if isinstance(item, dict)
    ]
    ordered = [_copy_turn_item(item) for item in sorted(items, key=_turn_sort_key)]
    turns: list[HistoryTurnItem] = (
        project_turn_evidence(values.get("messages") or [], ordered)
        if include_evidence
        else ordered
    )
    return {
        "turns": turns,
        "updated_at": tup.checkpoint.get("ts") or "",
    }


async def session_snapshot(
    cp: BaseCheckpointSaver[str], session_id: str, *, include_evidence: bool = False
) -> SessionSnapshot:
    """读取单会话最新 checkpoint 并投影为轮次列表与更新时间。

    通过单次 `aget_tuple` 保证轮次与 `updated_at` 来自同一快照版本，与 `list_sessions`
    口径一致；优先读取全量 `turns` 通道，旧快照缺少该通道时回退到 `history`。

    Args:
        cp: LangGraph checkpointer 实例。
        session_id: 会话标识（映射为 `configurable.thread_id`）。
        include_evidence: 是否回填每轮条款证据。

    Returns:
        单会话快照；会话不存在或 `session_id` 为空时返回空轮次与空时间戳。
    """
    sid = (session_id or "").strip()
    if not sid:
        return {"turns": [], "updated_at": ""}
    configurable: AgentConfigurable = {"thread_id": sid}
    return snapshot_from_tuple(
        await cp.aget_tuple({"configurable": dict(configurable)}),
        include_evidence=include_evidence,
    )
