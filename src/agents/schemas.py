"""Agent 编排状态契约与窗口 reducer。

核心约定：
1. `messages` 是对话唯一真源并全量持久化；policy 节点通过 `build_policy_context_messages()`
   剥离历史轮次冗余检索正文，保留最近 `MEMORY_CONTEXT_TURNS` 轮问答并按需注入 `summary`，
   问题、答案与证据均从当前轮消息派生；
2. `history` 仅保存最近 `HISTORY_TURNS` 轮摘要，服务侧栏与会话列表（不喂模型）；
   `turns` 按 `turn` 去重后全量保存轮次记录，供历史分页读取；
3. `summary` / `summarized_turn` 持久化超窗早期轮次的滚动摘要，随外层 checkpoint 落盘；
4. `trace` 记录本轮节点轨迹（每轮由 `route_node` 覆写），`status` 由 `finalize_node`
   在收尾时写入终态；证据保留在 `ToolMessage.artifact` 中。
"""

from __future__ import annotations

from typing import Annotated, Literal

from langgraph.graph import MessagesState

from src.agents.contracts import AgentMeta, HistoryItem
from src.tools.contracts import RouteAction, ToolTrace

# `history` 摘要窗口保留的最近轮数（仅用于侧栏/会话摘要，与全量分页 `turns` 无关）。
HISTORY_TURNS = 3

Intent = RouteAction

# 终态标签。九态必须与 finalize_node._derive_status 的返回分支一一对应——
# 少一个态，前端按 status 着色时会静默落到 default 分支。
Status = Literal[
    "ok",
    "empty_query",
    "no_retrieval",
    "retrieval_error",
    "no_evidence",
    "insufficient_evidence",
    "citation_invalid",
    "generate_error",
    "offtopic",
]


def _dedupe_turns(
    left: list[HistoryItem] | None, right: list[HistoryItem] | None
) -> tuple[list[HistoryItem], list[HistoryItem]]:
    """按整数 `turn` 去重升序（排除 `bool`，后写覆盖），无轮次条目保持原序。"""
    merged = list(left or []) + list(right or [])
    by_turn: dict[int, HistoryItem] = {}
    untagged: list[HistoryItem] = []
    for item in merged:
        turn = item.get("turn")
        if isinstance(turn, int) and not isinstance(turn, bool):
            by_turn[turn] = item
        else:
            untagged.append(item)
    return untagged, [by_turn[t] for t in sorted(by_turn)]


def merge_turns(
    left: list[HistoryItem] | None, right: list[HistoryItem] | None
) -> list[HistoryItem]:
    """`turns` 的 reducer：全量保留轮次并按 `turn` 去重，避免重放产生重复历史。"""
    untagged, tagged = _dedupe_turns(left, right)
    return untagged + tagged


def keep_recent_turns(
    left: list[HistoryItem] | None, right: list[HistoryItem] | None
) -> list[HistoryItem]:
    """`history` 的 reducer：按 turn 去重后只保留最近 `HISTORY_TURNS` 轮。

    直接用 `operator.add` 会让侧栏摘要窗口随轮数增长；没有整数 `turn` 的条目
    （旧数据、手工构造的 state）按原顺序追加，只在有效轮次不足窗口时补位：
    它们无法按轮次排序，若参与统一的尾部截断，会把真正最近的几轮挤掉。

    `bool` 是 `int` 的子类，必须显式排除：`turn=True` 会被当成第 1 轮。
    """
    untagged, tagged = _dedupe_turns(left, right)
    slots = HISTORY_TURNS - len(tagged)
    if slots <= 0:
        return tagged[-HISTORY_TURNS:]
    # 无轮次条目视为更早的旧数据，补在窗口前面；只取最近空位数，不挤有效轮次
    return untagged[-slots:] + tagged


class AgentState(MessagesState, total=False):
    """一次问答的编排状态；`messages` 由 MessagesState 提供。"""

    # ── 当前轮控制 ───────────────────────────────────────────
    turn: int  # 第几轮，route 节点自增；侧栏摘要与 trace 靠它分轮
    route: Intent  # policy | smalltalk | offtopic
    status: Status  # 九态见 Status；由 finalize_node 在收尾时写入
    trace: list[ToolTrace]  # 本轮发生了什么：route + 每次工具调用
    meta: AgentMeta  # 模型 / 渠道 / 档位 / 提示词 / 开始时间

    # 会话摘要窗口（`history` 经 reducer 保留最近几轮，服务侧栏与会话列表）
    # 与全量轮次日志（`turns` 按 turn 去重并全量保留，供历史分页读取）。
    history: Annotated[list[HistoryItem], keep_recent_turns]
    turns: Annotated[list[HistoryItem], merge_turns]

    # 超出模型滑窗的早期轮次滚动摘要（与外层 checkpoint 同盘持久化，零新表）。
    summary: str
    summarized_turn: int
