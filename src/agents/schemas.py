"""Agent 编排状态契约与轮次 reducer。

核心约定：
1. `messages` 是对话唯一真源并全量持久化；policy 节点通过 `build_policy_context_messages()`
   过滤闲聊/拒答轮并剥离历史检索正文，按 Token 水位线与 `summarized_turn` 保留未摘要业务问答
   并按需注入 `summary`，问题、答案与证据均从当前轮消息派生；
2. `turns` 按 `turn` 去重后全量保存轮次记录，供历史分页与滚动摘要读取；
3. `summary` / `summarized_turn` 持久化超窗早期轮次的滚动摘要，随外层 checkpoint 落盘；
4. `trace` 记录本轮节点轨迹（每轮由 `policy_node` 重置、由 `finalize_node` 写入本轮工具轨迹），
   `status` 由 `finalize_node` 在收尾时写入终态；证据保留在 `ToolMessage.artifact` 中。
"""

from __future__ import annotations

from typing import Annotated, Literal

from langgraph.graph import MessagesState

from src.agents.contracts import AgentMeta, HistoryItem
from src.tools.contracts import RouteAction, ToolTrace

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


class AgentState(MessagesState, total=False):
    """一次问答的编排状态；`messages` 由 MessagesState 提供。"""

    # ── 当前轮控制 ───────────────────────────────────────────
    turn: int  # 第几轮，policy 节点自增；轮次日志与 trace 靠它分轮
    route: Intent  # policy（兼容历史 checkpoint 的 smalltalk / offtopic）
    status: Status  # 九态见 Status；由 finalize_node 在收尾时写入
    trace: list[ToolTrace]  # 本轮工具调用轨迹（兼容历史 checkpoint 的 route 记录）
    meta: AgentMeta  # 模型 / 渠道 / 档位 / 提示词 / 开始时间

    # 全量轮次日志（`turns` 按 turn 去重并全量保留，供历史分页与滚动摘要读取）。
    turns: Annotated[list[HistoryItem], merge_turns]

    # 超出模型滑窗的早期轮次滚动摘要（与外层 checkpoint 同盘持久化，零新表）。
    summary: str
    summarized_turn: int
