"""Agent 编排的状态契约。

与已删除的旧编排 state 不同：旧 state 是**节点之间的判据契约**
（attempts / decision / verdict），这个 state 只保存**编排必须跨节点持有**的事实。

三条规则：

1. `messages` 是对话唯一真源并全量持久化；policy 只读取最近
   `messages.MODEL_CONTEXT_TURNS` 个完整轮次，问题、答案与证据仍从当前轮消息派生。
2. `history` 只服务侧栏与会话接口（`memory/sessions.py` 读它），**不喂模型**：
   喂模型的上下文已经是 `messages`，两份历史会互相矛盾。
3. `status` / `trace` 是**本轮**的（覆盖语义）；证据不另存 `last_pack`，
   而是保留在 ToolMessage 的 artifact 里。
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from langgraph.graph import MessagesState

from src.agents.contracts import AgentMeta, HistoryItem
from src.tools.contracts import RouteAction, ToolTrace

# `history` 窗口保留的轮数：只影响模型上下文与改写提示词，与历史分页无关。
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


def keep_recent_turns(
    left: list[HistoryItem] | None, right: list[HistoryItem] | None
) -> list[HistoryItem]:
    """`history` 的 reducer：按 turn 去重后只保留最近 `HISTORY_TURNS` 轮。

    直接用 `operator.add` 会让 checkpoint 随轮数线性增长；而多轮里真正有用的
    只有最近几轮。没有整数 `turn` 的条目（旧数据、手工构造的 state）按原顺序
    追加，**只在有效轮次不足窗口时补位**：它们无法按轮次排序，若参与统一的尾部
    截断，会把真正最近的几轮挤掉。

    `bool` 是 `int` 的子类，必须显式排除：`turn=True` 会被当成第 1 轮。
    """
    merged = list(left or []) + list(right or [])
    by_turn: dict[int, HistoryItem] = {}
    untagged: list[HistoryItem] = []
    for item in merged:
        turn = item.get("turn")
        if isinstance(turn, int) and not isinstance(turn, bool):
            by_turn[turn] = item
        else:
            untagged.append(item)

    tagged = [by_turn[t] for t in sorted(by_turn)]
    slots = HISTORY_TURNS - len(tagged)
    if slots <= 0:
        return tagged[-HISTORY_TURNS:]
    # 无轮次条目视为更早的旧数据，补在窗口前面；只取最近空位数，不挤有效轮次
    return untagged[-slots:] + tagged


class AgentState(MessagesState, total=False):
    """一次问答的编排状态；`messages` 由 MessagesState 提供。"""

    # ── 当前轮控制 ───────────────────────────────────────────
    turn: int  # 第几轮，route 节点自增；side bar 与 trace 靠它分轮
    route: Intent  # policy | smalltalk | offtopic
    status: Status  # 九态见 Status；与 finalize_node._derive_status 一一对应
    trace: list[ToolTrace]  # 本轮发生了什么：route + 每次工具调用
    meta: AgentMeta  # 模型 / 渠道 / 档位 / 提示词 / 开始时间

    # ── 会话（累积 + 窗口）─────────────────────────────────
    # `history` 是**模型与改写用的窗口**（只留最近几轮，reducer 会裁）；
    # `turns` 是**只追加的全量日志**，供历史分页读取。两者字段相同、用途不同：
    # 把窗口塞给分页，用户永远只能翻到 3 轮；把全量塞给提示词，上下文会随轮数膨胀。
    history: Annotated[list[HistoryItem], keep_recent_turns]
    turns: Annotated[list[HistoryItem], operator.add]
