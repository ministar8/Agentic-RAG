"""Agent 编排的状态契约。

与已删除的旧编排 state 不同：旧 state 是**节点之间的判据契约**
（attempts / decision / verdict），这个 state 是**模型与工具之间的消息契约**
（messages 为主，其余是给服务与侧栏用的投影字段）。

三条规则：

1. `messages` 用 `add_messages` reducer，跨轮累积——这是模型唯一的上下文来源。
2. `history` 只服务侧栏与会话接口（`memory/sessions.py` 读它），**不喂模型**：
   喂模型的上下文已经是 `messages`，两份历史会互相矛盾。
3. `last_pack` / `trace` / `status` 是**本轮**的（覆盖语义），不是累积记录；
   考的是「这一轮发生了什么」，跨轮累积会让出口把上一轮的证据带出来。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel

# 侧栏保留的轮数。旧编排曾共用同一窗口，删除后这里是唯一约定。
HISTORY_TURNS = 3

Intent = Literal["policy_qa", "chitchat", "out_of_scope"]

# 终态标签。七态必须与 `nodes._derive_status` 的返回分支一一对应——
# 少一个态，前端按 status 着色时会静默落到 default 分支。
Status = Literal[
    "ok",
    "empty_query",
    "no_retrieval",
    "retrieval_error",
    "no_evidence",
    "generate_error",
    "out_of_scope",
]


def keep_recent_turns(
    left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """`history` 的 reducer：按 turn 去重后只保留最近 `HISTORY_TURNS` 轮。

    直接用 `operator.add` 会让 checkpoint 随轮数线性增长；而多轮里真正有用的
    只有最近几轮。没有整数 `turn` 的条目（旧数据、手工构造的 state）按原顺序
    追加，**只在有效轮次不足窗口时补位**：它们无法按轮次排序，若参与统一的尾部
    截断，会把真正最近的几轮挤掉。

    `bool` 是 `int` 的子类，必须显式排除：`turn=True` 会被当成第 1 轮。
    """
    merged = list(left or []) + list(right or [])
    by_turn: dict[int, dict[str, Any]] = {}
    untagged: list[dict[str, Any]] = []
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


class RouteResult(BaseModel):
    """意图判定结果。`intent` 是封闭集合，不接受自由文本。

    `source` 记录这条判定是谁给的：规则层 / 模型 / 兜底升格。没有它，
    「规则层到底该不该留」只能靠猜——命中率和冲突率都统计不出来。
    """

    intent: Intent
    reason: str = ""
    source: Literal["rule", "model", "fallback"] = "model"


class AgentState(MessagesState, total=False):
    """一次问答的全部状态；`messages` 由 MessagesState 提供。"""

    # ── 输入 ───────────────────────────────────────────────
    question: str  # 本轮问题（route 每轮覆盖；全文不改写，供 trace 回溯）
    turn: int  # 第几轮，route 节点自增；side bar 与 trace 靠它分轮

    # ── 路由 ───────────────────────────────────────────────
    route: Intent  # policy_qa | chitchat | out_of_scope
    route_reason: str  # 判定理由（模型给或规则给），进响应供归因

    # ── 本轮产物（覆盖语义）────────────────────────────────
    answer: str  # 最终答案文本（只在 finalize 写一次）
    last_pack: dict[str, Any] | None  # 最近一次检索的证据包；无检索则为 None
    status: Status  # 七态见 Status；与 nodes._derive_status 一一对应
    trace: list[dict[str, Any]]  # 本轮发生了什么：route + 每次工具调用
    meta: dict[str, Any]  # 溯源：model / channel_id / route / prompt_sha / started_at

    # ── 会话（累积 + 窗口）─────────────────────────────────
    history: Annotated[list[dict[str, Any]], keep_recent_turns]
