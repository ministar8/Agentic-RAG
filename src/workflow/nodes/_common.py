"""节点共用的常量与小工具。

**只放真正跨节点复用的东西**。单一节点专用的辅助函数放回该节点自己的文件里
（私有函数即可）——否则这里会变成杂物间，改一个节点的渲染逻辑要动公共文件。

当前只有两项：
- `entry()`：五个节点都要写 trace，格式必须全局一致；
- `render_history()`：`rewrite` 与 `generate` 都要用历史（一个消解指代、一个
  理解上下文），渲染方式必须一致。
"""

from __future__ import annotations

import time

from src.workflow.state import HISTORY_TURNS


def entry(
    state: dict,
    node: str,
    action: str,
    reason: str,
    t0: float,
    turn: int | None = None,
    **detail: object,
) -> dict:
    """一条 trace。数组顺序即执行顺序，不另记 step 号。

    `turn` 默认从 state 取；只有 prepare 需要显式传——它在本节点里就把 turn
    递增了，而 state 里的值还是上一轮的。
    """
    return {
        "turn": int(turn if turn is not None else (state.get("turn") or 0)),
        "node": node,
        "action": action,
        "reason": reason,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "detail": detail,
    }


def render_history(history: list[dict] | None) -> str:
    """对话历史渲染。只给模型理解指代用，事实仍须来自证据（提示词里有硬约束）。"""
    if not history:
        return "（无）"
    parts = []
    for h in history[-HISTORY_TURNS:]:
        parts.append(f"[第 {h.get('turn')} 轮] 问：{h.get('question')}\n答：{h.get('answer')}")
    return "\n\n".join(parts)
