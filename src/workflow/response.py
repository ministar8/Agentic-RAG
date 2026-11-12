"""出口投影：把终态 `state` 变成对外响应。

放在 `workflow/` 而不是 `service/`：评测脚本也要用同一份投影。否则「sources
从 pack 取」这件事会在服务层、CLI、评测脚本里各写一遍，迟早不一致——这正是
state 里删掉 `sources` / `evidence` 副本后必须补上的一环。

这里只做**读与投影**，不写 state、不做业务判断。
"""

from __future__ import annotations


def turn_trace(state: dict) -> list[dict]:
    """只取**本轮**的 trace。

    挂了 checkpointer 之后 `state["trace"]` 会跨轮累积（reducer 是 `operator.add`），
    实测同一 thread_id 连跑两题，第二题的 trace 是 8 条而不是 4 条。服务层若直接
    返回全量，前端会看到上一轮的执行痕迹。

    trace 每条都带 `turn`（prepare 递增），所以按 turn 过滤即可；没有 turn 的
    旧数据退回"从最后一个 prepare 条目切"。
    """
    trace = state.get("trace") or []
    turn = state.get("turn")
    if turn is not None:
        current = [e for e in trace if e.get("turn") == turn]
        if current:
            return current
    for i in range(len(trace) - 1, -1, -1):
        if trace[i].get("node") == "prepare":
            return trace[i:]
    return trace


def to_response(state: dict) -> dict:
    """一次问答的对外响应。派生值在这里现取，不存进 state。

    `sources` / `evidence` / `query` 都来自 `pack`——state 里没有它们的副本，
    这里也不新建第二个来源。`pack` 为 `None`（检索故障）时退化成空值，
    服务层不必判 status。

    `query` 带归一文本、线索与 `filters_applied`，让调用方能看到
    **本轮是否真的施加了版本过滤**——条件化过滤是检索策略的一部分，
    不可见就无法验证它按预期生效。
    """
    pack = state.get("pack") or {}
    return {
        "answer": state.get("answer", ""),
        "status": state.get("status", ""),
        "sources": list(pack.get("sources") or []),
        "evidence": list(pack.get("evidence") or []),
        "query": dict(pack.get("query") or {}),
        "trace": turn_trace(state),
        "errors": list(state.get("errors") or []),
        "meta": dict(state.get("meta") or {}),
        "verdict": dict(state.get("verdict") or {}),
    }
