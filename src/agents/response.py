"""出口投影：state → 对外响应。

字段集合与旧编排的出口投影**逐键对齐**（旧实现已删除，键集由测试钉死），前端与评测不必为
编排换代改代码。`verdict` 保留但语义变了：旧版是「判据的结论」，新版是
「路由与自主调用的结果」，所以带 `mode="agent"` 显式标注，避免两份数据被混用。
"""

from __future__ import annotations

from typing import Any


def to_response(state: dict[str, Any]) -> dict[str, Any]:
    """一次问答的对外响应。派生值现取，不在 state 里存副本。"""
    pack = state.get("last_pack") or {}
    return {
        "answer": state.get("answer", ""),
        "status": state.get("status", ""),
        "sources": list(pack.get("sources") or []),
        "evidence": list(pack.get("evidence") or []),
        "query": dict(pack.get("query") or {}),
        "trace": list(state.get("trace") or []),
        "errors": list(state.get("errors") or []),
        "meta": dict(state.get("meta") or {}),
        "verdict": {
            "mode": "agent",
            "judge": "model",
            "route": state.get("route", ""),
            "reason": state.get("route_reason", ""),
        },
    }


def empty_response(status: str = "empty_query") -> dict[str, Any]:
    """没有跑图就结束的响应（空问题）。键集与 `to_response` 保持一致。"""
    return {
        "answer": "",
        "status": status,
        "sources": [],
        "evidence": [],
        "query": {},
        "trace": [],
        "errors": [],
        "meta": {},
        "verdict": {"mode": "agent", "judge": "model", "route": "", "reason": ""},
    }
