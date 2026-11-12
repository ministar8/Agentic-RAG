"""assess：证据是否足够 + 决定下一步。零参数判据，不调模型。

**决定在这里做，边只翻译**。本节点写 `decision`，`edges.follow_decision` 直接
返回它——路由函数里不再有任何判断，三个决策点（是否重试 / 何时放弃）全部落在
节点里，可单测、可计数、可归因。

**为什么不用 top_score 做阈值**：证据包的 score 是池内 min-max 归一后的混合分，
跨查询不可比（同一 query 重跑都在 0.9244–0.9248 浮动），拿它当质量门限是假精度。
其余信号（双路命中率、文档数、版本集合）先记进 `signals`，等生成侧评测有了
再谈标定——没有实测支撑的阈值不进主线。

两条真正参与决策的规则，都不需要标定：
1. 证据为空 → 改写重试（或超限降级）；
2. top-k 无一条来自语义路 → 疑似术语不匹配，改写有意义。

`max_attempts` 从 `RunnableConfig` 的 `configurable` 取，不读 state：state 会被
checkpointer 固化进会话，而旋钮应该每次调用可变。`config` 在节点里是注入的
普通 dict，单测时直接传 `{"configurable": {"max_attempts": 2}}` 即可。
"""

from __future__ import annotations

import time

from langchain_core.runnables import RunnableConfig

from src.workflow.nodes._common import entry
from src.workflow.state import GraphState

DEFAULT_MAX_ATTEMPTS = 2


def _signals(evidence: list[dict]) -> dict:
    """可计算的证据信号。**只记录不决策**的项也在里面，供后续标定阈值。"""
    n = len(evidence)
    dual = sum(1 for e in evidence if len(e.get("hit_by") or []) >= 2)
    semantic = sum(1 for e in evidence if "semantic" in (e.get("hit_by") or []))
    return {
        "n_evidence": n,
        "n_docs": len({e.get("doc_id") for e in evidence}),
        "dual_route": dual,
        "dual_route_ratio": round(dual / n, 3) if n else 0.0,
        "semantic_hit": semantic,
        "versions": sorted({e.get("version") or "" for e in evidence}),
    }


def assess(state: GraphState, config: RunnableConfig) -> dict:
    """判定证据是否足够，写 `decision` 决定下一步。零参数判据，不调模型。"""
    t0 = time.perf_counter()
    pack = state.get("pack")
    attempts = int(state.get("attempts") or 0)
    cfg = (config or {}).get("configurable") or {}
    # 不能用 `or DEFAULT`：max_attempts=0 是 falsy，会被静默替换成默认值 2
    raw = cfg.get("max_attempts")
    max_attempts = DEFAULT_MAX_ATTEMPTS if raw is None else int(raw)
    if max_attempts < 1:
        raise ValueError(f"max_attempts 必须 ≥ 1（至少检索一次），得到 {max_attempts}")

    # 检索层故障：pack 为 None 说明连证据包都没拿到，与「拿到空包」是两回事
    if pack is None:
        return {
            "verdict": {"sufficient": False, "reason": "retrieval_error", "signals": {}},
            "decision": "generate",
            "trace": [entry(state, "assess", "verdict", "检索故障，直接收尾，不改写", t0)],
        }

    if pack.get("query_status") == "empty_query":
        return {
            "verdict": {"sufficient": False, "reason": "empty_query", "signals": {}},
            "decision": "generate",
            "trace": [entry(state, "assess", "verdict", "归一后无检索价值，直接追问", t0)],
        }

    evidence = pack.get("evidence") or []
    sig = _signals(evidence)
    if not evidence:
        verdict = {"sufficient": False, "reason": "no_evidence", "signals": sig}
        reason = "证据为空"
    elif sig["semantic_hit"] == 0:
        verdict = {"sufficient": False, "reason": "semantic_miss", "signals": sig}
        reason = "top-k 无一条来自语义路，疑似术语不匹配"
    else:
        verdict = {"sufficient": True, "reason": "evidence_ok", "signals": sig}
        reason = f"证据 {sig['n_evidence']} 块 / {sig['n_docs']} 份文档"

    if verdict["sufficient"]:
        decision = "generate"
    elif attempts >= max_attempts:
        decision = "generate"  # 超限：降级生成，显式标注证据不足
        reason += f"；已达上限 {max_attempts} 次，降级生成"
    else:
        decision = "rewrite"  # 未超限：改写重试
        reason += f"；可改写重试（已检索 {attempts}/{max_attempts} 次）"

    return {
        "verdict": verdict,
        "decision": decision,
        "trace": [entry(state, "assess", "verdict", reason, t0, decision=decision, **sig)],
    }
