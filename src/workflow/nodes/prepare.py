"""prepare：输入清洗 + 轮次计数 + 溯源信息。

**不重复归一**。归一在检索层（已冻结），图里再做一次会让 trace 里的 query
与检索实际输入不一致；空查询判据也只在检索层（`query_status`），这里只 strip。

`turn` 在这里自增：它是 `history` 滑动窗口与 trace 分轮的锚点。注意本轮 trace
要显式传 `turn`——state 里的值还是上一轮的，更新要等本节点返回后才合并。

**不写 `status`**：v2 起 status 是终态标签，只由 generate 写。过程状态用
`pack` / `verdict` / `decision` 表达，不再有一个被反复改写的状态位。
"""

from __future__ import annotations

import time
from datetime import datetime

from langchain_core.runnables import RunnableConfig

from src.infra import settings as C
from src.infra.llm import get_chat_model
from src.prompts import prompt_sha
from src.retrieval.pipeline import PRODUCT_TIER
from src.workflow.nodes._common import entry
from src.workflow.state import GraphState


def _model_label(channel_id: str | None, model: str | None) -> str:
    """写进 `meta` 的模型标识：来源/模型名；stub 时只留 stub。"""
    if channel_id is not None:
        return "stub" if channel_id == "stub" else f"{channel_id}/{model}"
    if (C.LLM_PROVIDER or "stub").strip().lower() == "stub":
        return "stub"
    return f"{C.LLM_PROVIDER}/{C.LLM_MODEL}"


def prepare(state: GraphState, config: RunnableConfig) -> dict:
    """清洗输入、递增轮次、写溯源信息；归一交给检索层，这里只 strip。"""
    t0 = time.perf_counter()
    cfg = (config or {}).get("configurable") or {}
    channel_id, model = cfg.get("channel_id"), cfg.get("model")
    # 配置错误在检索前暴露：非法渠道/模型不该白跑一次检索再在 generate 报错
    get_chat_model(channel_id, model)
    q = (state.get("question") or "").strip()
    turn = int(state.get("turn") or 0) + 1
    return {
        "query": q,
        "tried": [q] if q else [],
        "attempts": 0,
        # 每轮重置：上一轮若扩到 4 份文档，残留会让本轮首检索就跳过产品默认。
        # None = 跟随检索链产品默认（pipeline.GROUP_DOC_LIMIT）。
        "group_docs": None,
        "turn": turn,
        "meta": {
            "model": _model_label(channel_id, model),
            # 检索档位：与 pipeline.PRODUCT_TIER 同源，使答案可追溯到「用的哪档检索」
            "retrieval_tier": PRODUCT_TIER,
            # 提示词指纹：同一份答案要能追溯「用的哪版提示词」
            "prompt_sha": prompt_sha(),
            "started_at": datetime.now().isoformat(timespec="seconds"),
        },
        "trace": [
            entry(
                state,
                "prepare",
                "normalize",
                "strip 后透传；归一由检索层负责",
                t0,
                turn=turn,
                chars=len(q),
            )
        ],
    }
