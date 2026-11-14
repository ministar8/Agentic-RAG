"""rewrite：模型改写查询。

三条约束都是为了防止「改写把问题改跑偏」：
1. 提示词禁止引入原文没有的实体；
2. 输出收敛成一行（去引号、去「查询：」前缀）；
3. 与已试查询重复时**直接放弃**，否则 max_attempts 会被空转耗光，
   trace 里还会留下「改写两次都失败」的假象。

**模型调用失败（LLMError）写 `errors`**：它是「自纠正未生效」的证据之一；不抛异常
——改写失败不该让整轮崩，降级生成仍然能给出有依据的部分答案。
注意**空结果与重复查询两条放弃路径只写 trace、不写 errors**，所以「改写失败率」
目前只能统计模型调用失败，不含判定性放弃；要算全需把 giveup 也记进 errors。

`history` 在这里被消费：多轮里「那它的价格是多少」靠提示词里的历史把「它」
还原成上一轮的账户类型，否则改出来的查询仍然指代不明。
"""

from __future__ import annotations

import re
import time

from langchain_core.runnables import RunnableConfig

from src.infra.llm import LLMError, get_chat_model
from src.prompts import load as load_prompt
from src.workflow.nodes._common import entry, render_history
from src.workflow.state import GraphState


def _clean_query(text: object) -> str:
    """把模型输出收敛成一行查询：去引号、去「查询：」前缀、只取首行。

    参数按 object 收：厂商 SDK 可能返回非 str content（list / None），
    直接 `.strip()` 会抛 AttributeError，`except LLMError` 抓不到。
    """
    s = text if isinstance(text, str) else str(text or "")
    t = s.strip().strip("\"'“”‘’").strip()
    t = re.sub(r"^(改写后|新查询|查询)[：:]\s*", "", t)
    return t.splitlines()[0].strip() if t else ""


def _giveup(state: GraphState, t0: float, action: str, reason: str, **detail: object) -> dict:
    """统一的放弃返回：一律降级生成。"""
    return {
        "decision": "generate",
        "trace": [entry(state, "rewrite", action, reason, t0, **detail)],
    }


def rewrite(state: GraphState, config: RunnableConfig) -> dict:
    """模型改写查询；空结果 / 与已试重复 / 调用失败一律降级生成。"""
    t0 = time.perf_counter()
    cfg = (config or {}).get("configurable") or {}
    channel_id, model = cfg.get("channel_id"), cfg.get("model")
    question = state.get("question") or ""
    tried = list(state.get("tried") or [])
    reason = (state.get("verdict") or {}).get("reason", "")
    turn = int(state.get("turn") or 0)
    attempts = int(state.get("attempts") or 0)

    try:
        msgs = load_prompt("rewrite").format_messages(
            question=question,
            reason=reason,
            tried="；".join(tried) or "无",
            history=render_history(state.get("history")),
        )
        new_q = _clean_query(get_chat_model(channel_id, model).invoke(msgs).content)
    except LLMError as e:
        return {
            "decision": "generate",
            "errors": [
                {
                    "turn": turn,
                    "node": "rewrite",
                    "attempt": attempts,
                    "type": "LLMError",
                    "message": str(e)[:300],
                }
            ],
            "trace": [entry(state, "rewrite", "fail", f"改写失败：{e}，降级生成", t0)],
        }

    if not new_q:
        return _giveup(state, t0, "giveup", "改写结果为空，降级生成")
    if new_q in tried:
        return _giveup(state, t0, "giveup", "改写结果与已试查询重复，降级生成", query=new_q)

    return {
        "query": new_q,
        # tried 是本轮工作集（覆盖语义）：要把整轮列表一起写回
        "tried": tried + [new_q],
        "decision": "retrieve",
        "trace": [entry(state, "rewrite", "llm", "改写后重试", t0, query=new_q)],
    }
