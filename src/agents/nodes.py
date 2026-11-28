"""编排节点：路由、两条确定性分支、收尾投影。

设计原则与旧编排一致：**节点返回事实，不返回投影**。`answer` / `status` /
`last_pack` 只在 `finalize` 写一次，出口 `response.to_response()` 只读不推。
与旧编排的差别是「谁做决定」：`policy_qa` 分支里模型自己决定调不调工具。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig

from src.prompts import prompt_sha
from src.retrieval.pipeline import PRODUCT_TIER

from .router import route
from .schemas import AgentState, Status

logger = logging.getLogger(__name__)

CHITCHAT_REPLY = (
    "您好，我是对公账户运营制度问答助手，可以帮您查制度条款、账户类型、办理材料、流程与时限。"
    "请直接描述您要办理的业务。"
)
OUT_OF_SCOPE_REPLY = (
    "这个问题超出制度知识库的范围。我只能依据制度文档回答对公账户相关的业务问题；"
    "如需其他领域结论，请咨询对应专业人士。"
)


def last_human_text(messages: list[BaseMessage]) -> str:
    """取最近一条用户消息文本。"""
    for m in reversed(messages):
        if m.type == "human":
            return m.text if hasattr(m, "text") else str(m.content)
    return ""


def last_answer_text(messages: list[BaseMessage]) -> str:
    """取最近一条**非工具调用**的 AI 消息文本，即最终答案。

    工具调用轮的 AIMessage content 为空但带 tool_calls，不过滤会把答案判成空串，
    进而误报 `generate_error`。
    """
    for m in reversed(messages):
        if m.type != "ai":
            continue
        if getattr(m, "tool_calls", None):
            continue
        text = m.text if hasattr(m, "text") else str(m.content)
        if text.strip():
            return text.strip()
    return ""


def make_route_node(
    model: BaseChatModel,
) -> Callable[[AgentState, RunnableConfig], Awaitable[dict]]:
    """构造路由节点：写 route / question / turn，并把本轮产物重置为初始值。

    `config` 只用来取 `channel_id`：模型实例本身不带渠道名，缺了它，
    `meta` 里就只能看到模型名，看不出是哪个渠道判的。

    节点是 `async` 的：路由本身是一次模型调用，做成同步节点会被 LangGraph
    丢进线程池，把一个纯网络等待变成线程占用。
    """

    async def route_node(state: AgentState, config: RunnableConfig) -> dict:
        question = last_human_text(state.get("messages") or [])
        turn = int(state.get("turn") or 0) + 1
        result = await route(question, model)
        logger.info(
            "第 %d 轮：intent=%s source=%s reason=%s",
            turn,
            result.intent,
            result.source,
            result.reason,
        )
        return {
            "question": question,
            "turn": turn,
            "route": result.intent,
            "route_reason": result.reason,
            # 本轮产物在这里清空，避免上一轮的证据被出口带出来
            "last_pack": None,
            "status": "",
            "trace": [
                {
                    "turn": turn,
                    "node": "route",
                    "action": result.intent,
                    "reason": result.reason,
                    "source": result.source,
                }
            ],
            "meta": {
                "route": result.intent,
                "route_source": result.source,
                "model": getattr(model, "model", ""),
                "channel_id": (config.get("configurable") or {}).get("channel_id") or "",
                # 检索档位：与 pipeline.PRODUCT_TIER 同源，答案可追溯到「用的哪档检索」
                "retrieval_tier": PRODUCT_TIER,
                "prompt_sha": prompt_sha(),
                "started_at": datetime.now(UTC).isoformat(),
            },
        }

    return route_node


def chitchat_node(state: AgentState) -> dict:
    """闲聊固定回复：不调模型、不调检索，成本与延迟都可预期。"""
    return {"messages": [AIMessage(content=CHITCHAT_REPLY)]}


def out_of_scope_node(state: AgentState) -> dict:
    """超范围固定拒答：说明边界与可回答范围，不给专业建议。"""
    return {"messages": [AIMessage(content=OUT_OF_SCOPE_REPLY)]}


def _record_trace(records: list[dict], turn: int) -> list[dict]:
    """工具调用记录 → trace 条目（丢掉 pack 本体：证据已在 last_pack 里）。"""
    return [{**{k: v for k, v in r.items() if k != "pack"}, "turn": turn} for r in records]


def _derive_status(route_name: str, records: list[dict], pack: dict | None, answer: str) -> Status:
    """终态判定。顺序即优先级：先看分支，再看是否有检索，最后看检索结果形态。"""
    if route_name == "chitchat":
        return "ok"
    if route_name == "out_of_scope":
        return "out_of_scope"
    if not answer:
        return "generate_error"
    if not records:
        return "no_retrieval"  # 模型一次工具都没调：自主驱动的失败形态
    if pack is None:
        return "retrieval_error"
    status = pack.get("query_status")
    if status not in (None, "ok"):
        return "empty_query"
    if not pack.get("evidence"):
        return "no_evidence"
    return "ok"


def finalize_node(state: AgentState, config: RunnableConfig) -> dict:
    """收尾：算出答案 / 状态 / 证据包 / 本轮 trace / 会话历史。

    `trace_recorder` 从 `configurable` 取而不是从 state 取：它是**本次调用的
    观测对象**，不属于会话状态，放进 state 会被 checkpointer 固化并对下一轮可见。
    """
    turn = int(state.get("turn") or 1)
    records = list((config.get("configurable") or {}).get("trace_recorder") or [])
    packs = [r.get("pack") for r in records if r.get("ok") and isinstance(r.get("pack"), dict)]
    pack: dict | None = packs[-1] if packs else None
    answer = last_answer_text(state.get("messages") or [])
    status = _derive_status(str(state.get("route") or ""), records, pack, answer)
    sources = list((pack or {}).get("sources") or [])
    trace = list(state.get("trace") or []) + _record_trace(records, turn)
    entry = {
        "turn": turn,
        "question": state.get("question", ""),
        "answer": answer,
        "sources": sources,
    }
    logger.info(
        "第 %d 轮终态：status=%s 证据=%d 工具调用=%d", turn, status, len(sources), len(records)
    )
    return {
        "answer": answer,
        "status": status,
        "last_pack": pack,
        "trace": trace,
        "history": [entry],
    }
