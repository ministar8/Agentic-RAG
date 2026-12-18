"""路由节点：写当前轮控制字段、路由 trace 与模型溯源。"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from src.agents.contracts import AgentConfigurable, AgentMeta
from src.prompts.templates import prompt_fingerprint
from src.retrieval.chain import PRODUCT_TIER
from src.tools.contracts import RouteTrace

from .messages import last_human_text, recent_dialogue_context
from .nodes import AgentNode
from .router import route
from .schemas import AgentState
from .stream_draft import emit_stream_event

logger = logging.getLogger(__name__)


def make_route_node(model: BaseChatModel) -> AgentNode:
    """构造路由节点：写 `turn`、`route`、路由 trace 与本轮模型溯源 `meta`。"""

    async def route_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        configurable = cast(AgentConfigurable, config.get("configurable") or {})
        messages = state.get("messages") or []
        question = last_human_text(messages)
        context = recent_dialogue_context(messages, summary=str(state.get("summary") or ""))
        turn = int(state.get("turn") or 0) + 1
        started_at = datetime.now(UTC).isoformat()
        emit_stream_event({"type": "status", "stage": "routing", "label": "正在分析问题意图…"})
        result = await route(question, model, context=context)
        if result.intent == "policy":
            emit_stream_event(
                {"type": "status", "stage": "retrieving", "label": "正在检索相关制度规程…"}
            )
        logger.info(
            "第 %d 轮：intent=%s source=%s reason=%s",
            turn,
            result.intent,
            result.source,
            result.reason,
        )
        trace: list[RouteTrace] = [
            {
                "turn": turn,
                "node": "route",
                "action": result.intent,
                "reason": result.reason,
                "source": result.source,
            }
        ]
        model_name = getattr(model, "model", None) or getattr(model, "model_name", None) or ""
        meta: AgentMeta = {
            "model": str(model_name),
            "channel_id": configurable.get("channel_id") or "",
            "retrieval_tier": PRODUCT_TIER,
            "prompt_sha": prompt_fingerprint(),
            "started_at": started_at,
        }
        return {
            "turn": turn,
            "route": result.intent,
            "trace": trace,
            "meta": meta,
        }

    return route_node
