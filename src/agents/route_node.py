"""路由节点：写当前轮控制字段、路由 trace 与模型溯源。"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from src.agents.contracts import AgentConfigurable, AgentMeta
from src.prompts import prompt_sha
from src.retrieval.chain import PRODUCT_TIER
from src.tools.contracts import RouteTrace

from .messages import last_human_text, recent_dialogue_context
from .nodes import AgentNode
from .prompt import TOOL_GUIDE_SHA, TOOL_GUIDE_VERSION
from .router import ROUTE_PROMPT_SHA, route
from .schemas import AgentState

logger = logging.getLogger(__name__)


def make_route_node(model: BaseChatModel) -> AgentNode:
    """构造路由节点：写 route / turn，并重置当前轮产物。"""

    async def route_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        configurable = cast(AgentConfigurable, config.get("configurable") or {})
        messages = state.get("messages") or []
        question = last_human_text(messages)
        context = recent_dialogue_context(messages)
        turn = int(state.get("turn") or 0) + 1
        started_at = datetime.now(UTC).isoformat()
        result = await route(question, model, context=context)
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
        meta: AgentMeta = {
            "model": getattr(model, "model", ""),
            "channel_id": configurable.get("channel_id") or "",
            "retrieval_tier": PRODUCT_TIER,
            "prompt_sha": (
                f"{prompt_sha()}+{TOOL_GUIDE_VERSION}"
                f"+tool:{TOOL_GUIDE_SHA}+route:{ROUTE_PROMPT_SHA}"
            ),
            "started_at": started_at,
        }
        return {
            "turn": turn,
            "route": result.intent,
            "trace": trace,
            "meta": meta,
        }

    return route_node
