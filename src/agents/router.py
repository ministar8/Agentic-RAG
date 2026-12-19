"""意图路由：只回答“这一轮进哪个分支”，不做检索、不做生成。

两层判定：

1. 规则先行：寒暄是封闭小集合，正则整句命中即短路，省一次模型调用，
   避免“你好”被判成 `policy` 后空跑检索。
2. 模型兜底：通过结构化输出（Structured Output）完成 `policy` / `smalltalk` /
   `offtopic` 三分类；异常、超时或解析失败一律升格到 `policy`。

失败方向保持升格而非降级：路由出错时送进检索分支，最坏结果是回答质量偏低，
不会因为误判 `offtopic` 而直接拒答。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.prompts.templates import ROUTE
from src.tools.contracts import RouteSource

from .schemas import Intent

logger = logging.getLogger(__name__)


def _strip_route_source_from_schema(schema: dict[str, Any]) -> None:
    """从给 LLM 的 JSON Schema 中隐藏内部来源字段 `source`，避免模型误填。"""
    props = schema.get("properties")
    if isinstance(props, dict):
        props.pop("source", None)
    required = schema.get("required")
    if isinstance(required, list) and "source" in required:
        required.remove("source")


class RouteResult(BaseModel):
    """意图判定结果；`intent` 是封闭集合，不接受自由文本。"""

    model_config = ConfigDict(json_schema_extra=_strip_route_source_from_schema)

    intent: Intent = Field(
        description="本轮意图分类：policy=银行对公账户制度业务问题，smalltalk=寒暄感谢告别，offtopic=明显无关领域。"
    )
    reason: str = Field(default="", description="不超过 20 字的一句话判定理由。")
    source: RouteSource = "model"

    @field_validator("reason", mode="before")
    @classmethod
    def _normalize_reason_input(cls, value: object) -> str:
        """兼容模型返回 null 或非字符串 reason。"""
        return "" if value is None else str(value)

    @field_validator("source", mode="before")
    @classmethod
    def _normalize_source_input(cls, value: object) -> RouteSource:
        """防止模型误填非法 source（如 'llm'）导致整个结构化校验失败。"""
        if value == "rule":
            return "rule"
        if value == "fallback":
            return "fallback"
        return "model"


ROUTE_PROMPT = ROUTE.render_system()
ROUTE_PROMPT_SHA = ROUTE.sha

SocialIntent = Literal["greeting", "thanks", "goodbye"]

SOCIAL_PATTERNS: dict[SocialIntent, tuple[str, ...]] = {
    "greeting": (
        r"(你|您)好(呀|啊|哦)?",
        r"(早上|上午|中午|下午|晚上)好",
        r"嗨",
        r"哈喽",
        r"hello",
        r"hi",
        r"在吗",
    ),
    "thanks": (r"谢谢(你|您)?", r"多谢(你|您)?", r"感谢(你|您)?", r"辛苦了"),
    "goodbye": (r"再见", r"拜拜", r"先这样", r"没事了"),
}

# 路由调用单独限时：模型默认 60s（`OpenAICompatibleChat.timeout`），
# 一段 JSON 不该让整轮问答先卡一分钟。超时即升格，降级路径本来就可用。
ROUTE_TIMEOUT = 8

# 归一时清掉所有非词字符：空白、标点、引号、破折号、emoji。
# CJK 算 `\w`，不会被误删；连 `_` 一起删，避免「你_好」逃过整句匹配。
_NON_WORD_RE = re.compile(r"[\W_]+")


def _normalize(message: str) -> str:
    """清掉所有非词字符后小写：寒暄判定只认「纯寒暄」，不做子串匹配。

    子串匹配会把「你好，开立基本户要什么材料」判成寒暄并短路掉检索，
    这是最容易复现的一类误判。清非词字符（而不是只维护一张标点表）是为了让
    `你好🙂` / `「你好」` / `你好——` 也能命中规则，不必为此多调一次模型。
    """
    return _NON_WORD_RE.sub("", message or "").lower()


def match_social(message: str) -> SocialIntent | None:
    """整句匹配寒暄；命中返回类型，否则 None。"""
    normalized = _normalize(message)
    if not normalized:
        return None
    for intent, patterns in SOCIAL_PATTERNS.items():
        if any(re.fullmatch(p, normalized) for p in patterns):
            return intent
    return None


def _first_json_object(text: str) -> dict[str, Any] | None:
    r"""取输出里第一个能解析的 JSON 对象。

    不用贪婪 `\\{.*\\}`：模型偶发吐出两段 JSON、或 reason 里带花括号时，
    贪婪匹配会把整段吞进去，`json.loads` 失败 → 白多查一次库。
    这里从每个 `{` 的位置试 `raw_decode`，第一个解得开的对象就是判定结果。
    """
    if not text:
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _normalize_reason(reason: str) -> str:
    """把路由理由压成单行并限长，避免响应被模型输出撑开。"""
    return " ".join(reason.split())[:120]


def _parse_route_dict(data: dict[str, Any]) -> RouteResult | None:
    """从字典中提取合法 `intent` 与 `reason`；字段不合法返回 None。"""
    intent = data.get("intent")
    if intent not in ("policy", "smalltalk", "offtopic"):
        return None
    reason = data.get("reason")
    reason = _normalize_reason(reason) if isinstance(reason, str) else ""
    return RouteResult(intent=intent, reason=reason, source="model")


def _parse_route(text: str) -> RouteResult | None:
    """从模型输出里取第一个 JSON 对象；字段不合法即返回 None（交给兜底）。"""
    data = _first_json_object(text or "")
    return _parse_route_dict(data) if data is not None else None


def _parse_route_from_tool_calls(raw: object) -> RouteResult | None:
    """结构化解析失败时，从原始 `AIMessage.tool_calls` 参数中抢救合法 `intent`。"""
    calls = getattr(raw, "tool_calls", None)
    if not isinstance(calls, list):
        return None
    for call in calls:
        if not isinstance(call, dict):
            continue
        args = call.get("args")
        if isinstance(args, dict):
            parsed = _parse_route_dict(args)
            if parsed is not None:
                return parsed
    return None


async def _model_route(
    question: str, model: BaseChatModel, *, context: str = ""
) -> RouteResult | None:
    """用 LangChain Structured Output 判定；解析失败时回退到原始 JSON。"""
    structured = _route_model(model).with_structured_output(RouteResult, include_raw=True)
    trimmed_context = context.strip()
    route_input = (
        f"最近对话：\n{trimmed_context}\n\n本轮问题：{question}" if trimmed_context else question
    )
    result = await structured.with_config({"tags": ["nostream"]}).ainvoke(
        ROUTE.format_messages(route_input=route_input)
    )
    if not isinstance(result, dict):
        return None
    parsed = result.get("parsed")
    if isinstance(parsed, RouteResult):
        logger.info("路由结构化输出成功：intent=%s", parsed.intent)
        return parsed.model_copy(
            update={"reason": _normalize_reason(parsed.reason), "source": "model"}
        )
    raw = result.get("raw")
    fallback = _parse_route_from_tool_calls(raw)
    if fallback is None:
        text = (
            raw.text
            if raw is not None and hasattr(raw, "text")
            else str(getattr(raw, "content", "") or "")
        )
        fallback = _parse_route(text)
    if fallback is not None:
        logger.warning("路由结构化输出未解析，回退原始输出：intent=%s", fallback.intent)
    return fallback


def _route_model(model: BaseChatModel) -> BaseChatModel:
    """路由专用模型副本：超时压到 `ROUTE_TIMEOUT`。

    只对 `int/float` 的 `timeout` 生效——别的渠道（或 stub）的超时字段可能
    另有名字甚至没有，猜错会直接抛错，把一次本可降级的调用变成硬失败。
    副本失败就退回原实例：限时是优化，不是路由成立的前提。
    """
    timeout = getattr(model, "timeout", None)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        return model
    try:
        return model.model_copy(update={"timeout": ROUTE_TIMEOUT})
    except Exception:  # noqa: BLE001 - 拿不到副本不影响判定，只是不限时
        return model


async def route(question: str, model: BaseChatModel, *, context: str = "") -> RouteResult:
    """判定本轮意图。模型异常、超时或输出不可解析时升格到 `policy`。

    `source` 记录判定来自哪一层（rule / model / fallback）：没有它，规则层
    命中率、规则与模型的冲突率都统计不出来，也就无从判断规则层该不该留。
    """
    social = match_social(question)
    if social is not None:
        return RouteResult(intent="smalltalk", reason=f"规则命中寒暄:{social}", source="rule")
    try:
        parsed = await asyncio.wait_for(
            _model_route(question, model, context=context),
            timeout=ROUTE_TIMEOUT,
        )
    except Exception as e:  # noqa: BLE001 - 路由失败不该让整轮问答失败
        logger.warning("意图路由调用失败，升格为 policy：%s", e)
        return RouteResult(
            intent="policy", reason=f"路由异常升格:{type(e).__name__}", source="fallback"
        )
    if parsed is None:
        return RouteResult(intent="policy", reason="路由输出不可解析，升格", source="fallback")
    logger.info("意图路由完成：intent=%s reason=%s", parsed.intent, parsed.reason)
    return parsed
