"""意图路由：只回答「这一轮进哪个分支」，不做检索、不做生成。

两层判定：

1. **规则先行**——寒暄是封闭小集合，正则命中即短路，省一次模型调用，
   也避免「你好」被判成 `policy` 后跑一趟检索。
2. **模型兜底**——结构化判定（Structured Output），把「制度问答 / 闲聊 / 超出范围」
   三分类交给模型；解析失败一律落到 `policy`。

**失败方向必须是升格而不是降级**：路由出错时把问题送进检索分支，最坏结果是
「答不好」；若落到 `offtopic` 直接拒答，用户会看到一次无法解释的失败。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from src.tools.contracts import RouteSource

from .schemas import Intent

logger = logging.getLogger(__name__)


class RouteResult(BaseModel):
    """意图判定结果；`intent` 是封闭集合，不接受自由文本。"""

    intent: Intent
    reason: str = ""
    source: RouteSource = "model"


ROUTE_PROMPT = """
你是对公账户运营制度问答系统的意图路由节点。判断用户本轮消息属于哪一类。

intent 只能取以下三个值：
- policy：制度条款、账户类型、办理材料、流程、时限、审批权限、版本有效性等业务问题
- smalltalk：寒暄、感谢、告别，或与制度业务无关的闲聊
- offtopic：明确属于其他专业领域（医疗、法律咨询、投资建议、编程等）的请求

reason：用一句话说明判定依据。
请调用 RouteResult 结构化工具返回结果，只填写 intent 和 reason；source 由程序设置。
不要在主消息文本中输出 JSON、Markdown 或额外解释。
""".strip()

ROUTE_PROMPT_SHA = hashlib.sha256(ROUTE_PROMPT.encode("utf-8")).hexdigest()[:8]

SocialIntent = Literal["greeting", "thanks", "goodbye"]

SOCIAL_PATTERNS: dict[str, tuple[str, ...]] = {
    "greeting": (r"(你|您)?好(呀|啊|哦)?", r"嗨", r"哈喽", r"hello", r"hi", r"在吗"),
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
            return intent  # type: ignore[return-value]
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
    return reason.strip().replace("\n", " ")[:120]


def _parse_route(text: str) -> RouteResult | None:
    """从模型输出里取第一个 JSON 对象；字段不合法即返回 None（交给兜底）。"""
    data = _first_json_object(text or "")
    if data is None:
        return None
    intent = data.get("intent")
    if intent not in ("policy", "smalltalk", "offtopic"):
        return None
    reason = data.get("reason")
    reason = _normalize_reason(reason) if isinstance(reason, str) else ""
    return RouteResult(intent=intent, reason=reason)


async def _model_route(
    question: str, model: BaseChatModel, *, context: str = ""
) -> RouteResult | None:
    """用 LangChain Structured Output 判定；解析失败时回退到原始 JSON。"""
    structured = _route_model(model).with_structured_output(RouteResult, include_raw=True)
    route_input = (
        f"最近对话：\n{context.strip()}\n\n本轮问题：{question}" if context.strip() else question
    )
    result = await structured.with_config({"tags": ["nostream"]}).ainvoke(
        [SystemMessage(content=ROUTE_PROMPT), HumanMessage(content=route_input)]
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
    text = (
        raw.text
        if raw is not None and hasattr(raw, "text")
        else str(getattr(raw, "content", "") or "")
    )
    fallback = _parse_route(text)
    if fallback is not None:
        logger.warning("路由结构化输出未解析，回退原始 JSON：intent=%s", fallback.intent)
    return fallback


def _route_model(model: BaseChatModel) -> BaseChatModel:
    """路由专用模型副本：超时压到 `ROUTE_TIMEOUT`。

    只对 `int/float` 的 `timeout` 生效——别的渠道（或 stub）的超时字段可能
    另有名字甚至没有，猜错会直接抛错，把一次本可降级的调用变成硬失败。
    副本失败就退回原实例：限时是优化，不是路由成立的前提。
    """
    if not isinstance(getattr(model, "timeout", None), (int, float)):
        return model
    try:
        return model.model_copy(update={"timeout": ROUTE_TIMEOUT})
    except Exception:  # noqa: BLE001 - 拿不到副本不影响判定，只是不限时
        return model


async def route(question: str, model: BaseChatModel, *, context: str = "") -> RouteResult:
    """判定本轮意图。模型异常或输出不可解析时升格到 `policy`。

    `source` 记录判定来自哪一层（rule / model / fallback）：没有它，规则层
    命中率、规则与模型的冲突率都统计不出来，也就无从判断规则层该不该留。
    """
    social = match_social(question)
    if social is not None:
        return RouteResult(intent="smalltalk", reason=f"规则命中寒暄:{social}", source="rule")
    try:
        parsed = await _model_route(question, model, context=context)
    except Exception as e:  # noqa: BLE001 - 路由失败不该让整轮问答失败
        logger.warning("意图路由调用失败，升格为 policy：%s", e)
        return RouteResult(
            intent="policy", reason=f"路由异常升格:{type(e).__name__}", source="fallback"
        )
    if parsed is None:
        return RouteResult(intent="policy", reason="路由输出不可解析，升格", source="fallback")
    logger.info("意图路由完成：intent=%s reason=%s", parsed.intent, parsed.reason)
    return parsed
