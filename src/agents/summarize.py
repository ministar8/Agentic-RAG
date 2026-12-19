"""同会话批量滚动摘要：基于 Token 双水位线将超预算的早期轮次批量压缩并持久化进 checkpoint。

设计约束：
1. 仅当未摘要业务轮次（`turn > summarized_turn`）累计达到高水位 `MEMORY_TRIGGER_TOKENS`
   （或超过最大轮数安全帽 `MEMORY_MAX_TURNS`）时才触发一次批量压缩，保留低水位
   `MEMORY_KEEP_TOKENS` 且不少于 `MEMORY_MIN_RECENT_TURNS` 轮完整原文；
2. 闲聊（`smalltalk`）与超范围拒答（`offtopic`）既不计入 Token 水位线也不参与摘要；
3. 模型调用统一打 `nostream` 标签，绝不向 SSE 答案流推送摘要文本；
4. 离线 `stub` 模型或真实模型调用异常时自动降级为确定性规则摘要，绝不阻断主回答收尾。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from src.agents.contracts import HistoryItem
from src.agents.messages import turn_tokens
from src.agents.nodes import NON_POLICY_REPLIES, NON_POLICY_ROUTES
from src.infra import settings as C
from src.prompts.templates import MEMORY_SUMMARY

logger = logging.getLogger(__name__)

_CITE_TAG_RE = re.compile(r"\s*\[\d{1,3}\]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_PER_TURN_FALLBACK_Q = 60
_PER_TURN_FALLBACK_A = 100


def _clean_text(text: str) -> str:
    """去除引用编号与多余空白，避免历史摘要残留失效的 `[1][2]` 角标。"""
    stripped = _CITE_TAG_RE.sub("", text or "")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in stripped.splitlines()]
    return " ".join(line for line in lines if line).strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[: max(0, limit)]
    return f"{text[: limit - 1].rstrip()}…"


def _tagged_turns(turns: Sequence[HistoryItem]) -> list[tuple[int, HistoryItem]]:
    """提取带有效整数轮次（排除 `bool`）的条目并按轮次升序返回。"""
    by_turn: dict[int, HistoryItem] = {}
    for item in turns:
        t = item.get("turn")
        if isinstance(t, int) and not isinstance(t, bool) and t >= 1:
            by_turn[t] = item
    return [(t, by_turn[t]) for t in sorted(by_turn)]


def _is_non_policy_item(item: HistoryItem) -> bool:
    """判断轮次记录是否为闲聊或超范围拒答（不计入业务记忆窗口与滚动摘要）。"""
    route = item.get("route")
    if isinstance(route, str) and route in NON_POLICY_ROUTES:
        return True
    return str(item.get("answer") or "").strip() in NON_POLICY_REPLIES


def collect_overflow_turns(
    turns: Sequence[HistoryItem],
    *,
    summarized_turn: int,
    trigger_tokens: int | None = None,
    keep_tokens: int | None = None,
    min_recent_turns: int | None = None,
    max_turns: int | None = None,
) -> list[tuple[int, HistoryItem]]:
    """按 Token 双水位线筛选需要批量压缩的早期业务轮次（攒批滚）。

    规则：
    1. 过滤掉闲聊（`smalltalk`）与超范围拒答（`offtopic`），仅统计 `turn > summarized_turn`
       的未摘要业务轮次；
    2. 仅当累计 token 达到高水位 `trigger_tokens`（或未摘要轮数超过 `max_turns`）时触发压缩，
       否则返回空列表（零额外 LLM 调用）；
    3. 触发压缩时，从最新轮次往前保留完整原文：至少保底 `min_recent_turns` 轮，并在
       低水位 `keep_tokens` 内尽量多保留；更早的整批轮次一次性返回用于合并进 `summary`。
    """
    trigger = C.MEMORY_TRIGGER_TOKENS if trigger_tokens is None else trigger_tokens
    keep = C.MEMORY_KEEP_TOKENS if keep_tokens is None else keep_tokens
    min_recent = C.MEMORY_MIN_RECENT_TURNS if min_recent_turns is None else min_recent_turns
    turn_cap = C.MEMORY_MAX_TURNS if max_turns is None else max_turns
    if isinstance(trigger, bool) or trigger < 1:
        raise ValueError("trigger_tokens 必须大于 0")
    if isinstance(keep, bool) or keep < 0:
        raise ValueError("keep_tokens 必须非负")
    if isinstance(min_recent, bool) or min_recent < 0:
        raise ValueError("min_recent_turns 必须非负")
    if isinstance(turn_cap, bool) or turn_cap < 1:
        raise ValueError("max_turns 必须大于 0")

    unsummarized = [
        (t, item)
        for t, item in _tagged_turns(turns)
        if t > summarized_turn and not _is_non_policy_item(item)
    ]
    min_keep = min(min_recent, turn_cap)
    if len(unsummarized) <= min_keep:
        return []

    costs = [
        turn_tokens(str(item.get("question") or ""), str(item.get("answer") or ""))
        for _, item in unsummarized
    ]
    total_tokens = sum(costs)
    hit_token_trigger = total_tokens >= trigger
    hit_turn_cap = len(unsummarized) > turn_cap
    if not hit_token_trigger and not hit_turn_cap:
        return []

    effective_keep = min(keep, trigger)
    # 若仅由超长极短轮数安全帽触发，回落至 max_turns // 2 以维持攒批压缩节奏
    retain_turn_limit = turn_cap if hit_token_trigger else max(min_keep, turn_cap // 2)
    kept_count = 0
    kept_tokens = 0
    for cost in reversed(costs):
        if kept_count < min_keep:
            kept_count += 1
            kept_tokens += cost
        elif kept_count < retain_turn_limit and kept_tokens + cost <= effective_keep:
            kept_count += 1
            kept_tokens += cost
        else:
            break

    return unsummarized[: len(unsummarized) - kept_count]


def format_turns_for_summary(overflow: Sequence[tuple[int, HistoryItem]]) -> str:
    """将待压缩轮次格式化为紧凑纯文本，供摘要提示词消费。"""
    blocks: list[str] = []
    for turn_no, item in overflow:
        q = _clean_text(str(item.get("question") or ""))
        a = _clean_text(str(item.get("answer") or ""))
        parts = [f"第 {turn_no} 轮"]
        if q:
            parts.append(f"用户：{q}")
        if a:
            parts.append(f"助手：{a}")
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)


def build_fallback_summary(
    existing_summary: str,
    overflow: Sequence[tuple[int, HistoryItem]],
    *,
    max_chars: int,
) -> str:
    """确定性规则摘要降级：拼接已有摘要与新滑出轮次的精简要点，受 `max_chars` 约束。"""
    new_lines: list[str] = []
    for turn_no, item in overflow:
        q = _truncate(_clean_text(str(item.get("question") or "")), _PER_TURN_FALLBACK_Q)
        a = _truncate(_clean_text(str(item.get("answer") or "")), _PER_TURN_FALLBACK_A)
        if q and a:
            new_lines.append(f"第{turn_no}轮 问：{q}；答：{a}")
        elif q:
            new_lines.append(f"第{turn_no}轮 问：{q}")
        elif a:
            new_lines.append(f"第{turn_no}轮 答：{a}")

    prev = (existing_summary or "").strip()
    if not new_lines:
        return _truncate(prev, max_chars)

    new_block = "\n".join(new_lines)
    if not prev:
        return _truncate(new_block, max_chars)

    combined = f"{prev}\n{new_block}"
    if len(combined) <= max_chars:
        return combined

    # 超出字符上限时优先保住最新滑出轮次，再保留旧摘要尾部最新内容
    if len(new_block) >= max_chars:
        return _truncate(new_block, max_chars)
    prev_budget = max_chars - len(new_block) - 1
    if prev_budget <= 1:
        return new_block
    trimmed_prev = "…" + prev[-(prev_budget - 1) :].lstrip()
    return f"{trimmed_prev}\n{new_block}"


def _with_nostream(model: BaseChatModel) -> BaseChatModel:
    tags = list(getattr(model, "tags", None) or [])
    if "nostream" not in tags:
        tags.append("nostream")
    return model.model_copy(update={"tags": tags})


def _is_stub_model(model: BaseChatModel) -> bool:
    return str(getattr(model, "_llm_type", "")).lower() == "stub"


async def maybe_update_summary(
    turns: Sequence[HistoryItem],
    *,
    existing_summary: str,
    summarized_turn: int,
    model: BaseChatModel,
    config: RunnableConfig,
    trigger_tokens: int | None = None,
    keep_tokens: int | None = None,
    min_recent_turns: int | None = None,
    max_turns: int | None = None,
    max_chars: int | None = None,
    enabled: bool | None = None,
) -> tuple[str, int]:
    """按 Token 双水位线批量更新早期对话滚动摘要，返回 `(new_summary, new_summarized_turn)`。"""
    is_enabled = C.MEMORY_SUMMARY_ENABLED if enabled is None else enabled
    if not is_enabled:
        return existing_summary, summarized_turn

    limit = C.MEMORY_SUMMARY_MAX_CHARS if max_chars is None else max_chars
    overflow = collect_overflow_turns(
        turns,
        summarized_turn=summarized_turn,
        trigger_tokens=trigger_tokens,
        keep_tokens=keep_tokens,
        min_recent_turns=min_recent_turns,
        max_turns=max_turns,
    )
    if not overflow:
        return existing_summary, summarized_turn

    newest_turn = overflow[-1][0]
    if _is_stub_model(model):
        summary = build_fallback_summary(existing_summary, overflow, max_chars=limit)
        return summary, newest_turn

    prompt_messages = MEMORY_SUMMARY.format_messages(
        max_chars=limit,
        existing_summary=(existing_summary or "").strip() or "（无）",
        new_turns=format_turns_for_summary(overflow),
    )
    try:
        resp = await _with_nostream(model).ainvoke(prompt_messages, config)
        raw_text = resp.text if hasattr(resp, "text") else str(resp.content)
        cleaned = _clean_text(raw_text)
        if cleaned:
            summary = _truncate(cleaned, limit)
            logger.info(
                "滚动摘要已更新：覆盖至第 %d 轮（本次压缩 %d 轮，摘要 %d 字）",
                newest_turn,
                len(overflow),
                len(summary),
            )
            return summary, newest_turn
        logger.warning("滚动摘要模型返回空文本，回退规则摘要（至第 %d 轮）", newest_turn)
    except Exception as exc:
        logger.warning("滚动摘要调用失败，回退规则摘要（至第 %d 轮）：%s", newest_turn, exc)

    fallback = build_fallback_summary(existing_summary, overflow, max_chars=limit)
    return fallback, newest_turn
