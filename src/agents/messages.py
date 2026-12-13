"""Agent 消息视图：轮次选择、文本读取与当前轮证据投影。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.agents.contracts import HistoryEvidenceItem, HistoryItem, HistoryTurnItem
from src.infra import settings as C
from src.retrieval.contracts import EvidencePack
from src.tools.contracts import POLICY_TOOL_NAMES

MODEL_CONTEXT_TURNS = C.MEMORY_CONTEXT_TURNS
ROUTER_CONTEXT_TURNS = C.MEMORY_ROUTER_TURNS
ROUTER_CONTEXT_MAX_CHARS = 2400

_SUMMARY_HEADER = "【更早对话摘要（仅作指代与背景参考，制度结论仍须以本轮检索证据为准）】"


def _is_human(message: BaseMessage) -> bool:
    """判断消息是否为用户发言（兼容 `HumanMessage` 实例与 `type == 'human'`）。"""
    return isinstance(message, HumanMessage) or message.type == "human"


def _message_text(message: BaseMessage) -> str:
    """统一提取消息文本，兼容 LangChain 1.x `.text` 与基础 `.content`。"""
    return message.text if hasattr(message, "text") else str(message.content)


def _truncate_line(line: str, limit: int) -> str:
    """将单行文本截断到 `limit` 字符以内，优先保留前缀与开头结论。"""
    if len(line) <= limit:
        return line
    if limit == 1:
        return line[:1]
    return f"{line[: limit - 1]}…"


def _fit_turn_block(
    user_line: str, assistant_line: str, budget: int, *, allow_partial: bool
) -> str:
    """按给定字符预算格式化单轮对话，尽量保住说话人前缀与用户原问题。"""
    lines = [line for line in (user_line, assistant_line) if line]
    if not lines:
        return ""
    full = "\n".join(lines)
    if len(full) <= budget:
        return full
    if not allow_partial:
        if user_line and assistant_line and len(user_line) + 5 <= budget:
            return f"{user_line}\n{_truncate_line(assistant_line, budget - len(user_line) - 1)}"
        return ""
    if user_line and assistant_line:
        if len(user_line) + 5 <= budget:
            return f"{user_line}\n{_truncate_line(assistant_line, budget - len(user_line) - 1)}"
        if budget >= 8:
            user_budget = budget // 2
            assistant_budget = budget - 1 - user_budget
            return (
                f"{_truncate_line(user_line, user_budget)}\n"
                f"{_truncate_line(assistant_line, assistant_budget)}"
            )
    return _truncate_line(lines[0], budget)


def recent_turn_messages(
    messages: Sequence[BaseMessage], n: int | None = None
) -> list[BaseMessage]:
    """保留最近 n 个用户起始轮次（含原始工具消息）；整轮切片以维持工具消息配对。"""
    window = C.MEMORY_CONTEXT_TURNS if n is None else n
    if isinstance(window, bool) or window < 1:
        raise ValueError("轮次窗口必须大于 0")
    starts = [index for index, message in enumerate(messages) if _is_human(message)]
    if not starts:
        raise ValueError("消息上下文缺少用户轮次边界")
    start = starts[max(0, len(starts) - window)]
    return list(messages[start:])


def build_policy_context_messages(
    messages: Sequence[BaseMessage],
    *,
    n: int | None = None,
    summary: str = "",
) -> list[BaseMessage]:
    """构造送入 policy Agent 的长记忆上下文消息列表。

    1. 历史轮次（当前问题之前）剥离 `AIMessage(tool_calls)` 与冗余 `ToolMessage` 检索原文，
       仅保留纯净的「用户问题 + 助手最终回答」，大幅降低 Token 消耗并杜绝跨轮引用编号串位；
    2. 当前最新轮次完整保留，支持本轮内工具调用与修复；
    3. 若存在超窗早期轮次的滚动摘要 `summary`，在头部插入一条带护栏边界的 `SystemMessage`。
    """
    window = C.MEMORY_CONTEXT_TURNS if n is None else n
    if isinstance(window, bool) or window < 1:
        raise ValueError("轮次窗口必须大于 0")
    starts = [index for index, message in enumerate(messages) if _is_human(message)]
    if not starts:
        raise ValueError("消息上下文缺少用户轮次边界")

    selected_starts = starts[max(0, len(starts) - window) :]
    out: list[BaseMessage] = []

    clean_summary = (summary or "").strip()
    if clean_summary:
        out.append(SystemMessage(content=f"{_SUMMARY_HEADER}\n{clean_summary}"))

    # 历史已完成轮次：剥离旧检索块，只留问答原文
    for idx in range(len(selected_starts) - 1):
        start = selected_starts[idx]
        end = selected_starts[idx + 1]
        out.append(messages[start])
        answer = last_answer_text(messages[start + 1 : end])
        if answer:
            out.append(AIMessage(content=answer))

    # 当前最新轮次：完整保留（含尚未收尾的工具消息或用户问题）
    out.extend(messages[selected_starts[-1] :])
    return out


def current_turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """取最近一条用户消息之后的当前轮消息；没有用户轮次时返回空列表。"""
    for index in range(len(messages) - 1, -1, -1):
        if _is_human(messages[index]):
            return list(messages[index + 1 :])
    return []


def recent_dialogue_context(
    messages: Sequence[BaseMessage],
    n: int | None = None,
    max_chars: int = ROUTER_CONTEXT_MAX_CHARS,
    *,
    summary: str = "",
) -> str:
    """取当前问题之前的最近 n 轮问答文本（可附带早期摘要），供路由承接指代。

    超长时从最新轮次往前保留完整说话人行，优先保住“用户：”原问题与“助手：”回答开头，
    剩余预算再前置更早对话摘要，避免尾部盲切把问题和角色前缀一并裁掉。
    """
    window = C.MEMORY_ROUTER_TURNS if n is None else n
    if isinstance(window, bool) or window < 1:
        raise ValueError("轮次窗口必须大于 0")
    if isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("最大字符数必须大于 0")
    starts = [index for index, message in enumerate(messages) if _is_human(message)]
    clean_summary = (summary or "").strip()
    if len(starts) < 2:
        if not clean_summary:
            return ""
        prefix = "更早对话摘要："
        if max_chars <= len(prefix):
            return _truncate_line(clean_summary, max_chars)
        return f"{prefix}{_truncate_line(clean_summary, max_chars - len(prefix))}"

    window_starts = starts[max(0, len(starts) - 1 - window) : -1]
    current = starts[-1]

    turns: list[tuple[str, str]] = []
    for idx, start in enumerate(window_starts):
        end = window_starts[idx + 1] if idx + 1 < len(window_starts) else current
        q_text = _message_text(messages[start]).strip()
        user_line = f"用户：{q_text}" if q_text else ""
        a_text = last_answer_text(messages[start + 1 : end])
        assistant_line = f"助手：{a_text}" if a_text else ""
        if user_line or assistant_line:
            turns.append((user_line, assistant_line))

    kept: list[str] = []
    used = 0
    for user_line, assistant_line in reversed(turns):
        sep = 1 if kept else 0
        budget = max_chars - used - sep
        if budget <= 0:
            break
        block = _fit_turn_block(user_line, assistant_line, budget, allow_partial=not kept)
        if not block:
            break
        kept.append(block)
        used += sep + len(block)
        if len(block) < len("\n".join(line for line in (user_line, assistant_line) if line)):
            break
    kept.reverse()
    recent_text = "\n".join(kept)
    if not clean_summary:
        return recent_text
    prefix = "更早对话摘要："
    remain = max_chars - len(recent_text) - (1 if recent_text else 0) - len(prefix)
    if remain < 8:
        return recent_text
    summary_line = f"{prefix}{_truncate_line(clean_summary, remain)}"
    return f"{summary_line}\n{recent_text}" if recent_text else summary_line


def last_human_text(messages: Sequence[BaseMessage]) -> str:
    """取最近一条用户消息文本。"""
    for message in reversed(messages):
        if _is_human(message):
            return _message_text(message)
    return ""


def last_answer_text(messages: Sequence[BaseMessage]) -> str:
    """取最近一条非工具调用的 AI 消息文本，即最终答案。"""
    for message in reversed(messages):
        if message.type != "ai":
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = _message_text(message)
        if text.strip():
            return text.strip()
    return ""


def best_evidence_pack(messages: Sequence[BaseMessage]) -> EvidencePack | None:
    """从消息切片中选取证据最完整的 `rag_search` 累计证据包。

    按证据条数取最大，条数相同时取后落盘的 `ToolMessage`；串行场景下等价于取最后一条，
    并发多工具调用返回交错时可避免被证据更少的旧包或空包覆盖。
    """
    best: EvidencePack | None = None
    best_count = -1
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name not in POLICY_TOOL_NAMES:
            continue
        if not isinstance(message.artifact, dict):
            continue
        pack = cast(EvidencePack, message.artifact)
        raw_evidence = pack.get("evidence")
        count = len(raw_evidence) if isinstance(raw_evidence, list) else 0
        if count >= best_count:
            best = pack
            best_count = count
    return best


def latest_evidence_pack(messages: Sequence[BaseMessage]) -> EvidencePack | None:
    """从当前轮 `rag_search` ToolMessage 取证据最完整的累计证据包。"""
    return best_evidence_pack(current_turn_messages(messages))


@dataclass(frozen=True)
class _TurnSlice:
    """从完整消息历史中切出的单轮问答与累计证据视图。"""

    question: str
    answer: str
    evidence: list[HistoryEvidenceItem]


def _copy_evidence_item(ev: Mapping[str, object]) -> HistoryEvidenceItem:
    """浅拷贝证据字典并隔离嵌套的 `hit_by` 列表，避免反向修改 checkpoint 对象。"""
    copied = dict(ev)
    hit_by = copied.get("hit_by")
    if isinstance(hit_by, list):
        copied["hit_by"] = list(hit_by)
    return cast(HistoryEvidenceItem, copied)


def _turn_slices(messages: Sequence[BaseMessage]) -> list[_TurnSlice]:
    """按用户消息边界把完整消息切成逐轮快照，供历史接口回填证据。"""
    starts = [index for index, message in enumerate(messages) if _is_human(message)]
    slices: list[_TurnSlice] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(messages)
        question = _message_text(messages[start])
        body = messages[start + 1 : end]
        pack = best_evidence_pack(body)
        raw_evidence = pack.get("evidence") if pack is not None else None
        evidence: list[HistoryEvidenceItem] = (
            [_copy_evidence_item(ev) for ev in raw_evidence if isinstance(ev, dict)]
            if isinstance(raw_evidence, list)
            else []
        )
        slices.append(
            _TurnSlice(question=question, answer=last_answer_text(body), evidence=evidence)
        )
    return slices


def _match_slice_index(
    slices: Sequence[_TurnSlice],
    used: set[int],
    turn: object,
    question: str,
    answer: str,
) -> int | None:
    """把历史轮次对齐到消息切片：优先按 1 起始 `turn`，不匹配时按 `(question, answer)` 顺扫。"""
    if isinstance(turn, int) and not isinstance(turn, bool) and 1 <= turn <= len(slices):
        candidate = turn - 1
        if (
            candidate not in used
            and slices[candidate].question == question
            and (slices[candidate].answer == answer or not answer)
        ):
            return candidate
    for idx, sl in enumerate(slices):
        if idx in used:
            continue
        if sl.question == question and sl.answer == answer:
            return idx
    return None


def project_turn_evidence(
    messages: Sequence[BaseMessage], turns: Sequence[HistoryItem]
) -> list[HistoryTurnItem]:
    """把 checkpoint `messages` 中每轮的 `rag_search` 证据投影回历史轮次列表。

    只在读路径按需投影，不把证据副本写进 `AgentState.turns`；返回新字典列表，
    不原地修改 checkpoint 里的状态对象。优先按 1 起始轮次对齐，若前面存在中断未落
    `turns` 的孤立提问（包括中断后重问同一问题），则按 `(question, answer)` 顺序匹配。
    """
    slices = _turn_slices(messages)
    used: set[int] = set()
    projected: list[HistoryTurnItem] = []

    for item in turns:
        row: HistoryTurnItem = cast(HistoryTurnItem, dict(item))
        if not slices:
            projected.append(row)
            continue

        question = str(item.get("question") or "")
        answer = str(item.get("answer") or "")
        matched_idx = _match_slice_index(slices, used, item.get("turn"), question, answer)
        if matched_idx is not None:
            used.add(matched_idx)
            if "evidence" not in row and slices[matched_idx].evidence:
                row["evidence"] = [_copy_evidence_item(ev) for ev in slices[matched_idx].evidence]

        projected.append(row)

    return projected
