"""历史编排的评测私有实现：判据（assess）与生成（generate）。

`src/workflow/` 已删除（2026-11-28，编排层收敛到 `agents/` 的 `create_agent`），
但四份已完成报告的重跑脚本仍需要这两段逻辑：

- `evals.assess_llm_eval` / `evals.group_docs_answer_ab` 调 `assess()`
- `evals.hard_set_diagnose` 取 `signals()`
- `evals.group_docs_answer_ab` 调 `generate()` 做证据份数 A/B

放在 `evals/` 而不是 `src/`：它们服务于**已否证路线的复现**，不是生产代码，
不该再出现在在线链的 import 图上（`scripts/check_deps.py` 只检查 `src/`）。
语义与删除前的 `workflow/nodes/assess.py`、`workflow/nodes/generate.py` 一致，
**不要把这里的结论当成当前编排的行为**。
"""

from __future__ import annotations

import re
import time
from typing import Any

from src.agents.metrics import CITE_RE, bad_citations, render_evidence, uncited_claims
from src.infra import settings as S
from src.infra.llm import get_chat_model
from src.prompts import load as load_prompt
from src.prompts import partial

DEFAULT_MAX_ATTEMPTS = 2

# 扩覆盖的目标文档份数：M=2 覆盖率 67.1%、M=4 为 89.5%，再往上收益递减。
EXPAND_GROUP_DOCS = 4

# 单条证据喂给判据的正文上限，控制单次判据成本。
EVIDENCE_ITEM_CHARS = 240

# 多轮上下文保留的轮数，与 `agents/schemas.py` 的窗口一致。
HISTORY_TURNS = 3

# 不需要模型介入的收尾文案，键是 verdict.reason。
_CANNED = {
    "empty_query": "请补充具体问题，例如「企业开立基本存款账户需要哪些材料」。",
    "retrieval_error": "检索服务暂时不可用，无法给出有依据的回答。请稍后重试。",
}

_HISTORY_STATUS = ("ok", "degraded", "citation_invalid")
_NO_ANSWER = "（本轮未生成答案）"

# 判据输出的行首装饰：markdown 加粗/标题/引用/代码围栏与「判定：」之类前缀。
_LINE_DECOR_RE = re.compile(r"^[`*>#~\s]+|[\s`*]+$")
_LABEL_RE = re.compile(r"^(判定|结论|结果|输出)[：:]\s*")


def entry(
    state: dict,
    node: str,
    action: str,
    reason: str,
    t0: float,
    turn: int | None = None,
    **detail: object,
) -> dict:
    """一条 trace，格式与删除前的节点实现保持一致。

    Args:
        state: 图状态（取 turn）。
        node: 节点名。
        action: 动作标签。
        reason: 人类可读的原因。
        t0: 起始 perf_counter。
        turn: 显式轮次，缺省从 state 取。
        **detail: 附加在 detail 字段下的键值。

    Returns:
        trace 条目字典。
    """
    return {
        "turn": int(turn if turn is not None else (state.get("turn") or 0)),
        "node": node,
        "action": action,
        "reason": reason,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "detail": detail,
    }


def render_history(history: list[dict] | None) -> str:
    """对话历史渲染：只给模型理解指代，事实仍须来自证据。

    Args:
        history: 会话历史快照列表。

    Returns:
        按轮拼接的文本；空历史返回「（无）」。
    """
    if not history:
        return "（无）"
    parts = []
    for h in history[-HISTORY_TURNS:]:
        parts.append(f"[第 {h.get('turn')} 轮] 问：{h.get('question')}\n答：{h.get('answer')}")
    return "\n\n".join(parts)


def signals(evidence: list[dict]) -> dict:
    """可计算的证据信号，只记录不决策。

    Args:
        evidence: 证据列表。

    Returns:
        含条数、文档数、双路命中数与语义路命中数的字典。
    """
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


def render_evidence_for_judge(evidence: list[dict]) -> str:
    """把证据渲染成判据可读的紧凑清单（正文截断）。

    Args:
        evidence: 证据列表。

    Returns:
        逐条形如 `[1] 标题 / 章节 / 效力 / 正文片段` 的多行文本。
    """
    lines = []
    for i, e in enumerate(evidence, 1):
        body = " ".join((e.get("content") or "").split())[:EVIDENCE_ITEM_CHARS]
        title = e.get("doc_title") or e.get("doc_id") or "未标标题"
        lines.append(
            f"[{i}] {title} / {e.get('section') or '未标章节'} / "
            f"{e.get('status') or '未知效力'} / {body}"
        )
    return "\n".join(lines)


def _clean_line(line: str) -> str:
    """去掉行首装饰与标签前缀，返回可比对的纯文本。

    Args:
        line: 原始行。

    Returns:
        清洗后的行文本。
    """
    return _LABEL_RE.sub("", _LINE_DECOR_RE.sub("", line.strip())).strip()


def parse_verdict(text: str) -> tuple[bool, str, bool]:
    """解析判据输出，返回 (是否充分, 完整说明, 是否解析成功)。

    **解析失败按「充分」放行**：判据是优化项而非安全项。第三返回值让调用方
    写一条 errors，否则判据在半条链路上失效而 trace 完全看不出来。

    Args:
        text: 模型原始输出。

    Returns:
        (sufficient, 完整说明, 是否解析成功)。
    """
    raw = (text or "").splitlines()
    lines = [s for s in (_clean_line(x) for x in raw[:4]) if s]
    lines = [s for s in lines if s.strip("`~- ")]
    detail = " | ".join(lines)[:200]
    for line in lines[:2]:
        if line.startswith(("不足", "不充分")) or "不充分" in line[:6]:
            return False, detail, True
        if line.startswith("充分"):
            return True, detail, True
    return True, f"判据输出无法解析，按充分放行：{detail[:80]}", False


def _early_verdict(reason: str, mode: str) -> dict:
    """早退路径的 verdict；字段集合与正常路径完全一致。

    Args:
        reason: 判定原因。
        mode: heuristic / llm。

    Returns:
        五键 verdict。
    """
    return {"sufficient": False, "reason": reason, "signals": {}, "judge": None, "mode": mode}


async def _llm_judge(
    state: dict, evidence: list[dict], cfg: dict
) -> tuple[bool, str, str | None, str | None]:
    """调模型判证据充分性；运行期故障与解析失败都按充分放行，但必须留痕。

    Args:
        state: 图状态（取 question）。
        evidence: 当前证据列表。
        cfg: configurable 字典（取 channel_id / model）。

    Returns:
        (sufficient, 说明, 错误类型或 None, 错误信息或 None)。
    """
    channel_id, model = cfg.get("channel_id"), cfg.get("model")
    msgs = load_prompt("assess").format_messages(
        evidence=render_evidence_for_judge(evidence), question=state.get("question") or ""
    )
    try:
        content = (await get_chat_model(channel_id, model).ainvoke(msgs)).content
    except Exception as e:  # noqa: BLE001 - 判据是优化项，任何运行期故障都降级
        return True, f"判据调用失败（{e}），按充分放行", type(e).__name__, str(e)

    text = content if isinstance(content, str) else str(content or "")
    sufficient, detail, parsed = parse_verdict(text)
    if not parsed:
        return True, detail, "VerdictParseError", detail
    return sufficient, detail, None, None


async def assess(state: dict, config: dict | None) -> dict:
    """判定证据是否足够，写 decision。语义与删除前的 assess 节点一致。

    Args:
        state: 含 pack / attempts / question / group_docs 的字典。
        config: 含 configurable.max_attempts / assess_mode 的字典。

    Returns:
        含 verdict / decision / trace（必要时含 group_docs / errors）的字典。
    """
    t0 = time.perf_counter()
    pack = state.get("pack")
    attempts = int(state.get("attempts") or 0)
    cfg = (config or {}).get("configurable") or {}
    # 不能用 `or DEFAULT`：max_attempts=0 是 falsy，会被静默替换成默认值 2
    raw = cfg.get("max_attempts")
    max_attempts = DEFAULT_MAX_ATTEMPTS if raw is None else int(raw)
    if max_attempts < 1:
        raise ValueError(f"max_attempts 必须 ≥ 1（至少检索一次），得到 {max_attempts}")

    raw_mode = cfg.get("assess_mode")
    mode = str(raw_mode if raw_mode is not None else S.ASSESS_MODE).strip().lower()
    if mode not in ("heuristic", "llm"):
        raise ValueError(f"assess_mode 必须是 heuristic 或 llm，得到 {mode!r}")

    if pack is None:
        return {
            "verdict": _early_verdict("retrieval_error", mode),
            "decision": "generate",
            "trace": [entry(state, "assess", "verdict", "检索故障，直接收尾，不改写", t0)],
        }

    if pack.get("query_status") == "empty_query":
        return {
            "verdict": _early_verdict("empty_query", mode),
            "decision": "generate",
            "trace": [entry(state, "assess", "verdict", "归一后无检索价值，直接追问", t0)],
        }

    evidence = pack.get("evidence") or []
    sig = signals(evidence)
    errors: list[dict] = []
    judge: str | None = None

    if not evidence:
        verdict = {
            "sufficient": False,
            "reason": "no_evidence",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = "证据为空"
    elif mode == "llm":
        sufficient, judge, err_type, err_msg = await _llm_judge(state, evidence, cfg)
        if err_type:
            errors.append(
                {
                    "turn": int(state.get("turn") or 0),
                    "node": "assess",
                    "type": err_type,
                    "message": (err_msg or "")[:300],
                }
            )
        verdict = {
            "sufficient": sufficient,
            "reason": "llm_sufficient" if sufficient else "llm_insufficient",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = f"判据判定：{judge}"
    elif sig["semantic_hit"] == 0:
        verdict = {
            "sufficient": False,
            "reason": "semantic_miss",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = "top-k 无一条来自语义路，疑似术语不匹配"
    else:
        verdict = {
            "sufficient": True,
            "reason": "evidence_ok",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = f"证据 {sig['n_evidence']} 块 / {sig['n_docs']} 份文档"

    current_group = state.get("group_docs")
    if current_group is None:
        current_group = (pack.get("query") or {}).get("group_docs")
    can_expand = current_group is None or int(current_group) < EXPAND_GROUP_DOCS

    if verdict["sufficient"]:
        decision = "generate"
    elif attempts >= max_attempts:
        decision = "generate"
        reason += f"；已达上限 {max_attempts} 次，降级生成"
    elif verdict["reason"] in ("no_evidence", "semantic_miss"):
        decision = "rewrite"
        reason += f"；可改写重试（已检索 {attempts}/{max_attempts} 次）"
    elif can_expand:
        decision = "expand"
        reason += f"；扩覆盖至 {EXPAND_GROUP_DOCS} 份文档（已检索 {attempts}/{max_attempts} 次）"
    else:
        decision = "generate"
        reason += f"；已扩至 {EXPAND_GROUP_DOCS} 份文档仍不足，降级生成"

    out: dict = {
        "verdict": verdict,
        "decision": decision,
        "trace": [
            entry(state, "assess", "verdict", reason, t0, decision=decision, mode=mode, **sig)
        ],
    }
    if decision == "expand":
        out["group_docs"] = EXPAND_GROUP_DOCS
    if errors:
        out["errors"] = errors
    return out


def _snapshot(turn: int, question: str, answer: str, sources: list[str]) -> dict[str, Any]:
    """本轮 history 快照。

    Args:
        turn: 轮次。
        question: 本轮问题。
        answer: 本轮答案。
        sources: 引用来源快照。

    Returns:
        快照字典。
    """
    return {"turn": turn, "question": question, "answer": answer, "sources": list(sources)}


async def generate(state: dict, config: dict | None) -> dict:
    """证据约束生成 + 写终态。语义与删除前的 generate 节点一致。

    Args:
        state: 含 question / pack / verdict / history / turn 的字典。
        config: 含 configurable.channel_id / model 的字典。

    Returns:
        含 answer / status / trace（有真实问题时含 history）的字典。
    """
    t0 = time.perf_counter()
    cfg = (config or {}).get("configurable") or {}
    channel_id, model = cfg.get("channel_id"), cfg.get("model")
    verdict = state.get("verdict") or {}
    reason = verdict.get("reason", "")
    turn = int(state.get("turn") or 0)

    if reason in _CANNED:
        question = (state.get("question") or "").strip()
        canned = {
            "answer": _CANNED[reason],
            "status": reason,
            "trace": [entry(state, "generate", "skip", f"reason={reason}，不调模型", t0)],
        }
        if question:
            canned["history"] = [_snapshot(turn, question, _NO_ANSWER, [])]
        return canned

    pack = state.get("pack") or {}
    evidence = pack.get("evidence") or []
    sources = pack.get("sources") or []
    question = state.get("question") or ""
    degraded = not verdict.get("sufficient", True)
    degraded_note = "\n\n" + partial("degraded") if degraded else ""

    try:
        msgs = load_prompt("answer").format_messages(
            question=question,
            history=render_history(state.get("history")),
            evidence=render_evidence(evidence),
            degraded_note=degraded_note,
        )
        content = (await get_chat_model(channel_id, model).ainvoke(msgs)).content
        answer = (content if isinstance(content, str) else str(content or "")).strip()
    except Exception as e:  # noqa: BLE001 - 评测脚本不中断整批，失败记为终态
        failed = {
            "answer": f"生成失败：{e}",
            "status": "generate_error",
            "errors": [{"turn": turn, "node": "generate", "type": type(e).__name__}],
            "trace": [entry(state, "generate", "fail", f"模型调用失败：{e}", t0)],
        }
        if question:
            failed["history"] = [_snapshot(turn, question, _NO_ANSWER, sources)]
        return failed

    bad = bad_citations(answer, len(evidence))
    claims = uncited_claims(answer)
    if bad:
        status = "citation_invalid"
        why = f"引用越界：{[f'[{i}]' for i in bad]} 不在 1..{len(evidence)}"
    elif degraded:
        status = "degraded"
        why = "降级生成（证据不足，已标注）"
    else:
        status = "ok"
        why = f"生成完成，引用 {len(set(CITE_RE.findall(answer)))} 处"

    result = {
        "answer": answer,
        "status": status,
        "trace": [
            entry(
                state,
                "generate",
                "llm",
                why,
                t0,
                chars=len(answer),
                bad_citations=bad,
                uncited=len(claims),
                uncited_samples=claims,
            )
        ],
    }
    if question:
        result["history"] = [
            _snapshot(
                turn,
                question,
                answer if status in _HISTORY_STATUS else _NO_ANSWER,
                sources,
            )
        ]
    return result
