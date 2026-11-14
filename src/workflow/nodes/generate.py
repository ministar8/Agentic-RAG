"""generate：证据约束生成 + 写终态。

**`status` 的唯一写入者**。v1 里 status 被四个节点反复改写，服务层拿到的值
取决于「最后一次谁写的」；v2 起它只在终态写一次，过程状态由 `pack` / `verdict`
/ `decision` 表达。

**按 `verdict.reason` 分流，不按 status**：reason 是判定结论，status 是终态标签，
两者职责不同。空查询与检索故障走确定性兜底，不调模型——这样「终态 answer 非空」
在所有路径上都成立。

本文件自带证据渲染、引用校验、靶向抽检三个私有函数：它们只服务生成，放进
`_common` 只会让公共模块变成杂物间。

`history` 在这里既读又写：读上一轮用于消解指代，写本轮快照（append）。提示词
里已硬约束「历史不得作为事实来源」，配合 `_uncited_claims()` 做靶向抽检。
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.infra.llm import LLMError, get_chat_model
from src.prompts import load as load_prompt
from src.prompts import partial
from src.workflow.nodes._common import entry, render_history
from src.workflow.state import GraphState

# 不需要模型介入的收尾文案，键是 verdict.reason（也是终态 status 的取值）
_CANNED = {
    "empty_query": "请补充具体问题，例如「企业开立基本存款账户需要哪些材料」。",
    "retrieval_error": "检索服务暂时不可用，无法给出有依据的回答。请稍后重试。",
}

# 引用标记：[1] [12]
_CITE_RE = re.compile(r"\[(\d{1,3})\]")

# 事实信号：数字+单位、义务/禁止词、阈值词。只用来挑「最可能编」的分句，
# 宁可少报——把过渡句算进来，人工就得通读全文，抽检就退化成全检。
_FACT_RE = re.compile(
    r"\d+\s*(?:个?工作日|天|日|个月|月|年|元|万元|%|份|联|次)"
    r"|应当|必须|不得|禁止|需|应"
    r"|以上|以下|超过|不超过|至少|不少于|以内"
)

# 纯话语标记与「关于证据本身」的元陈述：不是对制度内容的事实断言，无需引用。
# 不加这条会把「需要说明的是」「如你需要」「本轮证据中没有给出…」算成无据断言，
# 抽检就退化成通读全文——正是本函数想避免的。
_DISCOURSE_RE = re.compile(
    r"^(需要说明的是|需要指出的是|值得注意的是|综上|综上所述|以下|因此|所以|另外|此外"
    r"|如你需要|如需|请提供|请补充|建议|也就是说|换言之)"
    r"|本轮证据|证据(中|里)?(没有|未|不足)|资料未覆盖|需查阅|才能回答|未给出"
)

# 有真实答案、可直接入记忆的终态。其余轮次（检索故障 / 生成失败）只存问题、
# answer 用占位：不留问题，用户接着追问时模型无法消解指代；直接存错误文案，
# 又会把内部细节带进下一轮上下文。
_HISTORY_STATUS = ("ok", "degraded", "citation_invalid")
_NO_ANSWER = "（本轮未生成答案）"


def _snapshot(turn: int, question: str, answer: str, sources: list[str]) -> dict[str, Any]:
    """本轮 history 快照。`sources` 是该轮引用快照，不是 `pack` 的副本。"""
    return {"turn": turn, "question": question, "answer": answer, "sources": list(sources)}


def _render_evidence(evidence: list[dict]) -> str:
    """证据渲染成带编号的块。编号是引用校验的唯一依据，必须与 evidence 下标一致。"""
    if not evidence:
        return "（无）"
    blocks = []
    for i, e in enumerate(evidence, 1):
        head = (
            f"[{i}] {e.get('doc_id', '')}《{e.get('doc_title', '')}》"
            f"{e.get('version', '')}（{e.get('status', '')}）· {e.get('section', '')}"
        )
        blocks.append(f"{head}\n{(e.get('content') or '').strip()}")
    return "\n\n".join(blocks)


def _bad_citations(answer: str, n_evidence: int) -> list[int]:
    """答案里越界的引用编号。用于自动算「引用合法率」，不靠人工看。"""
    return sorted({int(x) for x in _CITE_RE.findall(answer) if not 1 <= int(x) <= n_evidence})


def _uncited_claims(answer: str, max_items: int = 5) -> list[str]:
    """挑出「像事实陈述但没有引用」的**分句**——靶向抽检的入口。

    按分句切（含逗号）而不是整句：中文常用「依据 [1]，办理前还应完成身份识别」
    这种结构，整句看有引用，后半句的断言其实没有依据，按整句切会漏掉。

    但**引用在分句之后**时不能算无据：「A25 也明确"…"，… [2]」里前面的分句
    属于同一处已引用陈述，只是引用挂在句末。故判据是「本句内该分句**之后**
    还有没有引用」——有则跳过，无才是真正无据的 trailing 断言。
    句内分隔含 `；`，因为引号内的分号不该把一处引用切成两句。

    另过滤纯话语标记与关于证据本身的元陈述（「需要说明的是」「本轮证据中没有
    给出…」）：它们不是对制度内容的事实断言，本就不需要引用。

    本函数**不阻断生成**，只把高风险分句记进 trace，供人工只看这些；让它影响
    status 会把「文风问题」和「事实错误」混成一个标签，反而不可归因。
    """
    out: list[str] = []
    for sent in re.split(r"[。！？\n]", answer or ""):
        if not sent.strip():
            continue
        parts = re.split(r"[，；]", sent)
        for i, part in enumerate(parts):
            # 去掉 markdown 项目符号与编号，否则「- 需要说明的是」躲过 ^ 锚点
            s = re.sub(r"^[-*•]\s*|^\d+[.、)]\s*", "", part.strip()).strip()
            if not s or _CITE_RE.search(s):
                continue
            if _CITE_RE.search("，".join(parts[i + 1 :])):
                continue  # 引用在本句后文，该分句属已引用陈述的一部分
            if _DISCOURSE_RE.search(s):
                continue
            if _FACT_RE.search(s):
                out.append(s[:60])
    return out[:max_items]


def generate(state: GraphState, config: RunnableConfig) -> dict:
    """写终态答案：空查询与检索故障走兜底文案，其余调模型并做引用校验。

    三种出口——兜底（不调模型）、模型失败、成功生成（ok / degraded /
    citation_invalid）。只要本轮有真实问题就写一条 `history` 快照：失败轮只留
    问题、答案用占位，好让下一轮仍能消解指代，又不把错误详情带进上下文。
    """
    t0 = time.perf_counter()
    cfg = (config or {}).get("configurable") or {}
    channel_id, model = cfg.get("channel_id"), cfg.get("model")
    verdict = state.get("verdict") or {}
    reason = verdict.get("reason", "")
    turn = int(state.get("turn") or 0)

    # 空查询 / 检索故障：不调模型，返回确定性兜底文案；status 与 reason 同名
    if reason in _CANNED:
        question = (state.get("question") or "").strip()
        canned = {
            "answer": _CANNED[reason],
            "status": reason,
            "trace": [entry(state, "generate", "skip", f"reason={reason}，不调模型", t0)],
        }
        # 空查询没有可记的内容；检索故障要留下问题，否则下一轮追问无法消解指代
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
            evidence=_render_evidence(evidence),
            degraded_note=degraded_note,
        )
        content = get_chat_model(channel_id, model).invoke(msgs).content
        # 厂商 SDK 偶尔返回非 str content（list / None）；直接 .strip() 会抛
        # AttributeError，而 `except LLMError` 抓不到，整轮问答就没了
        answer = (content if isinstance(content, str) else str(content or "")).strip()
    except LLMError as e:
        failed = {
            "answer": f"生成失败：{e}",
            "status": "generate_error",
            "errors": [
                {
                    "turn": turn,
                    "node": "generate",
                    "attempt": int(state.get("attempts") or 0),
                    "type": "LLMError",
                    "message": str(e)[:300],
                }
            ],
            "trace": [entry(state, "generate", "fail", f"模型调用失败：{e}", t0)],
        }
        # 失败轮也留问题，answer 用占位，不把错误详情写进下一轮上下文
        if question:
            failed["history"] = [_snapshot(turn, question, _NO_ANSWER, sources)]
        return failed

    bad = _bad_citations(answer, len(evidence))
    claims = _uncited_claims(answer)
    if bad:
        status = "citation_invalid"
        why = f"引用越界：{[f'[{i}]' for i in bad]} 不在 1..{len(evidence)}"
    elif degraded:
        status = "degraded"
        why = "降级生成（证据不足，已标注）"
    else:
        status = "ok"
        why = f"生成完成，引用 {len(set(_CITE_RE.findall(answer)))} 处"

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
        # 新增终态若不在 _HISTORY_STATUS 里，自动退化为「只记问题」，不会漏记整轮
        result["history"] = [
            _snapshot(
                turn,
                question,
                answer if status in _HISTORY_STATUS else _NO_ANSWER,
                sources,
            )
        ]
    return result
