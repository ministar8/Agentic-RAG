"""评测指标：文档级召回、完全命中、MRR，以及统一的聚合口径。"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from src.agents.answer import CITE_RE, bad_citations

EVAL_K = 5  # 评测截断位置，等于最终证据包条数

# 从参考答案提取硬参数（金额、时限、版本号、文档编号、T+N、日期、百分比）。
_HARD_TOKEN_RE = re.compile(
    r"(?:T\+\d+|V\d+(?:\.\d+)?|A\d{2,3}|\d{4}-\d{1,2}-\d{1,2}"
    r"|\d+(?:\.\d+)?\s*(?:万元|亿元|元|%|个?工作日|个?自然日|日|天|个月|年|份|项|次|倍))"
)
# 用于将中文参考答案切分为领域短语的标点与常见功能/停用词。
_PHRASE_SPLIT_RE = re.compile(
    r"[，。、；：！？（）()【】《》“”\"'\s/]+"
    r"|(?:应提交|须提交|必须|不得|可以|不能|应当|应该|需要|如果|若后续|若|但是|但|以及|或者|同时|并且|并|且|即可|均|仍|再|并由|由|按|在|对|为|是|有|无|等|则|将|向|至|自|的|了|与|和|及)"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def score_case(
    order: np.ndarray,
    chunks: Sequence[Mapping[str, Any]],
    case: Mapping[str, Any],
    k: int = EVAL_K,
) -> tuple[float, int, float]:
    """返回 (doc_recall@k, strict_hit@k, mrr@k)。

    用文档级召回而不是命中率：多数案例是多目标（应命中 1–4 份），
    用 hit@k 会把多跳题的结论吃掉。
    """
    expected = set(case["expected_doc_ids"])
    top = order[:k]

    got: list[str] = []
    for i in top:
        d = chunks[i]["doc_id"]
        if d not in got:
            got.append(d)

    recall = len(expected & set(got)) / len(expected) if expected else 0.0
    strict = 1 if expected <= set(got) else 0

    mrr = 0.0
    for rank, i in enumerate(top, 1):
        if chunks[i]["doc_id"] in expected:
            mrr = 1.0 / rank
            break

    return recall, strict, mrr


def aggregate(
    rows: list[tuple[float, int, float]],
    by_type: dict[str, list[tuple[float, int, float]]] | None = None,
) -> dict[str, Any]:
    """汇总逐题结果；by_type 传分类型明细时一并返回。

    所有评测脚本共用这一份口径，避免同一指标在不同报告里算法不同。
    """

    def agg(items: list[tuple[float, int, float]]) -> dict[str, Any]:
        return {
            "n": len(items),
            "recall": sum(x[0] for x in items) / len(items) if items else float("nan"),
            "strict": sum(x[1] for x in items) / len(items) if items else float("nan"),
            "mrr": sum(x[2] for x in items) / len(items) if items else float("nan"),
        }

    out = agg(rows)
    if by_type is not None:
        out["by_type"] = {t: agg(v) for t, v in by_type.items()}
    return out


def aggregate_cases(
    orders_and_cases: Iterable[tuple[np.ndarray, Mapping[str, Any], Sequence[Mapping[str, Any]]]],
    k: int = EVAL_K,
) -> dict[str, Any]:
    """从 (排序, 案例, 块列表) 序列直接算指标并按问题类型分组。"""
    per_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for order, case, chunks in orders_and_cases:
        per_type[case["qtype"]].append(score_case(order, chunks, case, k))
    rows = [x for v in per_type.values() for x in v]
    return aggregate(rows, per_type)


def extract_answer_terms(expected_answer: str) -> list[str]:
    """从参考答案提取确定性关键词锚点（硬参数 + 领域短语），供块级可答性度量。"""
    text = (expected_answer or "").strip()
    if not text:
        return []
    terms: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.strip()
        if clean and clean not in seen:
            seen.add(clean)
            terms.append(clean)

    for m in _HARD_TOKEN_RE.finditer(text):
        _add(re.sub(r"\s+", "", m.group(0)))

    for seg in _PHRASE_SPLIT_RE.split(text):
        for m in _CJK_RE.finditer(seg):
            phrase = m.group(0)
            if len(phrase) <= 6:
                _add(phrase)
            else:
                for i in range(0, len(phrase) - 3, 3):
                    _add(phrase[i : i + 4])
    return terms


def locate_gold_chunk(
    case: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]]
) -> tuple[str | None, float]:
    """在 `expected_doc_ids` 对应块中定位对 `expected_answer` 词项覆盖最高的金块。

    Returns:
        `(gold_chunk_id, best_coverage)`；无可用词项或零命中时返回 `(None, 0.0)`。
    """
    expected_docs = set(case.get("expected_doc_ids") or ())
    terms = extract_answer_terms(str(case.get("expected_answer") or ""))
    if not expected_docs or not terms:
        return None, 0.0

    best_cid: str | None = None
    best_cov = 0.0
    for ch in chunks:
        if ch.get("doc_id") not in expected_docs:
            continue
        cid = str(ch.get("chunk_id") or "")
        body = str(ch.get("text") or ch.get("content") or "")
        if not cid or not body:
            continue
        cov = sum(1 for t in terms if t in body) / len(terms)
        if cov > best_cov or (
            cov == best_cov and cov > 0.0 and (best_cid is None or cid < best_cid)
        ):
            best_cov = cov
            best_cid = cid
    return best_cid, round(best_cov, 4)


def score_block_answerability(
    retrieved_cids: Sequence[str],
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    case: Mapping[str, Any],
    *,
    gold_cid: str | None = None,
) -> dict[str, Any]:
    """计算单题的块级可答性指标（金块命中、金块 MRR、答案词覆盖率、首块占比）。"""
    cids = list(retrieved_cids)
    terms = extract_answer_terms(str(case.get("expected_answer") or ""))
    joined = "\n".join(
        str(chunks_by_id[cid].get("text") or chunks_by_id[cid].get("content") or "")
        for cid in cids
        if cid in chunks_by_id
    )
    term_cov = (sum(1 for t in terms if t in joined) / len(terms)) if terms else 0.0
    first_ratio = (sum(1 for cid in cids if cid.endswith("#001")) / len(cids)) if cids else 0.0

    gold_hit = 0
    gold_mrr = 0.0
    if gold_cid is not None:
        for rank, cid in enumerate(cids, start=1):
            if cid == gold_cid:
                gold_hit = 1
                gold_mrr = 1.0 / rank
                break

    return {
        "locatable": gold_cid is not None,
        "gold_cid": gold_cid,
        "gold_hit": gold_hit,
        "gold_mrr": round(gold_mrr, 4),
        "term_coverage": round(term_cov, 4),
        "first_chunk_ratio": round(first_ratio, 4),
    }


def aggregate_block_answerability(
    rows: Sequence[Mapping[str, Any]],
    by_type: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """汇总逐题块级可答性指标（统一台账 C3 口径）。"""

    def _agg(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(items)
        loc = [r for r in items if r.get("locatable")]
        n_loc = len(loc)
        return {
            "n": n,
            "n_locatable": n_loc,
            "gold_hit": round(sum(float(r["gold_hit"]) for r in loc) / n_loc, 4) if n_loc else 0.0,
            "gold_mrr": round(sum(float(r["gold_mrr"]) for r in loc) / n_loc, 4) if n_loc else 0.0,
            "term_coverage": (
                round(sum(float(r["term_coverage"]) for r in items) / n, 4) if n else 0.0
            ),
            "first_chunk_ratio": (
                round(sum(float(r["first_chunk_ratio"]) for r in items) / n, 4) if n else 0.0
            ),
        }

    out = _agg(rows)
    if by_type is not None:
        out["by_type"] = {t: _agg(v) for t, v in by_type.items()}
    return out


# 句末标点后紧跟的引用（如 `render_answer` 输出的 `……。[1][2]`），切句前归属回前一句。
_TRAILING_CITE_RE = re.compile(r"([。！？])((?:\s*\[\d+\])+)")
_FACT_RE = re.compile(
    r"\d+\s*(?:个?工作日|天|日|个月|月|年|元|万元|%|份|联|次)"
    r"|应当|必须|不得|禁止|需|应"
    r"|以上|以下|超过|不超过|至少|不少于|以内"
)
_DISCOURSE_RE = re.compile(
    r"^(需要说明的是|需要指出的是|值得注意的是|综上|综上所述|以下|因此|所以|另外|此外"
    r"|如你需要|如需|请提供|请补充|建议|也就是说|换言之)"
    r"|本轮证据|证据(中|里)?(没有|未|不足)|资料未覆盖|需查阅|才能回答|未给出"
)
_HEDGE_RE = re.compile(
    r"证据不足|无法确定|无法确认|未提及|没有提及|未覆盖|资料未|无法回答|不足以|缺少|未说明|找不到"
)
_TAIL_CITE = re.compile(r"([。！？；])([ \t]*)((?:\[\d{1,3}\])+)")
_ONLY_CITE = re.compile(r"^[ \t]*(?:\[\d{1,3}\][ \t]*)+$")


def uncited_claims(answer: str, max_items: int = 5) -> list[str]:
    """挑出“像事实陈述但没有引用”的分句，供评测侧靶向抽检。"""
    if max_items <= 0:
        return []
    out: list[str] = []
    normalized = _TRAILING_CITE_RE.sub(r"\2\1", answer or "")
    for sent in re.split(r"[。！？\n]", normalized):
        if not sent.strip():
            continue
        parts = re.split(r"[，；]", sent)
        for i, part in enumerate(parts):
            s = re.sub(r"^[-*•]\s*|^\d+[.、)]\s*", "", part.strip()).strip()
            if not s or CITE_RE.search(s):
                continue
            if CITE_RE.search("，".join(parts[i + 1 :])):
                continue
            if _DISCOURSE_RE.search(s):
                continue
            if _FACT_RE.search(s):
                out.append(s[:60])
    return out[:max_items]


def _attach_citations(answer: str) -> str:
    """把紧跟句末标点或独占一行的引用标记归属回前一句，仅用于覆盖率统计。"""
    text = _TAIL_CITE.sub(r"\3\1\2", answer or "")
    merged: list[str] = []
    for line in text.split("\n"):
        if merged and _ONLY_CITE.match(line):
            merged[-1] += line.strip()
        else:
            merged.append(line)
    return "\n".join(merged)


def gen_signals(answer: str, n_evidence: int) -> dict[str, Any]:
    """从答案文本提取生成侧引用与 hedging 信号（供端到端评测报告汇总）。"""
    bad = bad_citations(answer, n_evidence)
    uncited = uncited_claims(answer, max_items=1000)
    lines = [s.strip() for s in re.split(r"[。！？；\n]", _attach_citations(answer)) if s.strip()]
    substantive = [
        s for s in lines if not s.startswith(("#", "**", "- [", "* [", "[")) and len(s) > 6
    ]
    cited = sum(1 for s in substantive if re.search(r"\[\d{1,3}\]", s))
    cites = re.findall(r"\[(\d{1,3})\]", answer or "")
    return {
        "n_bad_citations": len(bad),
        "citation_valid": not bad,
        "n_uncited_claims": len(uncited),
        "n_sentences": len(substantive),
        "cited_ratio": cited / len(substantive) if substantive else 0.0,
        "n_uncited_sentences": len(substantive) - cited,
        "n_citations": len(cites),
        "n_distinct_citations": len(set(cites)),
        "hedge": bool(_HEDGE_RE.search(answer or "")),
        "answer_chars": len(answer or ""),
    }
