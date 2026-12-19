"""答案引用格式归一化与后置越界核验（零模型开销）。"""

from __future__ import annotations

import re

CITE_RE = re.compile(r"\[(\d+)\]")
_PREFIX_RE = re.compile(r"^(?:来源|证据|引文|依据)\s*")
_RANGE_RE = re.compile(r"^(\d+)\s*[-–~]\s*(\d+)$")
_CITE_INNER = (
    r"(?:(?:来源|证据|引文|依据)\s*)?"
    r"\d+(?:\s*(?:[-–~]|[,，、])\s*(?:(?:来源|证据|引文|依据)\s*)?\d+)*"
)
# 剥离模型偶发套在引用外的行内反引号（如 `[1]`、`[5][8]`、`[1] [2]`、`[1-3]`）。
_BACKTICK_CITE_RE = re.compile(rf"`\s*((?:(?:\[|【)\s*{_CITE_INNER}\s*(?:\]|】)\s*)+)`")
# 将全角、范围、带前缀或逗号分隔的引用（如 【1】、[1, 2]、[1-3]、[来源1]）统一改写为 [1][2]，
# 同时用负向前瞻避开 Markdown 链接 [1](url)。
_CITE_BRACKET_RE = re.compile(rf"(?:\[|【)\s*({_CITE_INNER})\s*(?:\]|】)(?!\()")
# 将紧邻的多个引用合并去重并升序排列（如 [1] [1] -> [1]、[3] [1] -> [1][3]）。
_ADJACENT_CITES_RE = re.compile(r"(\[\d+\](?:[ \t]*\[\d+\])+)")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MAX_RANGE_EXPAND = 10


def _expand_citation_part(raw_part: str) -> list[str]:
    """展开单个引文片段（支持单号、带前缀编号与合理范围 `a-b`）。"""
    cleaned = _PREFIX_RE.sub("", raw_part.strip())
    range_match = _RANGE_RE.match(cleaned)
    if range_match:
        start = int(range_match.group(1))
        end = int(range_match.group(2))
        if 1 <= start < end and end - start <= _MAX_RANGE_EXPAND:
            return [str(num) for num in range(start, end + 1)]
        return [range_match.group(1), range_match.group(2)]
    return [cleaned] if cleaned.isdigit() else []


def normalize_answer_citations(answer: str) -> str:
    """归一化引文格式（去反引号、展开范围/前缀/全角、合并紧邻重复）并清理多余空行。"""
    if not answer:
        return ""

    text = answer.replace("\r\n", "\n")
    text = _BACKTICK_CITE_RE.sub(lambda m: m.group(1).strip(), text)

    def _expand(match: re.Match[str]) -> str:
        nums: list[str] = []
        for part in re.split(r"[,，、]", match.group(1)):
            if part.strip():
                nums.extend(_expand_citation_part(part))
        return "".join(f"[{num}]" for num in nums) if nums else match.group(0)

    text = _CITE_BRACKET_RE.sub(_expand, text)

    def _dedupe_run(match: re.Match[str]) -> str:
        nums = sorted({int(x) for x in CITE_RE.findall(match.group(1))})
        return "".join(f"[{num}]" for num in nums)

    text = _ADJACENT_CITES_RE.sub(_dedupe_run, text)
    text = _TRAILING_SPACES_RE.sub("\n", text)
    text = _MULTI_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def bad_citations(answer: str, n_evidence: int) -> list[int]:
    """返回答案中超出 `1..n_evidence` 合法范围的引用编号（升序去重）。"""
    return sorted({int(x) for x in CITE_RE.findall(answer or "") if not 1 <= int(x) <= n_evidence})
