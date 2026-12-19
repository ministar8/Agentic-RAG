"""答案引用格式归一化与后置越界核验（零模型开销）。"""

from __future__ import annotations

import re

CITE_RE = re.compile(r"\[(\d+)\]")
# 剥离模型偶发套在引用外的行内反引号（如 `[1]`、`[5][8]`、`[1, 2]`），避免前端渲染成代码块。
_BACKTICK_CITE_RE = re.compile(r"`((?:(?:\[|【)\s*\d+(?:\s*[,，、]\s*\d+)*\s*(?:\]|】))+)`")
# 将常见全角/合并引用（如 【1】、[1, 2]、[1、2]）归一化为标准 [1][2]，
# 让前端内联角标解析与 bad_citations 后置核验使用同一格式。
_MULTI_CITE_RE = re.compile(r"(?:\[|【)\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*(?:\]|】)")


def normalize_answer_citations(answer: str) -> str:
    """剥离引用外反引号并将全角或逗号分隔的证据引用统一改写为连续的 `[n]` 标记。"""
    if not answer:
        return ""

    unquoted = _BACKTICK_CITE_RE.sub(r"\1", answer)

    def _expand(match: re.Match[str]) -> str:
        nums = [part.strip() for part in re.split(r"[,，、]", match.group(1)) if part.strip()]
        return "".join(f"[{num}]" for num in nums)

    return _MULTI_CITE_RE.sub(_expand, unquoted).strip()


def bad_citations(answer: str, n_evidence: int) -> list[int]:
    """返回答案中超出 `1..n_evidence` 合法范围的引用编号（升序去重）。"""
    return sorted({int(x) for x in CITE_RE.findall(answer or "") if not 1 <= int(x) <= n_evidence})
