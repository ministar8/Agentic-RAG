"""模型结构化答案契约：模型给出 claim 与证据编号，程序负责渲染引用。"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

# 拦截模型在 claim.text 中自行书写的引用编号（单号、逗号/顿号列表、区间及全角方括号），
# 避免越界或重复编号绕过 render_answer 直接透传给用户。
_MODEL_CITE_RE = re.compile(
    r"(?:\[\s*\d+(?:\s*[,，、\-~～]\s*\d+)*\s*\]|【\s*\d+(?:\s*[,，、\-~～]\s*\d+)*\s*】)"
)


class AnswerClaim(BaseModel):
    """一条结论；text 不包含引用标记，编号由程序渲染。"""

    text: str = Field(
        min_length=1,
        description="一条直接回答用户问题的结论，不得自行书写 [编号] 引用标记。",
    )
    evidence_ranks: list[int] = Field(
        default_factory=list,
        description="支持该结论的证据 rank；只能使用本轮实际返回的编号，无证据时留空。",
    )

    @field_validator("evidence_ranks", mode="before")
    @classmethod
    def _reject_bool_ranks(cls, value: object) -> object:
        """拒绝 JSON / Python 布尔值被静默强转为 1 / 0 引用编号。"""
        if isinstance(value, (list, tuple)) and any(isinstance(item, bool) for item in value):
            raise ValueError("evidence_ranks 不得包含布尔值")
        return value


class AnswerDraft(BaseModel):
    """policy 分支的最终结构化答案。"""

    claims: list[AnswerClaim] = Field(
        min_length=1,
        description="按回答顺序列出至少一条结论，并为每条结论单独标注依据。",
    )


class AnswerValidationError(ValueError):
    """结构化答案不满足证据引用契约。"""


def render_answer(draft: AnswerDraft, n_evidence: int) -> str:
    """校验 claim 与 rank，并把证据编号渲染到结论末尾。"""
    if isinstance(n_evidence, bool) or n_evidence < 0:
        raise AnswerValidationError("证据数量不能为负数或布尔值")
    if not draft.claims:
        raise AnswerValidationError("答案必须至少包含一条 claim")

    paragraphs: list[str] = []
    for index, claim in enumerate(draft.claims, start=1):
        text = claim.text.strip()
        if not text:
            raise AnswerValidationError(f"第 {index} 条 claim 为空")
        if _MODEL_CITE_RE.search(text):
            raise AnswerValidationError(f"第 {index} 条 claim 不得自行书写引用编号")
        if any(isinstance(rank, bool) for rank in claim.evidence_ranks):
            raise AnswerValidationError(f"第 {index} 条 claim 引用编号不能为布尔值")
        invalid = sorted({rank for rank in claim.evidence_ranks if not 1 <= rank <= n_evidence})
        if invalid:
            if n_evidence == 0:
                raise AnswerValidationError(
                    f"第 {index} 条 claim 引用越界：{invalid}，当前无可用证据"
                    "（evidence_ranks 必须为空）"
                )
            raise AnswerValidationError(
                f"第 {index} 条 claim 引用越界：{invalid}，合法范围 1..{n_evidence}"
            )
        ranks = list(dict.fromkeys(claim.evidence_ranks))
        citations = "".join(f"[{rank}]" for rank in ranks)
        paragraphs.append(f"{text}{citations}")
    return "\n\n".join(paragraphs)
