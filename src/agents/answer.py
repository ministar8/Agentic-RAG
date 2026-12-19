"""模型结构化答案契约：模型给出 claim 与证据编号，程序负责渲染引用。"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClaimKind = Literal["summary", "point", "note"]

# 拦截模型在 claim.text 中自行书写的引用编号（单号、逗号/顿号列表、区间及全角方括号），
# 避免越界或重复编号绕过 render_answer 直接透传给用户。
_MODEL_CITE_RE = re.compile(
    r"(?:\[\s*\d+(?:\s*[,，、\-~～]\s*\d+)*\s*\]|【\s*\d+(?:\s*[,，、\-~～]\s*\d+)*\s*】)"
)
CITE_RE = re.compile(r"\[(\d+)\]")
_NOTE_PREFIX_RE = re.compile(
    r"^(?:\*\*)?(?:说明|注意|提示|风险提示|补充说明|边界说明)\s*(?:\*\*)?\s*[：:]"
)


def bad_citations(answer: str, n_evidence: int) -> list[int]:
    """返回答案中超出 `1..n_evidence` 合法范围的引用编号（升序去重）。"""
    return sorted({int(x) for x in CITE_RE.findall(answer or "") if not 1 <= int(x) <= n_evidence})


class AnswerClaim(BaseModel):
    """一条结构化结论；支持分层小标题与提示块，引用编号由程序渲染。"""

    kind: ClaimKind = Field(
        default="point",
        description=(
            "条目类型：summary=一句话核心结论（置于开头），"
            "point=分点条款依据（建议配 heading 小标题），"
            "note=边界前提、例外情况或证据不足说明（渲染为引用提示块）。"
        ),
    )
    heading: str = Field(
        default="",
        description=(
            "可选简短小标题（4–16 字，如“苏州制造业场景”“支付限额与启用时点”）；"
            "summary 或单条简短回答可留空。"
        ),
    )
    text: str = Field(
        min_length=1,
        description=(
            "精炼结论正文（建议 1–3 句或用 `- ` 分条列举，关键结论/金额/时限可用 **加粗** 强调；"
            "不得自行书写 [编号] 引用标记）。"
        ),
    )
    evidence_ranks: list[int] = Field(
        default_factory=list,
        description="支持该结论的证据 rank；只能使用本轮实际返回的编号，无证据时留空。",
    )

    @field_validator("kind", mode="before")
    @classmethod
    def _normalize_kind(cls, value: object) -> str:
        """兼容空值或大小写差异，未知值退回 `point`。"""
        if not isinstance(value, str):
            return "point"
        clean = value.strip().lower()
        return clean if clean in ("summary", "point", "note") else "point"

    @field_validator("heading", mode="before")
    @classmethod
    def _normalize_heading(cls, value: object) -> str:
        """把 null 归一化为空串并去除首尾空白与多余井号。"""
        if value is None:
            return ""
        return str(value).strip().lstrip("#").strip()

    @field_validator("evidence_ranks", mode="before")
    @classmethod
    def _normalize_evidence_ranks(cls, value: object) -> object:
        """把 null 归一化为空列表，并拒绝布尔值被静默强转为 1 / 0 引用编号。"""
        if value is None:
            return []
        if isinstance(value, (list, tuple)) and any(isinstance(item, bool) for item in value):
            raise ValueError("evidence_ranks 不得包含布尔值")
        return value


class AnswerDraft(BaseModel):
    """policy 分支的最终结构化答案。"""

    claims: list[AnswerClaim] = Field(
        min_length=1,
        description=(
            "按“先总后分、必要时补说明”组织至少一条结论：复杂问题建议先给 1 条 summary 核心结论，"
            "再用带 heading 的多条 point 分点展开，最后用 note 补充前提或未覆盖边界。"
        ),
    )


class AnswerValidationError(ValueError):
    """结构化答案不满足证据引用契约。"""


def format_claim_prefix(kind: str, heading: str, text_preview: str = "") -> str:
    """生成单条 claim 的 Markdown 前缀，供 `render_answer` 与流式解析器共用。"""
    clean_heading = (heading or "").strip().lstrip("#").strip()
    if kind == "note":
        if clean_heading:
            return f"> **{clean_heading}**："
        if _NOTE_PREFIX_RE.match(text_preview.lstrip()):
            return "> "
        return "> **说明**："
    if clean_heading:
        return f"#### {clean_heading}\n\n"
    return ""


def render_answer(draft: AnswerDraft, n_evidence: int) -> str:
    """校验 claim 与 rank，并把结构化层级与证据编号渲染为最终 Markdown。"""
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
        prefix = format_claim_prefix(claim.kind, claim.heading, text)
        body = text.replace("\n", "\n> ") if claim.kind == "note" else text
        paragraphs.append(f"{prefix}{body}{citations}")
    return "\n\n".join(paragraphs)
