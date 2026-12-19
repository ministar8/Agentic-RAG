"""结构化答案渲染与引用校验测试。"""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.agents.answer import (
    AnswerClaim,
    AnswerDraft,
    AnswerValidationError,
    bad_citations,
    render_answer,
)


class RenderAnswerTests(unittest.TestCase):
    def test_renders_valid_ranks_once_in_order(self):
        draft = AnswerDraft(
            claims=[
                AnswerClaim(text="第一条结论。", evidence_ranks=[2, 1, 2]),
                AnswerClaim(text="第二条结论。", evidence_ranks=[]),
            ]
        )
        self.assertEqual(render_answer(draft, 2), "第一条结论。[2][1]\n\n第二条结论。")

    def test_out_of_range_rank_rejected(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="结论。", evidence_ranks=[3])])
        with self.assertRaisesRegex(AnswerValidationError, "引用越界"):
            render_answer(draft, 2)

    def test_zero_evidence_rejects_rank_with_clear_message(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="结论。", evidence_ranks=[1])])
        with self.assertRaisesRegex(AnswerValidationError, "当前无可用证据"):
            render_answer(draft, 0)

    def test_model_written_citation_rejected(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="结论 [1]。", evidence_ranks=[1])])
        with self.assertRaisesRegex(AnswerValidationError, "不得自行书写引用编号"):
            render_answer(draft, 1)

    def test_long_model_written_citation_rejected(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="结论 [1000]。", evidence_ranks=[])])
        with self.assertRaisesRegex(AnswerValidationError, "不得自行书写引用编号"):
            render_answer(draft, 1)

    def test_multi_range_and_fullwidth_model_written_citations_rejected(self):
        for bad_text in (
            "根据规定 [1, 2] 办理。",
            "根据规定 [1, 9] 办理。",
            "根据规定 [1-3] 办理。",
            "根据规定 [1、2] 办理。",
            "根据规定【1】办理。",
        ):
            with self.subTest(bad_text=bad_text):
                draft = AnswerDraft(claims=[AnswerClaim(text=bad_text, evidence_ranks=[1])])
                with self.assertRaisesRegex(AnswerValidationError, "不得自行书写引用编号"):
                    render_answer(draft, 2)

    def test_bool_evidence_ranks_and_n_evidence_rejected(self):
        with self.assertRaises(ValidationError):
            AnswerClaim.model_validate({"text": "结论。", "evidence_ranks": [True]})
        # 仍兼容弱模型偶发输出数字字符串
        coerced = AnswerClaim.model_validate({"text": "结论。", "evidence_ranks": ["1"]})
        self.assertEqual(coerced.evidence_ranks, [1])

        bypassed = AnswerDraft.model_construct(
            claims=[AnswerClaim.model_construct(text="结论。", evidence_ranks=[True])]
        )
        with self.assertRaisesRegex(AnswerValidationError, "布尔值"):
            render_answer(bypassed, 1)
        valid = AnswerDraft(claims=[AnswerClaim(text="结论。", evidence_ranks=[1])])
        with self.assertRaisesRegex(AnswerValidationError, "布尔值"):
            render_answer(valid, True)  # type: ignore[arg-type]

    def test_blank_claim_rejected(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="   ", evidence_ranks=[])])
        with self.assertRaisesRegex(AnswerValidationError, "claim 为空"):
            render_answer(draft, 0)


class SchemaTests(unittest.TestCase):
    def test_structured_schema_describes_claim_and_evidence_contract(self):
        schema = AnswerDraft.model_json_schema()
        claims = schema["properties"]["claims"]
        claim_fields = schema["$defs"]["AnswerClaim"]["properties"]
        self.assertTrue(claims["description"])
        self.assertTrue(claim_fields["text"]["description"])
        self.assertTrue(claim_fields["evidence_ranks"]["description"])


class BadCitationsTests(unittest.TestCase):
    def test_bad_citations_rejects_four_digit_rank(self):
        self.assertEqual(bad_citations("结论 [1000]。", 491), [1000])

    def test_bad_citations_deduplicates_and_sorts(self):
        self.assertEqual(bad_citations("[9] [2] [9] [0]", 2), [0, 9])

    def test_bad_citations_accepts_valid_range(self):
        self.assertEqual(bad_citations("[1] [2]", 2), [])

    def test_claim_accepts_null_evidence_ranks_and_still_rejects_bool(self):
        claim = AnswerClaim.model_validate(
            {"kind": None, "heading": None, "text": "无证据说明。", "evidence_ranks": None}
        )
        self.assertEqual(claim.kind, "point")
        self.assertEqual(claim.heading, "")
        self.assertEqual(claim.evidence_ranks, [])
        with self.assertRaises(ValueError):
            AnswerClaim.model_validate({"text": "结论。", "evidence_ranks": [True]})


if __name__ == "__main__":
    unittest.main()
