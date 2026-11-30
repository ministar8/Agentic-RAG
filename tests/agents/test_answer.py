"""结构化答案渲染与引用校验测试。"""

from __future__ import annotations

import unittest

from src.agents.answer import AnswerClaim, AnswerDraft, AnswerValidationError, render_answer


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

    def test_model_written_citation_rejected(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="结论 [1]。", evidence_ranks=[1])])
        with self.assertRaisesRegex(AnswerValidationError, "不得自行书写引用编号"):
            render_answer(draft, 1)

    def test_long_model_written_citation_rejected(self):
        draft = AnswerDraft(claims=[AnswerClaim(text="结论 [1000]。", evidence_ranks=[])])
        with self.assertRaisesRegex(AnswerValidationError, "不得自行书写引用编号"):
            render_answer(draft, 1)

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


if __name__ == "__main__":
    unittest.main()
