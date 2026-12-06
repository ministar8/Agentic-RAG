"""引用指标测试：bad_citations / uncited_claims 与证据渲染。"""

from __future__ import annotations

import unittest

from src.agents.metrics import bad_citations, uncited_claims
from src.agents.metrics import render_evidence as render_metric_evidence
from tests.agents._fakes import PACK


class MetricsTests(unittest.TestCase):
    def test_bad_citations_rejects_four_digit_rank(self):
        self.assertEqual(bad_citations("结论 [1000]。", 491), [1000])

    def test_bad_citations_deduplicates_and_sorts(self):
        self.assertEqual(bad_citations("[9] [2] [9] [0]", 2), [0, 9])

    def test_bad_citations_accepts_valid_range(self):
        self.assertEqual(bad_citations("[1] [2]", 2), [])

    def test_uncited_claims_flags_factual_clause_without_citation(self):
        self.assertEqual(uncited_claims("必须提交营业执照。"), ["必须提交营业执照"])

    def test_uncited_claims_skips_cited_or_discourse_clauses(self):
        answer = "必须提交营业执照 [1]。证据不足时应补充材料。"
        self.assertEqual(uncited_claims(answer), [])

    def test_uncited_claims_respects_limit(self):
        answer = "必须提交营业执照。必须核验身份。必须提供申请表。"
        self.assertEqual(uncited_claims(answer, max_items=1), ["必须提交营业执照"])

    def test_uncited_claims_accepts_post_punctuation_citations_from_render_answer(self):
        self.assertEqual(uncited_claims("必须提交营业执照。[1][2]\n\n应核验法人身份。[3]"), [])
        self.assertEqual(
            uncited_claims("必须提交营业执照。另外应当提供公章。[2]"),
            ["必须提交营业执照"],
        )

    def test_uncited_claims_non_positive_max_items_returns_empty(self):
        self.assertEqual(uncited_claims("必须提交营业执照。", max_items=0), [])
        self.assertEqual(uncited_claims("必须提交营业执照。", max_items=-1), [])

    def test_render_evidence_empty_and_numbered(self):
        self.assertEqual(render_metric_evidence([]), "（无）")
        rendered = render_metric_evidence(PACK["evidence"])
        self.assertIn("[1] doc_id=A09", rendered)
        self.assertIn("需营业执照", rendered)


if __name__ == "__main__":
    unittest.main()
