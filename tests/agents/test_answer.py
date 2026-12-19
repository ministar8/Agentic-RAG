"""答案引用格式归一化与越界核验测试。"""

from __future__ import annotations

import unittest

from src.agents.answer import bad_citations, normalize_answer_citations


class CitationNormalizationTests(unittest.TestCase):
    def test_normalizes_fullwidth_and_comma_grouped_citations(self):
        self.assertEqual(
            normalize_answer_citations("需提交营业执照【1】与身份证件 [1, 2] 及印鉴[1、3]。"),
            "需提交营业执照[1]与身份证件 [1][2] 及印鉴[1][3]。",
        )

    def test_strips_accidental_backticks_around_citations(self):
        self.assertEqual(
            normalize_answer_citations(
                "变更资料须及时更新`[5][8]`，并重新定位`[2]`、`[1] [3]`与`[1, 3]`。"
            ),
            "变更资料须及时更新[5][8]，并重新定位[2]、[1][3]与[1][3]。",
        )

    def test_expands_ranges_prefixed_citations_and_dedupes_adjacent_runs(self):
        self.assertEqual(
            normalize_answer_citations("核心材料见[1-3]、[来源 4] 与 [证据5] [2] [2]。"),
            "核心材料见[1][2][3]、[4] 与 [2][5]。",
        )
        self.assertEqual(
            normalize_answer_citations(
                "参见【2–4】与 `[1~3]`，以及[参考链接](https://example.com)。"
            ),
            "参见[2][3][4]与 [1][2][3]，以及[参考链接](https://example.com)。",
        )

    def test_cleans_excessive_blank_lines_and_preserves_out_of_range_for_validation(self):
        normalized = normalize_answer_citations("第一段 [1-5]。  \n\n\n\n第二段 [9]。")
        self.assertEqual(normalized, "第一段 [1][2][3][4][5]。\n\n第二段 [9]。")
        self.assertEqual(bad_citations(normalized, 3), [4, 5, 9])

    def test_preserves_plain_text_and_handles_empty(self):
        self.assertEqual(normalize_answer_citations(""), "")
        self.assertEqual(normalize_answer_citations("  纯文本答案  "), "纯文本答案")


class BadCitationsTests(unittest.TestCase):
    def test_bad_citations_rejects_four_digit_rank(self):
        self.assertEqual(bad_citations("结论 [1000]。", 491), [1000])

    def test_bad_citations_deduplicates_and_sorts(self):
        self.assertEqual(bad_citations("[9] [2] [9] [0]", 2), [0, 9])

    def test_bad_citations_accepts_valid_range(self):
        self.assertEqual(bad_citations("[1] [2]", 2), [])


if __name__ == "__main__":
    unittest.main()
