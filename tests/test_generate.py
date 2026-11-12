"""generate 的 history 写入：失败轮留问题、空查询不留、正常轮存真实答案。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.infra.llm import LLMError
from src.workflow.nodes.generate import _NO_ANSWER, generate

CFG = {"configurable": {"channel_id": "stub"}}
QUESTION = "开户需要什么材料"


def _state(**kw) -> dict:
    base = {"question": QUESTION, "turn": 1, "attempts": 1, "trace": []}
    base.update(kw)
    return base


def _pack(n: int = 2) -> dict:
    return {
        "evidence": [
            {
                "doc_id": f"A{i}",
                "doc_title": "账户管理",
                "version": "V1",
                "status": "现行有效",
                "section": "材料",
                "content": "需营业执照",
                "score": 0.9,
                "rank": i,
            }
            for i in range(1, n + 1)
        ],
        "sources": [f"A{i}《账户管理》" for i in range(1, n + 1)],
    }


class GenerateHistoryTests(unittest.TestCase):
    def test_retrieval_error_keeps_question(self):
        out = generate(_state(verdict={"reason": "retrieval_error"}), CFG)
        self.assertEqual(out["status"], "retrieval_error")
        self.assertEqual(len(out["history"]), 1)
        self.assertEqual(out["history"][0]["question"], QUESTION)
        self.assertEqual(out["history"][0]["answer"], _NO_ANSWER)

    def test_empty_query_writes_no_history(self):
        out = generate(_state(question="   ", verdict={"reason": "empty_query"}), CFG)
        self.assertEqual(out["status"], "empty_query")
        self.assertNotIn("history", out)

    def test_generate_error_keeps_question_without_detail(self):
        with patch("src.workflow.nodes.generate.get_chat_model") as mock:
            mock.return_value.invoke.side_effect = LLMError("boom 内部细节")
            out = generate(_state(verdict={"sufficient": True}), CFG)
        self.assertEqual(out["status"], "generate_error")
        self.assertEqual(out["history"][0]["question"], QUESTION)
        self.assertEqual(out["history"][0]["answer"], _NO_ANSWER)
        self.assertNotIn("内部细节", out["history"][0]["answer"])

    def test_ok_keeps_real_answer_and_sources(self):
        out = generate(_state(pack=_pack(2), verdict={"sufficient": True}), CFG)
        self.assertEqual(out["status"], "ok")
        self.assertIn("[1]", out["history"][0]["answer"])
        self.assertEqual(out["history"][0]["sources"], ["A1《账户管理》", "A2《账户管理》"])


class UncitedClaimsTests(unittest.TestCase):
    """靶向抽检降噪：不能把已引用整句的碎片与话语标记算成无据断言。"""

    def _f(self, text: str) -> list[str]:
        from src.workflow.nodes.generate import _uncited_claims

        return _uncited_claims(text, max_items=20)

    def test_trailing_unsupported_clause_still_flagged(self):
        # 这是本函数存在的理由，降噪不能把它放过
        self.assertEqual(self._f("依据 [1]，办理前还应完成身份识别。"), ["办理前还应完成身份识别"])
        self.assertEqual(self._f("账户有效期为 3 年 [2]，超期应重新核验。"), ["超期应重新核验"])

    def test_citation_after_clause_not_flagged(self):
        # 引用挂在句末，前面分句属同一处已引用陈述
        self.assertEqual(self._f('A25 也明确"细则优先，成都适用A07" [2]。'), [])

    def test_semicolon_inside_quote_keeps_one_sentence(self):
        text = '依据：A19 明确"属地细则优先；在成都应适用A07" [3]。'
        self.assertEqual(self._f(text), [])

    def test_discourse_markers_not_flagged(self):
        for t in ("需要说明的是。", "如你需要，请提供对应部分的证据。", "综上所述。", "也就是说。"):
            self.assertEqual(self._f(t), [], t)

    def test_marker_dropped_but_following_assertion_flagged(self):
        # 话语标记本身不算断言，但其后的无据事实陈述仍要抓——降噪不能连坐
        self.assertEqual(self._f("需要说明的是，材料应当齐全。"), ["材料应当齐全"])
        self.assertEqual(self._f("1. 需要说明的是，应当先核验。"), ["应当先核验"])

    def test_markdown_bullet_marker_stripped(self):
        self.assertEqual(self._f("- 需要说明的是，本轮证据中没有给出材料清单。"), [])
        self.assertEqual(self._f("1. 需要说明的是，本轮证据未给出限额。"), [])

    def test_evidence_absence_meta_not_flagged(self):
        self.assertEqual(self._f("本轮证据中没有给出开户所需的具体材料清单。"), [])

    def test_genuine_uncited_claim_still_flagged(self):
        self.assertTrue(self._f("备案回执应可在线核验。"))

    def test_max_items_respected(self):
        from src.workflow.nodes.generate import _uncited_claims

        text = "。".join(f"第{i}项应当核验材料" for i in range(10))
        self.assertLessEqual(len(_uncited_claims(text, max_items=3)), 3)


if __name__ == "__main__":
    unittest.main()
