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


if __name__ == "__main__":
    unittest.main()
