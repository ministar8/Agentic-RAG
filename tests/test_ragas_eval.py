"""RAGAS 同口径语义评测脚本离线单测（不联网、不计费）。"""

from __future__ import annotations

import unittest
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from evals.ragas_eval import (
    aggregate_ragas,
    build_contexts,
    judge_row,
    parse_judge_payload,
    render_markdown,
)


class _FakeJudgeChat(BaseChatModel):
    reply: str = (
        '{"faithfulness_total_claims": 4, "faithfulness_supported_claims": 3,'
        ' "faithfulness_unsupported_examples": ["未见条款"],'
        ' "correctness_tp": 3, "correctness_fn": 1, "correctness_fp": 0,'
        ' "correctness_contradictions": 0, "correctness_note": "覆盖核心结论，遗漏 1 项时限",'
        ' "context_recall_total_facts": 4, "context_recall_attributed_facts": 4}'
    )
    boom: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake-judge"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError("同步调用已移除")

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        if self.boom:
            raise RuntimeError("模拟网络超时")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


class RagasHelpersTests(unittest.TestCase):
    def test_parse_judge_payload_computes_deterministic_ratios(self):
        wrapped = (
            "```json\n"
            '{"faithfulness_total_claims": 5, "faithfulness_supported_claims": 4,'
            ' "faithfulness_unsupported_examples": ["超范围推论"],'
            ' "correctness_tp": 4, "correctness_fn": 1, "correctness_fp": 1,'
            ' "correctness_contradictions": 1, "correctness_note": "金额差一项",'
            ' "context_recall_total_facts": 5, "context_recall_attributed_facts": 4}\n'
            "```"
        )
        out = parse_judge_payload(wrapped)
        self.assertEqual(out["faithfulness"], 0.8)
        self.assertEqual(out["answer_correctness"], 0.8)
        self.assertEqual(out["answer_recall"], 0.8)
        self.assertEqual(out["answer_precision"], 0.8)
        self.assertEqual(out["context_recall"], 0.8)
        self.assertEqual(out["counts"]["contradictions"], 1)

    def test_parse_judge_payload_clamps_overflow_and_rejects_invalid_json(self):
        clamped = parse_judge_payload(
            '{"faithfulness_total_claims": 2, "faithfulness_supported_claims": 9,'
            ' "correctness_tp": 0, "correctness_fn": 2, "correctness_fp": 0,'
            ' "correctness_contradictions": 5,'
            ' "context_recall_total_facts": 2, "context_recall_attributed_facts": 5}'
        )
        self.assertEqual(clamped["faithfulness"], 1.0)
        self.assertEqual(clamped["context_recall"], 1.0)
        self.assertEqual(clamped["counts"]["contradictions"], 0)
        with self.assertRaises(ValueError):
            parse_judge_payload("完全不是 JSON")

    def test_build_contexts_prefers_evidence_and_falls_back_to_sources(self):
        chunks_by_doc: dict[str, list[dict[str, Any]]] = {
            "A15": [
                {"chunk_id": "A15#001", "version": "V1.0", "status": "现行有效", "text": "正文A"}
            ]
        }
        ev_text, ev_src, ev_n = build_contexts(
            {"evidence": [{"doc_id": "A09", "content": "精确切块"}], "sources": ["A15"]},
            chunks_by_doc,
        )
        self.assertEqual(ev_src, "evidence")
        self.assertEqual(ev_n, 1)
        self.assertIn("精确切块", ev_text)

        rec_text, rec_src, rec_n = build_contexts({"sources": ["A15《标题》"]}, chunks_by_doc)
        self.assertEqual(rec_src, "sources_reconstructed")
        self.assertEqual(rec_n, 1)
        self.assertIn("正文A", rec_text)


class RagasJudgeAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_judge_row_and_aggregate_and_render(self):
        chunks = {"A15": [{"chunk_id": "A15#001", "text": "环保回执须与开户主体一致。"}]}
        row = {
            "case_id": "HC001",
            "perturbation": "口语化",
            "question": "环保回执是旧名能先开吗？",
            "answer": "不能先开，必须一致。",
            "sources": ["A15"],
            "status": "ok",
            "citation_valid": True,
        }
        case = {
            "case_id": "HC001",
            "qtype": "基础事实",
            "expected_answer": "不能先开。企业名称必须一致。",
            "expected_doc_ids": ["A15"],
        }
        res = await judge_row(row, case, chunks, _FakeJudgeChat())
        self.assertTrue(res["ok"])
        self.assertEqual(res["context_source"], "sources_reconstructed")
        self.assertEqual(res["faithfulness"], 0.75)

        err_res = await judge_row(row, case, chunks, _FakeJudgeChat(boom=True))
        self.assertFalse(err_res["ok"])
        self.assertIn("RuntimeError", err_res["judge_error"])

        summary = aggregate_ragas([res, err_res])
        self.assertEqual(summary["n_total"], 2)
        self.assertEqual(summary["n_scored"], 1)
        self.assertEqual(summary["n_failed"], 1)
        md = render_markdown(
            {
                "evaluated_at": "2026-12-06 22:30:00",
                "source_report": "sample.json",
                "tested_channel": "xiaomi",
                "tested_model": "mimo-v2.6-flash",
                "judge_channel": "deepseek",
                "judge_model": "deepseek-flash",
                "elapsed_s": 1.2,
                "summary": summary,
                "rows": [res, err_res],
            }
        )
        self.assertIn("RAGAS 同口径语义质量评测报告", md)
        self.assertIn("文档级近似口径", md)
        self.assertIn("HC001", md)


if __name__ == "__main__":
    unittest.main()
