"""e2e_probe 的 SSE 采集与报告落盘测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals import e2e_probe


class _Response:
    def __init__(self, lines: list[str]) -> None:
        self._lines = [line.encode("utf-8") for line in lines]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def __iter__(self):
        return iter(self._lines)


class _FailingResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def __iter__(self):
        yield b"event: delta\n"
        yield 'data: {"text":"部分答案"}\n'.encode()
        raise TimeoutError("private detail")


def _done_payload() -> dict:
    return {
        "answer": "依据 [1] 办理。",
        "status": "ok",
        "sources": ["A01"],
        "evidence": [{"rank": 1, "doc_id": "A01", "content": "正文"}],
        "query": {"raw": "问题"},
        "trace": [{"node": "route", "turn": 1, "action": "policy"}],
        "meta": {"route": "policy"},
        "verdict": {"mode": "agent", "judge": "model"},
        "errors": [],
        "session_id": "t1",
    }


class AskTests(unittest.TestCase):
    def test_captures_full_evidence_trace_and_event_counts(self):
        payload = _done_payload()
        payload["evidence"].append(dict(payload["evidence"][0]))
        lines = [
            "event: delta",
            'data: {"text":"依据 [1] "}',
            "event: delta",
            'data: {"text":"办理。"}',
            "event: done",
            f"data: {json.dumps(payload, ensure_ascii=False)}",
        ]
        with patch.object(
            e2e_probe.urllib.request, "urlopen", return_value=_Response(lines)
        ) as opener:
            result = e2e_probe.ask("问题", "t1", "xiaomi", "mimo", timeout=600)
        self.assertEqual(opener.call_args.kwargs["timeout"], 600)
        self.assertEqual(result["answer"], "依据 [1] 办理。")
        self.assertEqual(result["evidence"], payload["evidence"])
        self.assertEqual(result["n_unique_evidence"], 1)
        self.assertEqual(result["n_duplicate_evidence"], 1)
        self.assertEqual(result["evidence_chars"], 4)
        self.assertEqual(result["trace"], payload["trace"])
        self.assertEqual(result["event_counts"], {"delta": 2, "done": 1})
        self.assertEqual(set(result["done_keys"]), set(payload))
        self.assertEqual(result["n_delta_frames"], 2)
        self.assertFalse(result["answer_from_done"])
        self.assertIsNotNone(result["ttft_s"])

    def test_midstream_failure_preserves_partial_answer(self):
        with patch.object(e2e_probe.urllib.request, "urlopen", return_value=_FailingResponse()):
            result = e2e_probe.ask("问题", "t1", "xiaomi", "mimo")
        self.assertFalse(result["probe_completed"])
        self.assertEqual(result["answer"], "部分答案")
        self.assertEqual(result["n_delta_frames"], 1)
        self.assertIsNotNone(result["ttft_s"])
        self.assertEqual(result["errors"][0]["type"], "PROBE_ERROR")
        self.assertNotIn("private detail", result["errors"][0]["message"])

    def test_zero_citation_is_out_of_range(self):
        payload = _done_payload()
        payload["answer"] = "结论 [0]。"
        lines = ["event: done", f"data: {json.dumps(payload, ensure_ascii=False)}"]
        with patch.object(e2e_probe.urllib.request, "urlopen", return_value=_Response(lines)):
            result = e2e_probe.ask("问题", "t1", "xiaomi", "mimo")
        self.assertTrue(result["citation_out_of_range"])

    def test_done_answer_fallback_and_sse_error_are_preserved(self):
        payload = _done_payload()
        payload["answer"] = "固定回复"
        payload["evidence"] = []
        error = {"type": "INTERNAL_ERROR", "message": "失败", "request_id": "rid"}
        lines = [
            "event: error",
            f"data: {json.dumps(error, ensure_ascii=False)}",
            "event: done",
            f"data: {json.dumps(payload, ensure_ascii=False)}",
        ]
        with patch.object(e2e_probe.urllib.request, "urlopen", return_value=_Response(lines)):
            result = e2e_probe.ask("你好", "t1", "xiaomi", "mimo")
        self.assertEqual(result["answer"], "固定回复")
        self.assertTrue(result["answer_from_done"])
        self.assertIsNone(result["ttft_s"])
        self.assertEqual(result["sse_errors"], [error])
        self.assertEqual(result["errors"], [error])


class SummaryTests(unittest.TestCase):
    @staticmethod
    def _row(
        answer: str,
        *,
        status: str | None,
        errors: list[dict],
        out_of_range: bool,
        ttft_s: float | None = None,
        n_delta_frames: int = 0,
    ) -> dict:
        return {
            "answer": answer,
            "answer_chars": len(answer),
            "status": status,
            "errors": errors,
            "citation_out_of_range": out_of_range,
            "elapsed_s": 1.0,
            "ttft_s": ttft_s,
            "n_citations": 1,
            "cited_ratio": 1.0,
            "hedge": False,
            "n_duplicate_evidence": 0,
            "evidence_chars": 10,
            "verdict": {},
            "answer_from_done": bool(answer) and n_delta_frames == 0,
            "n_delta_frames": n_delta_frames,
        }

    def test_failed_answered_rows_stay_in_citation_denominator(self):
        rows = [
            self._row("结论 [1]。", status="ok", errors=[], out_of_range=False),
            self._row(
                "结论 [9]。",
                status="citation_invalid",
                errors=[{"type": "ANSWER_VALIDATION_ERROR"}],
                out_of_range=True,
            ),
            self._row("", status=None, errors=[{"type": "INTERNAL_ERROR"}], out_of_range=False),
        ]
        summary = e2e_probe.summarize(rows)
        self.assertEqual(summary["n_total"], 3)
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["n_failed"], 2)
        self.assertEqual(summary["n_answered"], 2)
        self.assertEqual(summary["citation_valid_rate"], 0.5)
        self.assertEqual(summary["n_citation_invalid"], 1)
        self.assertEqual(summary["status_counts"], {"citation_invalid": 1, "error": 1, "ok": 1})
        self.assertEqual(summary["n_done_only"], 2)
        self.assertEqual(summary["n_ttft_measured"], 0)
        self.assertIsNone(summary["ttft_s"])

    def test_ttft_only_counts_rows_with_delta_frames(self):
        rows = [
            self._row(
                "流式答案 [1]。",
                status="ok",
                errors=[],
                out_of_range=False,
                ttft_s=1.2,
                n_delta_frames=1,
            ),
            self._row("完整答案 [1]。", status="ok", errors=[], out_of_range=False),
        ]
        summary = e2e_probe.summarize(rows)
        self.assertEqual(summary["n_streamed"], 1)
        self.assertEqual(summary["n_ttft_measured"], 1)
        self.assertEqual(summary["ttft_s"], {"mean": 1.2, "median": 1.2, "max": 1.2})

    def test_all_failed_rows_are_counted_without_answer_metrics(self):
        rows = [self._row("", status=None, errors=[{"type": "INTERNAL_ERROR"}], out_of_range=False)]
        summary = e2e_probe.summarize(rows)
        self.assertEqual(summary["n_total"], 1)
        self.assertEqual(summary["n_failed"], 1)
        self.assertEqual(summary["n_answered"], 0)
        self.assertEqual(summary["citation_valid_rate"], 0.0)
        self.assertEqual(summary["status_counts"], {"error": 1})
        self.assertEqual(summary["n_ttft_measured"], 0)
        self.assertIsNone(summary["ttft_s"])


class ReevalTests(unittest.TestCase):
    def test_reeval_preserves_old_summary_and_is_idempotent(self):
        rows = [
            SummaryTests._row("结论 [1]。", status="ok", errors=[], out_of_range=False),
            SummaryTests._row(
                "结论 [9]。",
                status="citation_invalid",
                errors=[{"type": "ANSWER_VALIDATION_ERROR"}],
                out_of_range=True,
            ),
        ]
        rows[0]["ttft_s"] = 0.0
        old_summary = {"n": 1, "citation_valid_rate": 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "graph_eval_e2e_test.json"
            path.write_text(
                json.dumps(
                    {"probe": "e2e", "summary": old_summary, "rows": rows},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch.object(e2e_probe, "OUT_DIR", out):
                self.assertEqual(e2e_probe.reeval_reports(), 0)
                first = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(e2e_probe.reeval_reports(), 0)
                second = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(first["summary_outdated"], old_summary)
        self.assertEqual(first["summary"]["citation_valid_rate"], 0.5)
        self.assertEqual(first["summary"]["summary_version"], e2e_probe.SUMMARY_VERSION)
        self.assertEqual(first["n_attempted"], 2)
        self.assertEqual(first["n_completed"], 2)
        self.assertIsNone(first["rows"][0]["ttft_s"])
        self.assertIsNone(first["summary"]["ttft_s"])
        self.assertEqual(first["summary"]["n_ttft_measured"], 0)
        self.assertEqual(second, first)


class ReportTests(unittest.TestCase):
    def test_request_failure_does_not_abort_remaining_cases(self):
        payload = _done_payload()
        lines = ["event: done", f"data: {json.dumps(payload, ensure_ascii=False)}"]
        cases = [
            {"case_id": "X1", "question": "超时题"},
            {"case_id": "X2", "question": "完成题"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (
                patch.object(e2e_probe, "OUT_DIR", out),
                patch.object(e2e_probe, "pick", return_value=cases),
                patch.object(e2e_probe, "register"),  # 登记会话走另一个 urlopen，这里只测问答
                patch.object(
                    e2e_probe.urllib.request,
                    "urlopen",
                    side_effect=[TimeoutError("private detail"), _Response(lines)],
                ),
            ):
                code = e2e_probe.main(["--cases", "X1,X2", "--tag", "partial"])
            report = json.loads(
                (out / "graph_eval_e2e_xiaomi_mimo-v2.6-flash_partial.json").read_text(
                    encoding="utf-8"
                )
            )
        self.assertEqual(code, 0)
        self.assertEqual(report["n_attempted"], 2)
        self.assertEqual(report["n_completed"], 1)
        self.assertEqual(report["rows"][0]["probe_completed"], False)
        self.assertEqual(report["rows"][0]["status"], None)
        self.assertNotIn("private detail", report["rows"][0]["errors"][0]["message"])
        self.assertEqual(report["rows"][1]["probe_completed"], True)
        self.assertIsNone(report["rows"][1]["ttft_s"])
        self.assertEqual(report["summary"]["n_completed"], 1)
        self.assertEqual(report["summary"]["n_failed"], 1)
        self.assertEqual(report["summary"]["n_ttft_measured"], 0)
        self.assertIsNone(report["summary"]["ttft_s"])

    def test_main_writes_full_rows_with_tag_and_reused_thread(self):
        payload = _done_payload()
        lines = [
            "event: delta",
            'data: {"text":"依据 [1] 办理。"}',
            "event: done",
            f"data: {json.dumps(payload, ensure_ascii=False)}",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (
                patch.object(e2e_probe, "OUT_DIR", out),
                patch.object(
                    e2e_probe, "pick", return_value=[{"case_id": "X", "question": "问题"}]
                ),
                patch.object(e2e_probe.urllib.request, "urlopen", return_value=_Response(lines)),
            ):
                code = e2e_probe.main(
                    ["--cases", "X", "--tag", "run1", "--session-id", "t1", "--timeout", "600"]
                )
            self.assertEqual(code, 0)
            path = out / "graph_eval_e2e_xiaomi_mimo-v2.6-flash_run1.json"
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["timeout_s"], 600)
        self.assertEqual(report["rows"][0]["session_id"], "t1")
        self.assertEqual(report["rows"][0]["evidence"], payload["evidence"])
        self.assertEqual(report["rows"][0]["trace"], payload["trace"])
        self.assertEqual(report["summary"]["status_counts"], {"ok": 1})
        self.assertEqual(report["summary"]["n_ttft_measured"], 1)
        self.assertIsNotNone(report["summary"]["ttft_s"])


if __name__ == "__main__":
    unittest.main()
