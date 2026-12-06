"""evals/ 核心工具回归测试：JWT 探针、报告隔离复算、配额补齐与空输入护栏。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from evals import decomposition_eval, e2e_probe, graph_eval, group_docs_scan, retrieval_eval


class _JsonResp:
    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self) -> _JsonResp:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


class E2eProbeAuthTests(unittest.TestCase):
    def test_login_and_bearer_header_injection(self) -> None:
        with patch.object(
            e2e_probe.urllib.request,
            "urlopen",
            return_value=_JsonResp({"access_token": "tok-123"}),
        ) as opener:
            token = e2e_probe.login("alice", "Pass123456")
        self.assertEqual(token, "tok-123")
        req = opener.call_args.args[0]
        self.assertTrue(req.full_url.endswith("/api/auth/login"))

        with patch.object(
            e2e_probe.urllib.request,
            "urlopen",
            return_value=_JsonResp({}),
        ) as opener:
            e2e_probe.register("sid-1", token="tok-123")
        reg_req = opener.call_args.args[0]
        self.assertEqual(reg_req.get_header("Authorization"), "Bearer tok-123")

    def test_register_ignores_409_but_raises_400(self) -> None:
        err_409 = urllib.error.HTTPError(
            "http://127.0.0.1:8000/api/sessions",
            409,
            "Conflict",
            None,
            io.BytesIO(b""),  # type: ignore[arg-type]
        )
        with patch.object(e2e_probe.urllib.request, "urlopen", side_effect=err_409):
            e2e_probe.register("sid-dup")

        err_400 = urllib.error.HTTPError(
            "http://127.0.0.1:8000/api/sessions",
            400,
            "Bad Request",
            None,
            io.BytesIO(b""),  # type: ignore[arg-type]
        )
        with (
            patch.object(e2e_probe.urllib.request, "urlopen", side_effect=err_400),
            self.assertRaises(urllib.error.HTTPError),
        ):
            e2e_probe.register("bad-id")


class GraphEvalReevalIsolationTests(unittest.TestCase):
    def test_reeval_skips_e2e_reports_and_updates_legacy_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e2e_path = root / "graph_eval_e2e_xiaomi_test.json"
            e2e_orig = {"probe": "e2e", "rows": [{"answer": "测试 [1]", "errors": []}]}
            e2e_path.write_text(json.dumps(e2e_orig), encoding="utf-8")

            legacy_path = root / "graph_eval_sample.json"
            legacy_orig = {
                "quality": {"mean_cited_ratio": 0.0},
                "rows": [
                    {
                        "llm_error": False,
                        "failed": False,
                        "answer": "企业开立基本存款账户需提供营业执照。[1]",
                        "n_evidence": 1,
                    }
                ],
            }
            legacy_path.write_text(json.dumps(legacy_orig, ensure_ascii=False), encoding="utf-8")

            with patch("evals.graph_eval.C.REPORT_DIR", root):
                rc = graph_eval.reeval_reports()

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(e2e_path.read_text(encoding="utf-8")), e2e_orig)
            updated = json.loads(legacy_path.read_text(encoding="utf-8"))
            self.assertGreater(updated["quality"]["mean_cited_ratio"], 0.0)


class DecompositionQuotaTests(unittest.TestCase):
    def test_quota_fallback_fills_remaining_slots_across_overlapping_lists(self) -> None:
        # 两个列表前两项完全重叠，配额各取后已落入 seen，补齐循环必须跨过已选下标取满 5 条
        got = decomposition_eval._quota([["a", "b", "c", "d"], ["a", "b", "e"]], k=5)
        self.assertEqual(len(got), 5)
        self.assertEqual(set(got), {"a", "b", "c", "d", "e"})

    def test_quota_handles_empty_inputs(self) -> None:
        self.assertEqual(decomposition_eval._quota([], k=5), [])
        self.assertEqual(decomposition_eval._quota([["a"]], k=0), [])


class BoundaryGuardTests(unittest.TestCase):
    def test_group_docs_scan_uses_absolute_paths_and_handles_empty_rows(self) -> None:
        self.assertTrue(group_docs_scan.BENCH.is_absolute())
        self.assertTrue(group_docs_scan.OUT_MD.is_absolute())
        self.assertTrue(group_docs_scan.OUT_JSON.is_absolute())
        empty = group_docs_scan.agg([], "top5")
        self.assertEqual(empty["n"], 0)
        self.assertEqual(empty["recall"], 0.0)

    def test_retrieval_eval_render_report_handles_empty_tiers(self) -> None:
        text = retrieval_eval.render_report({"tiers": []})
        self.assertIn("无评测档位结果", text)


if __name__ == "__main__":
    unittest.main()
