"""启动自检里的清理项：僵尸 `running` 并入报告，且永远不阻断启动。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from src.infra.llm import OpenAICompatibleChat
from src.services.health import _check_llm, _index_meta_count, preflight


def _patch_checks():
    """把五项外部检查换成桩，只留待测的清理项；不然会真连 Qdrant。"""
    return patch.multiple(
        "src.services.health",
        _check_qdrant=AsyncMock(return_value="ok"),
        _check_collection=AsyncMock(return_value="ok"),
        _check_embedding=AsyncMock(return_value="ok"),
        _check_rerank=AsyncMock(return_value="ok"),
        _check_llm=AsyncMock(return_value="ok"),
    )


class StaleRunsCleanupTests(unittest.IsolatedAsyncioTestCase):
    """`cleanup_stale` 是自检的第一项，结论进报告但不参与 strict 判定。"""

    async def test_unknown_provider_is_reported_without_crashing(self):
        """新增 provider 时自检不能抛 AttributeError，也不能把它误报成 stub。"""
        fake = FakeListChatModel(responses=["OK"])
        detail = await _check_llm(model_factory=lambda *_: fake)
        self.assertIn("未知客户端", detail)
        self.assertNotIn("stub", detail)

    async def test_cleanup_is_reported_as_advisory_check(self):
        calls = {"n": 0}

        def cleanup() -> int:
            calls["n"] += 1
            return 3

        with _patch_checks():
            checks = await preflight(strict=True, warmup=False, cleanup_stale=cleanup)

        first = checks[0]
        self.assertEqual(first.name, "runs")
        self.assertTrue(first.ok)
        self.assertFalse(first.blocking, "清理失败也不该把进程挡在门外")
        self.assertIn("3 条", first.detail)
        self.assertEqual(calls["n"], 1, "每次自检只清理一次")
        self.assertEqual([c.name for c in checks][:2], ["runs", "qdrant"], "清理排在最前")

    async def test_cleanup_failure_does_not_block_startup(self):
        def boom() -> int:
            raise RuntimeError("runs 表损坏")

        with _patch_checks():
            checks = await preflight(strict=True, warmup=False, cleanup_stale=boom)

        first = checks[0]
        self.assertFalse(first.ok)
        self.assertFalse(first.blocking, "非阻断项失败不能让 strict 抛 StartupError")
        self.assertEqual(first.log_detail, "RuntimeError: runs 表损坏")

    async def test_no_callback_means_no_runs_check(self):
        """HTTP 的按需自检不传回调：不该凭空多出一项。"""
        with _patch_checks():
            checks = await preflight(strict=True, warmup=False)
        self.assertEqual(
            [c.name for c in checks],
            ["qdrant", "collection", "embedding", "rerank", "llm"],
        )

    async def test_check_llm_probe_rejects_empty_response(self):
        client = OpenAICompatibleChat(
            model="test-model",
            base_url="http://localhost:1/v1",
            api_key=SecretStr("k"),
        )
        with (
            patch.object(
                OpenAICompatibleChat,
                "ainvoke",
                new=AsyncMock(return_value=AIMessage(content="   ")),
            ),
            self.assertRaisesRegex(RuntimeError, "空响应"),
        ):
            await _check_llm(probe=True, model_factory=lambda *_: client)

    def test_index_meta_non_dict_json_raises_runtime_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "index_meta.json"
            meta.write_text("[]", encoding="utf-8")
            with (
                patch("src.services.health.C.INDEX_META", meta),
                self.assertRaisesRegex(RuntimeError, "JSON 对象"),
            ):
                _index_meta_count()


if __name__ == "__main__":
    unittest.main()
