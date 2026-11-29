"""infra 外部客户端的契约测试（M5 重排 index 校验 / M6 编码重试分类）。

全部用假 urlopen，不连 TEI、不产生网络请求。
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from src.infra import embeddings as emb
from src.infra import reranker as rr


class RerankIndexTests(unittest.TestCase):
    """index 必须是 0..n-1 的排列，否则静默污染排序。"""

    def _run(self, items: list[dict]) -> list[float]:
        fake = _FakeAsyncClient(_FakeResponse(payload=items))
        with patch.object(rr.httpx, "AsyncClient", return_value=fake):
            return asyncio.run(rr.arerank_scores("q", ["a", "b", "c"]))

    def test_valid_permutation(self):
        self.assertEqual(
            self._run(
                [{"index": 0, "score": 0.1}, {"index": 1, "score": 0.2}, {"index": 2, "score": 0.3}]
            ),
            [0.1, 0.2, 0.3],
        )

    def test_shuffled_index_restores_order(self):
        self.assertEqual(
            self._run(
                [{"index": 2, "score": 0.3}, {"index": 0, "score": 0.1}, {"index": 1, "score": 0.2}]
            ),
            [0.1, 0.2, 0.3],
        )

    def test_negative_index_rejected(self):
        # 旧实现会走 Python 负索引写到最后一个槽
        with self.assertRaises(rr.RerankError):
            self._run(
                [
                    {"index": -1, "score": 0.9},
                    {"index": 1, "score": 0.2},
                    {"index": 2, "score": 0.3},
                ]
            )

    def test_duplicate_index_rejected(self):
        # 旧实现会留一个默认 0.0
        with self.assertRaises(rr.RerankError):
            self._run(
                [{"index": 0, "score": 0.9}, {"index": 0, "score": 0.2}, {"index": 2, "score": 0.3}]
            )

    def test_out_of_range_rejected(self):
        with self.assertRaises(rr.RerankError):
            self._run(
                [{"index": 0, "score": 0.1}, {"index": 1, "score": 0.2}, {"index": 9, "score": 0.3}]
            )

    def test_float_index_rejected(self):
        # 旧实现 int(1.9) 截断成 1
        with self.assertRaises(rr.RerankError):
            self._run(
                [
                    {"index": 0, "score": 0.1},
                    {"index": 1.9, "score": 0.2},
                    {"index": 2, "score": 0.3},
                ]
            )

    def test_missing_index_leaves_no_silent_zero(self):
        with self.assertRaises(rr.RerankError):
            self._run(
                [{"index": 0, "score": 0.1}, {"index": 0, "score": 0.2}, {"index": 1, "score": 0.3}]
            )

    def test_non_finite_score_rejected(self):
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(rr.RerankError):
                self._run(
                    [
                        {"index": 0, "score": bad},
                        {"index": 1, "score": 0.2},
                        {"index": 2, "score": 0.3},
                    ]
                )

    def test_empty_texts_short_circuits(self):
        self.assertEqual(asyncio.run(rr.arerank_scores("q", [])), [])


class _FakeResponse:
    """足够的 httpx.Response 替身：`_apost` 只读 status_code / text / json()。"""

    def __init__(self, status_code: int = 200, body: bytes = b"", payload=None) -> None:
        self.status_code = status_code
        self.content = body
        self.text = body.decode("utf-8", "replace")
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise json.JSONDecodeError("not json", self.text, 0)
        return self._payload


class _FakeAsyncClient:
    """只实现 `post()` 与 async 上下文协议：重试循环在 `aembed_texts`，分类在 `_apost`。"""

    def __init__(self, side_effect) -> None:
        self._side_effect = side_effect
        self.calls = 0

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    async def post(self, url: str, json: dict | None = None) -> _FakeResponse:
        self.calls += 1
        item = self._side_effect
        if isinstance(item, list):
            item = item[min(self.calls - 1, len(item) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


def _ok_body() -> _FakeResponse:
    return _FakeResponse(payload=[[0.1] * emb.C.EMBEDDING_DIM])


class EmbeddingRetryTests(unittest.TestCase):
    """4xx 不重试、429/5xx/网络错误重试；一切失败都翻译成 EmbeddingError。"""

    def setUp(self):
        p = patch.object(emb.asyncio, "sleep", new=unittest.mock.AsyncMock())
        p.start()
        self.addCleanup(p.stop)

    def _call(self, side_effect, texts=None, *, probe: bool = False):
        fake = _FakeAsyncClient(side_effect)
        with patch.object(emb.httpx, "AsyncClient", return_value=fake):
            try:
                if probe:
                    asyncio.run(emb.aserved_norm_probe())
                else:
                    asyncio.run(emb.aembed_texts(texts or ["a"], retries=2))
            finally:
                self.calls = fake.calls

    def test_400_not_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(status_code=400, body=b"bad request"))
        self.assertEqual(self.calls, 1, "4xx 属配置/请求错误，重试只是白等")

    def test_404_not_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(status_code=404, body=b"missing"))
        self.assertEqual(self.calls, 1)

    def test_429_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(status_code=429, body=b"rate limit"))
        self.assertEqual(self.calls, 3)

    def test_500_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(status_code=503, body=b"unavailable"))
        self.assertEqual(self.calls, 3)

    def test_network_error_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(httpx.ConnectError("refused"))
        self.assertEqual(self.calls, 3)

    def test_read_timeout_translated_not_bare(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(httpx.ReadTimeout("read timed out"))
        self.assertEqual(self.calls, 3)

    def test_non_json_body_translated(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(body=b"<html>not json</html>"))
        self.assertEqual(self.calls, 1)

    def test_ragged_rows_translated(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(payload=[[0.1, 0.2], [0.3]]))
        self.assertEqual(self.calls, 1)

    def test_non_list_row_translated(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(payload=[{"vec": [0.1]}]))
        self.assertEqual(self.calls, 1)

    def test_transient_then_success(self):
        fake = _FakeAsyncClient([_FakeResponse(status_code=503, body=b"busy"), _ok_body()])
        with patch.object(emb.httpx, "AsyncClient", return_value=fake):
            out = asyncio.run(emb.aembed_texts(["a"], retries=2))
        self.assertEqual(fake.calls, 2)
        self.assertEqual(out.shape, (1, emb.C.EMBEDDING_DIM))

    def test_probe_translates_transient(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(status_code=503, body=b"busy"), probe=True)


class EmbeddingBatchPolicyTests(unittest.TestCase):
    """批大小与重试次数只在**调用时**从 settings 取，不冻结在函数签名里。

    写成默认参数（`batch_size: int = C.EMBED_BATCH_SIZE`）时，改 `.env` 或 patch
    `C.EMBED_BATCH_SIZE` 对已导入的模块完全无效——这类「改了配置没反应」的故障
    没有报错，只能靠这条测试钉住。
    """

    def test_batch_size_resolved_from_settings(self):
        fake = _FakeAsyncClient(_ok_body())
        with (
            patch.object(emb.C, "EMBED_BATCH_SIZE", 1),
            patch.object(emb.httpx, "AsyncClient", return_value=fake),
        ):
            out = asyncio.run(emb.aembed_texts(["a", "b", "c"]))
        self.assertEqual(fake.calls, 3, "每批 1 条 → 3 次请求")
        self.assertEqual(out.shape, (3, emb.C.EMBEDDING_DIM))

    def test_retries_resolved_from_settings(self):
        fake = _FakeAsyncClient(_FakeResponse(status_code=503, body=b"busy"))
        with (
            patch.object(emb.C, "EMBED_RETRIES", 0),
            patch.object(emb.httpx, "AsyncClient", return_value=fake),
            patch.object(emb.asyncio, "sleep", new=unittest.mock.AsyncMock()),
        ):
            with self.assertRaises(emb.EmbeddingError):
                asyncio.run(emb.aembed_texts(["a"]))
        self.assertEqual(fake.calls, 1, "retries=0 表示只发一次")


class RerankBatchPolicyTests(unittest.TestCase):
    """批大小配错要在发请求前失败，而不是在 `range()` 里抛裸 ValueError。"""

    def test_non_positive_batch_rejected(self):
        for bad in (0, -1):
            with self.subTest(bad=bad), patch.object(rr.C, "RERANK_BATCH", bad):
                with self.assertRaisesRegex(ValueError, "RERANK_BATCH"):
                    asyncio.run(rr.arerank_scores("q", ["a"]))


if __name__ == "__main__":
    unittest.main()
