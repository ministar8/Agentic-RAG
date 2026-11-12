"""infra 外部客户端的契约测试（M5 重排 index 校验 / M6 编码重试分类）。

全部用假 urlopen，不连 TEI、不产生网络请求。
"""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from src.infra import embeddings as emb
from src.infra import reranker as rr


def _resp(payload: bytes) -> MagicMock:
    """构造 urlopen 的返回值（上下文管理器，read() 给出 payload）。"""
    m = MagicMock()
    m.__enter__.return_value.read.return_value = payload
    return m


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(b'{"error":"boom"}'))


def _rerank_payload(items: list[dict]) -> bytes:
    return json.dumps(items).encode("utf-8")


class RerankIndexTests(unittest.TestCase):
    """index 必须是 0..n-1 的排列，否则静默污染排序。"""

    def _run(self, items: list[dict]) -> list[float]:
        with patch.object(rr.urllib.request, "urlopen", return_value=_resp(_rerank_payload(items))):
            return rr.rerank_scores("q", ["a", "b", "c"])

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
        self.assertEqual(rr.rerank_scores("q", []), [])


class EmbeddingRetryTests(unittest.TestCase):
    """4xx 不重试、429/5xx/网络错误重试；一切失败都翻译成 EmbeddingError。"""

    def setUp(self):
        p = patch.object(emb.time, "sleep", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def _call(self, side_effect, texts=None):
        with patch.object(emb.urllib.request, "urlopen", side_effect=side_effect) as m:
            try:
                emb.embed_texts(texts or ["a"], retries=2)
            finally:
                self.calls = m.call_count

    def test_400_not_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_http_error(400))
        self.assertEqual(self.calls, 1, "4xx 属配置/请求错误，重试只是白等")

    def test_404_not_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_http_error(404))
        self.assertEqual(self.calls, 1)

    def test_429_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_http_error(429))
        self.assertEqual(self.calls, 3)

    def test_500_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_http_error(503))
        self.assertEqual(self.calls, 3)

    def test_network_error_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(urllib.error.URLError("refused"))
        self.assertEqual(self.calls, 3)

    def test_read_timeout_translated_not_bare(self):
        # 旧实现读阶段抛裸 TimeoutError，绕过错误契约且不重试
        with self.assertRaises(emb.EmbeddingError):
            self._call(TimeoutError("read timed out"))
        self.assertEqual(self.calls, 3)

    def test_non_json_body_translated(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(lambda *a, **k: _resp(b"<html>not json</html>"))
        self.assertEqual(self.calls, 1)

    def test_ragged_rows_translated(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(lambda *a, **k: _resp(json.dumps([[0.1, 0.2], [0.3]]).encode()))
        self.assertEqual(self.calls, 1)

    def test_non_list_row_translated(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(lambda *a, **k: _resp(json.dumps([{"vec": [0.1]}]).encode()))
        self.assertEqual(self.calls, 1)

    def test_transient_then_success(self):
        ok = _resp(json.dumps([[0.1] * emb.C.EMBEDDING_DIM]).encode())
        with patch.object(emb.urllib.request, "urlopen", side_effect=[_http_error(503), ok]) as m:
            out = emb.embed_texts(["a"], retries=2)
        self.assertEqual(m.call_count, 2)
        self.assertEqual(out.shape, (1, emb.C.EMBEDDING_DIM))

    def test_probe_translates_transient(self):
        with patch.object(emb.urllib.request, "urlopen", side_effect=_http_error(503)):
            with self.assertRaises(emb.EmbeddingError):
                emb.served_norm_probe()


if __name__ == "__main__":
    unittest.main()
