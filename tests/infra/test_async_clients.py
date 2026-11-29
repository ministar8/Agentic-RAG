"""infra 异步客户端的契约测试。

与同步版 `test_infra_clients.py` 一一对应：异步入口必须守住同样的校验，
否则「异步版悄悄放宽校验」就成了脏向量/脏分数进索引的后门。

用 httpx.MockTransport 与假 AsyncQdrantClient，不连 TEI / Qdrant。
"""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np

from src.infra import embeddings as emb
from src.infra import reranker as rr
from src.infra import vectorstore as vs

# 模块导入时抓住真客户端类：下面会 patch 掉 httpx.AsyncClient，
# 替身工厂必须用这个引用造真客户端，否则会递归调用自己。
_REAL_CLIENT = httpx.AsyncClient


def _mock_factory(handler):
    """构造替身 AsyncClient 工厂：保留 base_url 与 timeout，注入 MockTransport。

    模块导入时就抓住真的 `httpx.AsyncClient`（`_REAL_CLIENT`），否则 patch
    之后替身会递归调用自己。base_url 必须保留——去掉后请求 URL 变成相对路径，
    httpx 的 cookie 兼容层会因 "unknown url type" 报错。
    """

    def factory(**kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_CLIENT(**kwargs)

    return factory


def _embed_handler(payload: object, status: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=payload)

    return handler


class AsyncEmbeddingTests(unittest.IsolatedAsyncioTestCase):
    """aembed_texts / aembed_query 的校验与错误分类。"""

    async def _embed(self, payload, texts=None, status=200, retries=0):
        handler = _embed_handler(payload, status)
        with patch.object(emb.httpx, "AsyncClient", _mock_factory(handler)):
            return await emb.aembed_texts(texts or ["a"], retries=retries)

    async def test_valid_rows_normalized(self):
        dim = emb.C.EMBEDDING_DIM
        rows = [[1.0] + [0.0] * (dim - 1)]
        out = await self._embed(rows)
        self.assertEqual(out.shape, (1, dim))
        self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1.0, places=5)

    async def test_count_mismatch_rejected(self):
        dim = emb.C.EMBEDDING_DIM
        with self.assertRaises(emb.EmbeddingError):
            await self._embed([[0.1] * dim, [0.2] * dim], texts=["a"])

    async def test_ragged_rows_rejected(self):
        with self.assertRaises(emb.EmbeddingError):
            await self._embed([[0.1, 0.2]])

    async def test_non_array_row_rejected(self):
        with self.assertRaises(emb.EmbeddingError):
            await self._embed([{"vec": [0.1]}])

    async def test_4xx_not_retried(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(400, json={"error": "bad"})

        with patch.object(emb.httpx, "AsyncClient", _mock_factory(handler)):
            with self.assertRaises(emb.EmbeddingError):
                await emb.aembed_texts(["a"], retries=2)
        self.assertEqual(len(calls), 1, "4xx 不该重试")

    async def test_5xx_retried_then_fails(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(503, json={"error": "down"})

        with (
            patch.object(emb.httpx, "AsyncClient", _mock_factory(handler)),
            patch.object(emb.asyncio, "sleep", _noop_sleep),
        ):
            with self.assertRaises(emb.EmbeddingError):
                await emb.aembed_texts(["a"], retries=2)
        self.assertEqual(len(calls), 3, "5xx 应重试 retries 次")

    async def test_empty_texts_short_circuit(self):
        out = await emb.aembed_texts([])
        self.assertEqual(out.shape, (0, emb.C.EMBEDDING_DIM))

    async def test_probe_rejects_non_numeric_rows(self):
        handler = _embed_handler([["bad"], ["bad"], ["bad"]])
        with patch.object(emb.httpx, "AsyncClient", _mock_factory(handler)):
            with self.assertRaises(emb.EmbeddingError):
                await emb.aserved_norm_probe()

    async def test_bad_prefix_mode_rejected(self):
        with self.assertRaises(ValueError):
            await emb.aembed_query("q", mode="nonexistent")


async def _noop_sleep(seconds):
    """跳过真实退避等待，测试不耗时。"""
    return None


class AsyncRerankTests(unittest.IsolatedAsyncioTestCase):
    """arerank_scores 的 index 排列校验必须与同步版一致。"""

    async def _run(self, items, texts=None):
        def handler(request):
            return httpx.Response(200, json=items)

        with patch.object(rr.httpx, "AsyncClient", _mock_factory(handler)):
            return await rr.arerank_scores("q", texts or ["a", "b", "c"])

    async def test_shuffled_index_restores_order(self):
        out = await self._run(
            [{"index": 2, "score": 0.3}, {"index": 0, "score": 0.1}, {"index": 1, "score": 0.2}]
        )
        self.assertEqual(out, [0.1, 0.2, 0.3])

    async def test_negative_index_rejected(self):
        with self.assertRaises(rr.RerankError):
            await self._run(
                [
                    {"index": -1, "score": 0.3},
                    {"index": 0, "score": 0.1},
                    {"index": 1, "score": 0.2},
                ]
            )

    async def test_duplicate_index_rejected(self):
        with self.assertRaises(rr.RerankError):
            await self._run(
                [{"index": 0, "score": 0.3}, {"index": 0, "score": 0.1}, {"index": 1, "score": 0.2}]
            )

    async def test_bool_index_rejected(self):
        with self.assertRaises(rr.RerankError):
            await self._run(
                [
                    {"index": True, "score": 0.3},
                    {"index": 1, "score": 0.1},
                    {"index": 2, "score": 0.2},
                ]
            )

    async def test_non_finite_score_rejected(self):
        # httpx.Response(json=...) 拒绝 NaN，所以用原始文本构造响应体
        body = (
            '[{"index": 0, "score": NaN}, {"index": 1, "score": 0.1}, {"index": 2, "score": 0.2}]'
        )

        def handler(request):
            return httpx.Response(200, text=body)

        with patch.object(rr.httpx, "AsyncClient", _mock_factory(handler)):
            with self.assertRaises(rr.RerankError):
                await rr.arerank_scores("q", ["a", "b", "c"])

    async def test_empty_texts_short_circuit(self):
        self.assertEqual(await rr.arerank_scores("q", []), [])

    async def test_http_error_translated(self):
        def handler(request):
            return httpx.Response(500, text="boom")

        with patch.object(rr.httpx, "AsyncClient", _mock_factory(handler)):
            with self.assertRaises(rr.RerankError):
                await rr.arerank_scores("q", ["a"])


class AsyncVectorstoreTests(unittest.IsolatedAsyncioTestCase):
    """asearch / ascan_points 的排序口径必须与同步版一致。"""

    def _points(self):
        # 故意乱序 + 同分，检验 (-score, chunk_id) 的确定性排序
        return [
            SimpleNamespace(score=0.5, payload={"chunk_id": "A02#001", "doc_id": "A02"}),
            SimpleNamespace(score=0.9, payload={"chunk_id": "A01#002", "doc_id": "A01"}),
            SimpleNamespace(score=0.9, payload={"chunk_id": "A01#001", "doc_id": "A01"}),
        ]

    async def test_asearch_deterministic_order(self):
        class FakeClient:
            async def query_points(self, **kwargs):
                return SimpleNamespace(points=self._pts)

            _pts = self._points()

        out = await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=FakeClient())
        self.assertEqual([h["chunk_id"] for h in out], ["A01#001", "A01#002", "A02#001"])
        self.assertEqual([h["rank"] for h in out], [1, 2, 3])

    async def test_asearch_uses_shared_ranking(self):
        pts = self._points()

        class FakeAsync:
            async def query_points(self, **kwargs):
                return SimpleNamespace(points=pts)

        b = await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=FakeAsync())
        self.assertEqual(b, vs._rank_hits(pts))

    async def test_null_payload_rejected(self):
        """payload 缺失时旧实现会在 `**` 上抛裸 TypeError，看不出是集合建错。"""

        class FakeClient:
            async def query_points(self, **kwargs):
                return SimpleNamespace(points=[SimpleNamespace(score=0.5, payload=None)])

        with self.assertRaises(vs.QdrantPayloadError):
            await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=FakeClient())

    async def test_missing_chunk_id_rejected(self):
        """缺 chunk_id 时旧实现抛裸 KeyError；排序键都没有，也没法兜底。"""

        class FakeClient:
            async def query_points(self, **kwargs):
                return SimpleNamespace(
                    points=[SimpleNamespace(score=0.5, payload={"doc_id": "A01"})]
                )

        with self.assertRaises(vs.QdrantPayloadError):
            await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=FakeClient())

    async def test_ascan_points_sorted_by_chunk_id(self):
        rows = [
            SimpleNamespace(id=2, payload={"chunk_id": "A02#001", "text": "b"}),
            SimpleNamespace(id=1, payload={"chunk_id": "A01#001", "text": "a"}),
        ]

        class FakeClient:
            async def scroll(self, *args, **kwargs):
                return rows, None

        out = await vs.ascan_points(client=FakeClient())
        self.assertEqual([r["chunk_id"] for r in out], ["A01#001", "A02#001"])
        self.assertEqual([r["point_id"] for r in out], [1, 2])

    async def test_ascan_null_payload_rejected(self):
        class FakeClient:
            async def scroll(self, *args, **kwargs):
                return [SimpleNamespace(id=0, payload=None)], None

        with self.assertRaises(vs.QdrantPayloadError):
            await vs.ascan_points(client=FakeClient())

    async def test_reset_clears_global_even_when_close_fails(self):
        class BrokenClient:
            async def close(self):
                raise RuntimeError("close failed")

        with (
            patch.object(vs, "_ASYNC_CLIENT", BrokenClient()),
            patch.object(vs, "_ASYNC_CLIENT_LOOP", asyncio.get_running_loop()),
        ):
            with self.assertRaisesRegex(RuntimeError, "close failed"):
                await vs.reset_async_client()
            self.assertIsNone(vs._ASYNC_CLIENT)  # noqa: SLF001
            self.assertIsNone(vs._ASYNC_CLIENT_LOOP)  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
