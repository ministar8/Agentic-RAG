"""infra 外部客户端的异步契约测试（embeddings / reranker / vectorstore）。

覆盖三类护栏：重排 index 必须是 0..n-1 的排列（M5）、编码重试的错误分类（M6）、
Qdrant 查询的排序口径与 payload 校验。全部用假 AsyncClient / 假 QdrantClient，
不连 TEI、Qdrant，不产生网络请求。
"""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np

from src.infra import embeddings as emb
from src.infra import reranker as rr
from src.infra import vectorstore as vs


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
    """只实现 `post()` 与 async 上下文协议：重试循环在调用方，分类在 `_apost`。

    side_effect 传单个响应 / 异常时每次都返回同一个；传列表时按调用次序取，
    越界后重复最后一个——用于「先失败再成功」的瞬态场景。
    """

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

    def test_bool_index_rejected(self):
        # bool 是 int 子类，`isinstance(x, int)` 拦不住 True/False
        with self.assertRaises(rr.RerankError):
            self._run(
                [
                    {"index": True, "score": 0.3},
                    {"index": 1, "score": 0.1},
                    {"index": 2, "score": 0.2},
                ]
            )

    def test_missing_index_rejected(self):
        # 条目缺 index 键时不能被当成默认槽位吞掉
        with self.assertRaises(rr.RerankError):
            self._run([{"index": 0, "score": 0.1}, {"score": 0.2}, {"index": 2, "score": 0.3}])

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

    def test_http_error_translated(self):
        fake = _FakeAsyncClient(_FakeResponse(status_code=500, body=b"boom"))
        with patch.object(rr.httpx, "AsyncClient", return_value=fake):
            with self.assertRaises(rr.RerankError):
                asyncio.run(rr.arerank_scores("q", ["a"]))

    def test_bool_or_str_score_rejected(self):
        for bad in (True, False, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(rr.RerankError):
                self._run(
                    [
                        {"index": 0, "score": bad},
                        {"index": 1, "score": 0.2},
                        {"index": 2, "score": 0.3},
                    ]
                )

    def test_non_transport_httpx_error_translated(self):
        fake = _FakeAsyncClient(httpx.DecodingError("bad gzip"))
        with patch.object(rr.httpx, "AsyncClient", return_value=fake):
            with self.assertRaises(rr.RerankError):
                asyncio.run(rr.arerank_scores("q", ["a"]))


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

    def test_non_transient_httpx_error_not_retried(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(httpx.DecodingError("bad gzip"))
        self.assertEqual(self.calls, 1)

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

    def test_count_mismatch_rejected(self):
        dim = emb.C.EMBEDDING_DIM
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(payload=[[0.1] * dim, [0.2] * dim]), texts=["a"])
        self.assertEqual(self.calls, 1)

    def test_valid_rows_normalized(self):
        dim = emb.C.EMBEDDING_DIM
        rows = [[1.0] + [0.0] * (dim - 1)]
        fake = _FakeAsyncClient(_FakeResponse(payload=rows))
        with patch.object(emb.httpx, "AsyncClient", return_value=fake):
            out = asyncio.run(emb.aembed_texts(["a"]))
        self.assertEqual(out.shape, (1, dim))
        self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1.0, places=5)

    def test_transient_then_success(self):
        fake = _FakeAsyncClient([_FakeResponse(status_code=503, body=b"busy"), _ok_body()])
        with patch.object(emb.httpx, "AsyncClient", return_value=fake):
            out = asyncio.run(emb.aembed_texts(["a"], retries=2))
        self.assertEqual(fake.calls, 2)
        self.assertEqual(out.shape, (1, emb.C.EMBEDDING_DIM))

    def test_probe_translates_transient(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(status_code=503, body=b"busy"), probe=True)

    def test_probe_rejects_non_numeric_rows(self):
        with self.assertRaises(emb.EmbeddingError):
            self._call(_FakeResponse(payload=[["bad"], ["bad"], ["bad"]]), probe=True)

    def test_empty_texts_short_circuit(self):
        out = asyncio.run(emb.aembed_texts([]))
        self.assertEqual(out.shape, (0, emb.C.EMBEDDING_DIM))

    def test_bad_prefix_mode_rejected(self):
        with self.assertRaises(ValueError):
            asyncio.run(emb.aembed_query("q", mode="nonexistent"))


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


class AsyncVectorstoreTests(unittest.IsolatedAsyncioTestCase):
    """asearch / ascan_points 的排序口径：(-score, chunk_id)；payload 缺键必须显式报错。"""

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

    async def test_get_async_client_closes_on_cancellation(self):
        closed = []

        class _CancellingQdrant:
            def __init__(self, **kwargs):
                pass

            async def get_collections(self):
                raise asyncio.CancelledError

            async def close(self):
                closed.append(True)

        with (
            patch.object(vs, "_ASYNC_CLIENT", None),
            patch.object(vs, "_ASYNC_CLIENT_LOOP", None),
            patch.object(vs, "AsyncQdrantClient", _CancellingQdrant),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await vs.get_async_client()
        self.assertEqual(closed, [True])

    async def test_asearch_and_ascan_translate_transport_errors(self):
        class _BrokenClient:
            async def query_points(self, **kwargs):
                raise httpx.ConnectError("qdrant down")

            async def scroll(self, *args, **kwargs):
                raise httpx.ReadTimeout("scroll timeout")

        with self.assertRaises(vs.QdrantUnavailable):
            await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=_BrokenClient())
        with self.assertRaises(vs.QdrantUnavailable):
            await vs.ascan_points(client=_BrokenClient())

    async def test_adump_vectors_rejects_invalid_or_incomplete_point_ids(self):
        class _BadIdClient:
            async def get_collection(self, name):
                return SimpleNamespace(
                    config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=2)))
                )

            async def count(self, name, exact=True):
                return SimpleNamespace(count=2)

            async def scroll(self, *args, **kwargs):
                return [SimpleNamespace(id=5, vector=[1.0, 0.0])], None

        with self.assertRaises(vs.QdrantPayloadError):
            await vs.adump_vectors(_BadIdClient())

    def test_settings_str_treats_whitespace_as_default(self):
        from src.infra import settings as S

        with patch.dict("os.environ", {"TEST_BLANK_STR": "   "}):
            self.assertEqual(S._str("TEST_BLANK_STR", "fallback"), "fallback")  # noqa: SLF001

    async def test_payload_score_and_rank_do_not_override_hit_fields(self):
        pts = [
            SimpleNamespace(
                score=0.88,
                payload={"chunk_id": "A01#001", "doc_id": "A01", "score": -99.0, "rank": 999},
            )
        ]

        class FakeClient:
            async def query_points(self, **kwargs):
                return SimpleNamespace(points=pts)

        out = await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=FakeClient())
        self.assertEqual(out[0]["score"], 0.88)
        self.assertEqual(out[0]["rank"], 1)

    async def test_non_finite_score_rejected(self):
        class FakeClient:
            async def query_points(self, **kwargs):
                return SimpleNamespace(
                    points=[SimpleNamespace(score=float("nan"), payload={"chunk_id": "A01#001"})]
                )

        with self.assertRaises(vs.QdrantPayloadError):
            await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=FakeClient())

    async def test_ascan_non_int_point_id_rejected(self):
        for bad_id in ("uuid-1", True):
            with self.subTest(bad_id=bad_id):

                class FakeClient:
                    async def scroll(self, *args, **kwargs):
                        return [SimpleNamespace(id=bad_id, payload={"chunk_id": "A01#001"})], None

                with self.assertRaises(vs.QdrantPayloadError):
                    await vs.ascan_points(client=FakeClient())

    async def test_arebuild_validates_args_before_delete_collection(self):
        deleted = []

        class GuardClient:
            async def collection_exists(self, name):
                return True

            async def delete_collection(self, name):
                deleted.append(name)

        with self.assertRaises(ValueError):
            await vs.arebuild_collection(GuardClient(), [], np.zeros((0, 4)), batch_size=0)
        with self.assertRaises(RuntimeError):
            await vs.arebuild_collection(GuardClient(), [{}], np.zeros((1,)), batch_size=2)
        self.assertEqual(deleted, [])


if __name__ == "__main__":
    unittest.main()
