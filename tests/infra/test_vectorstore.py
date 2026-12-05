"""向量库检索的排序契约测试（H1：同分并列必须按 chunk_id 打破）。

用假客户端注入乱序同分点，不依赖 Qdrant/TEI，可离线跑。
"""

from __future__ import annotations

import asyncio
import typing
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.infra import vectorstore as vs
from src.retrieval.contracts import ChunkRow


class _Point:
    def __init__(self, score: float, chunk_id: str) -> None:
        self.score = score
        self.payload = {"chunk_id": chunk_id, "doc_id": chunk_id.split("#")[0], "text": "x"}


class _Result:
    def __init__(self, points: list[_Point]) -> None:
        self.points = points


class _Client:
    """记录调用参数，按给定顺序返回点（模拟 Qdrant 不保证同分顺序）。"""

    def __init__(self, points: list[_Point]) -> None:
        self._points = points
        self.kwargs: dict = {}

    async def query_points(self, **kwargs):
        self.kwargs = kwargs
        return _Result(self._points)


def _search(points):
    return asyncio.run(
        vs.asearch(np.zeros(4, dtype=np.float32), exact=True, top_k=20, client=_Client(points))
    )


class TieBreakTests(unittest.TestCase):
    def test_tied_scores_sorted_by_chunk_id(self):
        # 实测 Qdrant 曾以 A79/A78/A77 降序返回同分三块
        pts = [_Point(0.520824134, c) for c in ("A79#002", "A78#002", "A77#002")]
        out = _search(pts)
        self.assertEqual([h["chunk_id"] for h in out], ["A77#002", "A78#002", "A79#002"])
        self.assertEqual([h["rank"] for h in out], [1, 2, 3])

    def test_score_descending_then_chunk_id(self):
        pts = [_Point(0.9, "B#001"), _Point(0.5, "Z#001"), _Point(0.5, "A#001")]
        out = _search(pts)
        self.assertEqual([h["chunk_id"] for h in out], ["B#001", "A#001", "Z#001"])
        self.assertEqual([h["rank"] for h in out], [1, 2, 3])

    def test_input_order_does_not_affect_output(self):
        pts = [_Point(0.5, c) for c in ("A#001", "B#001", "C#001")]
        forward = _search(pts)
        backward = _search(list(reversed(pts)))
        self.assertEqual(forward, backward)

    def test_rank_is_contiguous_from_one(self):
        out = _search([_Point(0.1 * i, f"D{i:02d}#001") for i in range(6)])
        self.assertEqual([h["rank"] for h in out], list(range(1, 7)))

    def test_payload_and_score_preserved(self):
        out = _search([_Point(0.75, "A01#001")])
        self.assertEqual(out[0]["score"], 0.75)
        self.assertEqual(out[0]["doc_id"], "A01")
        self.assertEqual(out[0]["text"], "x")

    def test_empty_result(self):
        self.assertEqual(_search([]), [])

    def test_matches_bm25_sort_contract(self):
        """两路必须同口径：(-score, chunk_id)。"""
        from src.retrieval.bm25 import BM25Index

        idx = BM25Index([("A#001", "账户 开立"), ("B#001", "账户 开立")])
        bm = idx.search("账户 开立", top_k=2)
        self.assertEqual([h["chunk_id"] for h in bm], sorted(h["chunk_id"] for h in bm))
        self.assertEqual([h["rank"] for h in bm], [1, 2])


class VectorstoreContractTests(unittest.IsolatedAsyncioTestCase):
    """向量库边界契约：PAYLOAD_FIELDS、ChunkPayload、ChunkRow 与建库写入保持一致。"""

    def test_payload_fields_match_required_chunk_payload_keys(self):
        hints = typing.get_type_hints(vs.ChunkPayload, include_extras=True)
        required = {
            name for name, ann in hints.items() if typing.get_origin(ann) is not typing.NotRequired
        }
        self.assertEqual(set(vs.PAYLOAD_FIELDS), required)
        self.assertEqual(len(vs.PAYLOAD_FIELDS), len(required))

    def test_retrieval_chunk_row_is_subset_of_chunk_payload(self):
        payload_hints = typing.get_type_hints(vs.ChunkPayload, include_extras=True)
        row_hints = typing.get_type_hints(ChunkRow, include_extras=True)
        self.assertLessEqual(set(row_hints), set(payload_hints))

    async def test_arebuild_collection_returns_typed_summary_and_writes_payload(self):
        upserted: list = []

        class _FakeRebuildClient:
            async def collection_exists(self, name):
                return False

            async def create_collection(self, **kwargs):
                return None

            async def create_payload_index(self, **kwargs):
                return None

            async def upsert(self, collection_name, points, wait=True):
                upserted.extend(points)

            async def get_collection(self, name):
                return SimpleNamespace(points_count=len(upserted))

        chunks = [
            {
                "chunk_id": "A01#001",
                "doc_id": "A01",
                "doc_title": "制度甲",
                "status": "现行有效",
                "version": "V1.0",
                "effective_date": "2025-01-01",
                "family": "开户",
                "section": "第一章",
                "section_span": ["第一章"],
                "dup_group": "",
                "is_template": False,
                "char_len": 2,
                "page_start": 1,
                "text": "正文",
            }
        ]
        vectors = np.ones((1, 4), dtype=np.float32)
        summary = await vs.arebuild_collection(_FakeRebuildClient(), chunks, vectors)
        self.assertEqual(summary, {"count": 1, "dim": 4})
        self.assertEqual(len(upserted), 1)
        written_keys = set(upserted[0].payload)
        self.assertTrue(set(vs.PAYLOAD_FIELDS).issubset(written_keys))
        self.assertIn("effective_date", written_keys)

    async def test_asearch_resolves_collection_name_at_call_time(self):
        client = _Client([_Point(0.8, "A01#001")])
        with patch.object(vs.C, "QDRANT_COLLECTION", "bank_chunks_patched"):
            await vs.asearch(np.zeros(4, dtype=np.float32), exact=True, client=client)
        self.assertEqual(client.kwargs["collection_name"], "bank_chunks_patched")


if __name__ == "__main__":
    unittest.main()
