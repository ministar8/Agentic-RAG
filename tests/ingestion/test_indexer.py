"""索引新鲜度与元数据闸门测试（H3）。

对应缺陷：断言失败仍写 index_meta（残缺集合被判新鲜）、check_fresh 从不查
集合实际点数、health 只判非空。全部用假客户端与临时目录，不连 Qdrant、
不重建索引。
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from qdrant_client import models

from src.infra import settings as C
from src.ingestion import checks, indexer
from src.services import health


def _result(failing: bool) -> dict:
    """构造 build_index 的返回值；failing=True 时含一条失败断言。"""
    checks = [("I1 点数一致", True, "491/491"), ("I2 维度一致", True, "1024")]
    if failing:
        checks.append(("I3 索引已建", False, "0/491"))
    return {
        "vectors": np.zeros((491, 8), dtype=np.float32),
        "col": SimpleNamespace(points_count=491),
        "checks": checks,
        "served": 1.0,
        "dup_impact": {"probes": 20, "avg_occupied": 1.8, "full_occupied": 0, "worst": 4},
    }


class _Client:
    def __init__(
        self,
        exists: bool = True,
        count: int = 491,
        dim: int = C.EMBEDDING_DIM,
        distance: models.Distance = models.Distance.COSINE,
    ) -> None:
        self._exists = exists
        self._count = count
        self._dim = dim
        self._distance = distance

    async def collection_exists(self, name):
        return self._exists

    async def count(self, name, exact=True):
        return SimpleNamespace(count=self._count)

    async def get_collection(self, name):
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(size=self._dim, distance=self._distance)
                )
            )
        )


class MetaGateTests(unittest.IsolatedAsyncioTestCase):
    """断言未全过不得落盘元数据，但报告仍要写（失败时要能看到哪条挂了）。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.meta = self.dir / "index_meta.json"
        self.chunks = self.dir / "chunks.jsonl"
        self.chunks.write_text('{"chunk_id": "A01#001"}\n', encoding="utf-8")
        for target, value in (
            ("INDEX_DIR", self.dir),
            ("INDEX_META", self.meta),
            ("CHUNKS", self.chunks),
        ):
            p = patch.object(C, target, value)
            p.start()
            self.addCleanup(p.stop)
        for target in ("check_corpus_fresh", "setup_logging"):
            p = patch.object(
                indexer,
                target,
                return_value=(True, "ok") if target == "check_corpus_fresh" else None,
            )
            p.start()
            self.addCleanup(p.stop)

    async def _run(self, failing: bool) -> int:
        with patch.object(indexer, "build_index", new=AsyncMock(return_value=_result(failing))):
            return await indexer.main()

    async def test_failed_build_does_not_stamp_meta(self):
        self.assertEqual(await self._run(failing=True), 1)
        self.assertFalse(self.meta.exists(), "断言失败却写了元数据，残缺集合会被判新鲜")
        self.assertTrue((self.dir / "index_report.md").exists(), "失败时报告仍应写出")

    async def test_failed_result_without_rebuild_keeps_previous_meta(self):
        self.meta.write_text(json.dumps({"count": 491, "old": True}), encoding="utf-8")
        await self._run(failing=True)
        self.assertTrue(json.loads(self.meta.read_text(encoding="utf-8")).get("old"))

    async def test_passed_build_writes_meta(self):
        self.assertEqual(await self._run(failing=False), 0)
        self.assertTrue(self.meta.exists())
        meta = json.loads(self.meta.read_text(encoding="utf-8"))
        self.assertEqual(meta["count"], 491)
        self.assertIn("chunks_sha256", meta)

    async def test_report_shows_failure(self):
        await self._run(failing=True)
        text = (self.dir / "index_report.md").read_text(encoding="utf-8")
        self.assertIn("❌", text)
        self.assertIn("2/3", text)

    async def test_write_report_creates_missing_index_dir(self):
        nested = self.dir / "fresh_index"
        with (
            patch.object(C, "INDEX_DIR", nested),
            patch.object(C, "INDEX_META", nested / "index_meta.json"),
        ):
            self.assertEqual(await self._run(failing=True), 1)
        self.assertTrue((nested / "index_report.md").exists())
        self.assertFalse((nested / "index_meta.json").exists())

    async def test_empty_checks_does_not_stamp_meta(self):
        empty = _result(failing=False)
        empty["checks"] = []
        with patch.object(indexer, "build_index", new=AsyncMock(return_value=empty)):
            self.assertEqual(await indexer.main(), 1)
        self.assertFalse(self.meta.exists())


class FreshnessTests(unittest.IsolatedAsyncioTestCase):
    """check_fresh 必须查集合实际点数，不能只比指纹。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.meta = self.dir / "index_meta.json"
        self.chunks = self.dir / "chunks.jsonl"
        self.chunks.write_text("x\n", encoding="utf-8")
        for target, value in (("INDEX_META", self.meta), ("CHUNKS", self.chunks)):
            p = patch.object(C, target, value)
            p.start()
            self.addCleanup(p.stop)
        self.meta.write_text(
            json.dumps({"count": 491, "chunks_sha256": indexer.sha256_text_file(self.chunks)}),
            encoding="utf-8",
        )

    async def _check(self, client) -> tuple[bool, str]:
        with patch.object(indexer.vs, "get_async_client", new=AsyncMock(return_value=client)):
            return await indexer.check_fresh()

    async def test_matching_collection_is_fresh(self):
        ok, why = await self._check(_Client(count=491))
        self.assertTrue(ok, why)

    async def test_partial_collection_detected(self):
        ok, why = await self._check(_Client(count=64))
        self.assertFalse(ok)
        self.assertIn("64", why)
        self.assertIn("491", why)

    async def test_missing_collection_detected(self):
        ok, why = await self._check(_Client(exists=False))
        self.assertFalse(ok)
        self.assertIn("不存在", why)

    async def test_changed_chunks_detected(self):
        self.chunks.write_text("changed\n", encoding="utf-8")
        ok, why = await self._check(_Client(count=491))
        self.assertFalse(ok)
        self.assertIn("chunks.jsonl", why)

    async def test_crlf_chunks_match_lf_meta(self):
        self.chunks.write_bytes(b"same content\r\n")
        self.meta.write_text(
            json.dumps(
                {
                    "count": 491,
                    "chunks_sha256": hashlib.sha256(b"same content\n").hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        ok, why = await self._check(_Client(count=491))
        self.assertTrue(ok, why)

    async def test_missing_meta_detected(self):
        self.meta.unlink()
        ok, _ = await self._check(_Client(count=491))
        self.assertFalse(ok)

    async def test_corrupt_meta_and_missing_chunks_and_collection_change_detected(self):
        self.meta.write_text("{broken", encoding="utf-8")
        ok, why = await self._check(_Client(count=491))
        self.assertFalse(ok)
        self.assertIn("损坏", why)

        self.meta.write_text(
            json.dumps(
                {
                    "collection": "other_collection",
                    "count": 491,
                    "chunks_sha256": indexer.sha256_text_file(self.chunks),
                }
            ),
            encoding="utf-8",
        )
        ok, why = await self._check(_Client(count=491))
        self.assertFalse(ok)
        self.assertIn("集合名已变更", why)

        self.chunks.unlink()
        ok, why = await self._check(_Client(count=491))
        self.assertFalse(ok)
        self.assertIn("缺少", why)


class BuildIndexGateTests(unittest.IsolatedAsyncioTestCase):
    """向量断言失败不得破坏旧集合；破坏性重建前必须让旧元数据失效。"""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.meta = Path(tmp.name) / "index_meta.json"
        self.meta.write_text('{"count": 2, "old": true}', encoding="utf-8")
        self.chunks = [
            {"chunk_id": "A01#001", "text": "甲", "dup_group": ""},
            {"chunk_id": "A01#002", "text": "乙", "dup_group": ""},
        ]
        self.vectors = np.eye(2, dtype=np.float32)
        client = SimpleNamespace(
            get_collection=AsyncMock(return_value=SimpleNamespace(points_count=2))
        )
        self.rebuild = AsyncMock(return_value={"count": 2, "dim": 2})
        self.get_client = AsyncMock(return_value=client)
        self.vector_checks = AsyncMock(return_value=[("I1", True, "ok")])
        patches = [
            patch.object(C, "INDEX_META", self.meta),
            patch.object(indexer, "load_chunks", return_value=({}, self.chunks)),
            patch.object(indexer, "aembed_texts", new=AsyncMock(return_value=self.vectors)),
            patch.object(indexer, "avector_checks", new=self.vector_checks),
            patch.object(indexer, "aserved_norm_probe", new=AsyncMock(return_value=1.0)),
            patch.object(indexer.vs, "get_async_client", new=self.get_client),
            patch.object(indexer.vs, "arebuild_collection", new=self.rebuild),
            patch.object(indexer.vs, "await_for_index", new=AsyncMock(return_value=(True, 2))),
            patch.object(indexer, "acollection_checks", new=AsyncMock(return_value=[])),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    async def test_vector_failure_keeps_old_collection_and_meta(self) -> None:
        self.vector_checks.return_value = [("I6", False, "不稳定")]
        result = await indexer.build_index()
        self.assertIsNone(result["col"])
        self.rebuild.assert_not_awaited()
        self.get_client.assert_not_awaited()
        self.assertTrue(self.meta.exists())

    async def test_row_mismatch_vectors_skip_duplicate_impact_and_keep_old_meta(self) -> None:
        self.vector_checks.return_value = [("I1", False, "1 vs 2")]
        with patch.object(
            indexer,
            "aembed_texts",
            new=AsyncMock(return_value=np.eye(1, 2, dtype=np.float32)),
        ):
            result = await indexer.build_index()
        self.assertIsNone(result["col"])
        self.assertEqual(result["dup_impact"]["probes"], 0)
        self.rebuild.assert_not_awaited()
        self.assertTrue(self.meta.exists())

    async def test_rebuild_invalidates_meta_before_drop(self) -> None:
        async def rebuild(*args, **kwargs):
            self.assertFalse(self.meta.exists(), "旧元数据必须在 drop 前失效")
            return {"count": 2, "dim": 2}

        self.rebuild.side_effect = rebuild
        result = await indexer.build_index()
        self.assertIsNotNone(result["col"])
        self.rebuild.assert_awaited_once()
        self.assertFalse(self.meta.exists())


class HealthCollectionTests(unittest.IsolatedAsyncioTestCase):
    """服务自检不能只判非空：残缺集合必须挡住启动。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.meta = Path(tmp.name) / "index_meta.json"
        p = patch.object(C, "INDEX_META", self.meta)
        p.start()
        self.addCleanup(p.stop)

    async def _check(self, client) -> str:
        with patch.object(health.vs, "get_async_client", new=AsyncMock(return_value=client)):
            return await health._check_collection()

    async def test_partial_collection_blocked(self):
        self.meta.write_text(json.dumps({"count": 491}), encoding="utf-8")
        with self.assertRaises(RuntimeError) as cm:
            await self._check(_Client(count=64))
        self.assertIn("491", str(cm.exception))

    async def test_matching_collection_passes(self):
        self.meta.write_text(json.dumps({"count": 491}), encoding="utf-8")
        self.assertIn("491", await self._check(_Client(count=491)))

    async def test_wrong_vector_dim_blocked(self):
        self.meta.write_text(json.dumps({"count": 491}), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "向量维度"):
            await self._check(_Client(dim=C.EMBEDDING_DIM + 1))

    async def test_wrong_vector_distance_blocked(self):
        self.meta.write_text(json.dumps({"count": 491}), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "距离度量"):
            await self._check(_Client(distance=models.Distance.DOT))

    async def test_empty_collection_blocked(self):
        with self.assertRaises(RuntimeError):
            await self._check(_Client(count=0))

    async def test_no_meta_falls_back_to_nonempty(self):
        # 无元数据时不阻断（例如手工建的集合），保持原行为
        self.assertIn("491", await self._check(_Client(count=491)))


class HealthWarmupTests(unittest.IsolatedAsyncioTestCase):
    """预热扫描块数必须与可信元数据或集合点数一致。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.meta = Path(tmp.name) / "index_meta.json"
        p = patch.object(C, "INDEX_META", self.meta)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def _context(n_chunks: int):
        return SimpleNamespace(
            store=SimpleNamespace(
                warmup=AsyncMock(return_value={"n_chunks": n_chunks, "elapsed_ms": 1.0})
            )
        )

    async def test_matching_meta_count_passes(self):
        self.meta.write_text(json.dumps({"count": 491}), encoding="utf-8")
        detail = await health._check_warmup(self._context(491))
        self.assertIn("491", detail)

    async def test_mismatched_meta_count_blocked(self):
        self.meta.write_text(json.dumps({"count": 491}), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "预热 490 块与元数据/集合 491 点不符"):
            await health._check_warmup(self._context(490))

    async def test_no_meta_uses_collection_count(self):
        client = SimpleNamespace(count=AsyncMock(return_value=SimpleNamespace(count=491)))
        with patch.object(health.vs, "get_async_client", new=AsyncMock(return_value=client)):
            detail = await health._check_warmup(self._context(491))
        self.assertIn("491", detail)
        client.count.assert_awaited_once()


class DuplicateImpactTests(unittest.TestCase):
    """M8：占用统计不得把探针自身算进 top-k。

    旧实现 `argsort(-scores)[:topk]` 里探针 i 必然入选，同组占用恒定多 1 席，
    于是在没有任何重复的语料上也能报出「满额 5/5」。用两组正交向量构造
    可判定场景：同组 5 块、异组 5 块，剔除自身后同组最多只能占 4 席。
    """

    @staticmethod
    def _corpus() -> tuple[np.ndarray, list[dict]]:
        """5 块同组 + 5 块无组，两组向量正交。"""
        v = np.zeros((10, 2), dtype=np.float32)
        v[0:5] = [1.0, 0.0]
        v[5:10] = [0.0, 1.0]
        chunks = [{"chunk_id": f"c{i:02d}", "dup_group": "g1" if i < 5 else ""} for i in range(10)]
        return v, chunks

    def test_self_match_excluded_from_occupancy(self):
        v, chunks = self._corpus()
        out = checks.duplicate_impact(v, chunks, topk=5)
        self.assertEqual(out["worst"], 4, "同组共 5 块，剔除探针自身后最多 4 席")
        self.assertEqual(out["full_occupied"], 0, "旧实现下同组探针会全部报满额")
        self.assertLess(out["avg_occupied"], 2.5, "旧实现均值 2.75（多算 1 席）")


class VectorAndCollectionChecksTests(unittest.IsolatedAsyncioTestCase):
    """向量层与集合层断言的边界防护与契约校验。"""

    @staticmethod
    def _chunk(idx: int) -> dict:
        return {
            "chunk_id": f"A01#{idx:03d}",
            "doc_id": "A01",
            "doc_title": "测试规程",
            "status": "现行有效",
            "version": "V1.0",
            "family": "对公账户",
            "section": "一、目的",
            "section_span": [],
            "dup_group": "",
            "is_template": False,
            "char_len": 2,
            "page_start": 1,
            "text": f"正文{idx}",
        }

    def test_vector_checks_report_fail_instead_of_crashing_on_row_mismatch(self) -> None:
        chunks = [self._chunk(1), self._chunk(2), self._chunk(3)]
        vectors = np.eye(2, C.EMBEDDING_DIM, dtype=np.float32)
        results = dict((name, ok) for name, ok, _ in checks._assert_vectors(vectors, chunks, 1.0))
        self.assertFalse(results["I1 向量数 = 块数"])
        self.assertFalse(results["I7a 自得分 = 1.0"])
        self.assertFalse(results["I7b top-1 与自己同组"])

    def test_self_retrieval_rejects_norm_greater_than_one(self) -> None:
        chunks = [self._chunk(1), self._chunk(2)]
        vectors = np.eye(2, C.EMBEDDING_DIM, dtype=np.float32) * 2.0
        results = dict((name, ok) for name, ok, _ in checks._assert_vectors(vectors, chunks, 1.0))
        self.assertFalse(results["I3 每行 L2 范数"])
        self.assertFalse(results["I7a 自得分 = 1.0"])

    async def test_collection_checks_deduplicates_sample_ids_and_handles_none_payload(self) -> None:
        chunks = [self._chunk(1), self._chunk(2)]
        col = SimpleNamespace(
            points_count=2,
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(size=4, distance=models.Distance.COSINE)
                )
            ),
        )
        # 点 0 payload 为 None；点 1 缺 doc_title（PAYLOAD_FIELDS 必填）
        p1_payload = dict(chunks[1])
        del p1_payload["doc_title"]
        client = SimpleNamespace(
            retrieve=AsyncMock(
                return_value=[
                    SimpleNamespace(id=0, payload=None),
                    SimpleNamespace(id=1, payload=p1_payload),
                ]
            )
        )
        res = await checks.acollection_checks(client, col, chunks, 4, True, 2, sample=20)
        client.retrieve.assert_awaited_once_with(
            C.QDRANT_COLLECTION, ids=[0, 1], with_payload=True, with_vectors=False
        )
        by_name = {name: (ok, detail) for name, ok, detail in res}
        self.assertFalse(by_name["Q3 text 与源数据一致"][0])
        self.assertIn("抽查 2 块", by_name["Q3 text 与源数据一致"][1])
        self.assertFalse(by_name["Q4 必填 payload 字段齐全"][0])
        self.assertIn("A01#002", by_name["Q4 必填 payload 字段齐全"][1])


if __name__ == "__main__":
    unittest.main()
