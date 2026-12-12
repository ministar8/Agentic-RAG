"""知识库在线管理与原子热更新单元测试（纯内存，零外部容器）。"""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.errors import install as install_errors
from src.api.routes import register
from src.retrieval.contracts import ChunkRow
from src.retrieval.corpus import CorpusStore
from src.services.errors import BadRequest, NotFound
from src.services.knowledge import KnowledgeService, chunk_markdown


class _InMemoryScanner:
    """模拟 Qdrant 全量扫描器，支持在线增删改并供 CorpusStore.reload() 读回。"""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows: list[dict[str, Any]] = list(rows)

    async def scan(self) -> list[ChunkRow]:
        return [cast(ChunkRow, dict(r)) for r in self.rows]

    async def upsert(
        self, doc_id: str, chunks: Sequence[Mapping[str, Any]], vectors: np.ndarray
    ) -> int:
        assert len(chunks) == len(vectors)
        self.rows = [r for r in self.rows if r["doc_id"] != doc_id]
        self.rows.extend(dict(c) for c in chunks)
        return len(chunks)

    async def update_status(self, doc_id: str, status: str) -> None:
        for r in self.rows:
            if r["doc_id"] == doc_id:
                r["status"] = status

    async def delete(self, doc_id: str) -> None:
        self.rows = [r for r in self.rows if r["doc_id"] != doc_id]


async def _fake_embed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 4), dtype=np.float32)


class KnowledgeServiceTests(unittest.TestCase):
    def _make_service(self) -> tuple[KnowledgeService, CorpusStore, _InMemoryScanner]:
        seed = [
            {
                "chunk_id": "A01#001",
                "doc_id": "A01",
                "doc_title": "全国企业基本存款账户操作规程",
                "status": "现行有效",
                "version": "V2.0",
                "family": "基本户",
                "section": "一、开户材料",
                "section_span": ["一、开户材料"],
                "dup_group": "",
                "is_template": False,
                "char_len": 20,
                "page_start": 1,
                "text": "基本户开户需提供营业执照正本。",
            }
        ]
        scanner = _InMemoryScanner(seed)
        store = CorpusStore(scanner=cast(Any, scanner))
        svc = KnowledgeService(
            store,
            embed_fn=_fake_embed,
            upsert_fn=scanner.upsert,
            update_status_fn=scanner.update_status,
            delete_fn=scanner.delete,
        )
        return svc, store, scanner

    def test_chunk_markdown_splits_sections_and_prepends_title(self):
        md = "## 一、适用范围\n适用于科创企业。\n\n## 二、办理材料\n需提供高新技术企业证书。"
        chunks = chunk_markdown(
            doc_id="A200",
            doc_title="科创企业专项开户细则",
            content=md,
            status="现行有效",
            version="V1.0",
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["chunk_id"], "A200#001")
        self.assertTrue(chunks[0]["text"].startswith("# 科创企业专项开户细则"))
        self.assertEqual(chunks[1]["section"], "二、办理材料")

    def test_full_hot_reload_lifecycle_upload_status_delete(self):
        svc, store, _ = self._make_service()

        async def _run() -> None:
            # 1. 初始列表
            initial = await svc.list_documents()
            self.assertEqual(initial["total_docs"], 1)
            self.assertEqual(initial["active_docs"], 1)

            # 2. 在线上传新文档并热刷新 BM25
            up = await svc.upload_document(
                doc_id="CUSTOM01",
                doc_title="绿色金融专户管理暂行办法",
                content="## 一、开立条件\n绿色低碳示范企业可申请绿色金融专户。",
                status="现行有效",
                version="V1.0",
                family="绿色金融",
            )
            self.assertEqual(up["action"], "upsert")
            self.assertEqual(up["n_chunks"], 1)
            self.assertEqual(up["total_chunks"], 2)
            # 内存 BM25 立即检索命中新文档，无需重启
            hits = store.bm25_index().search("绿色低碳示范企业", top_k=3)
            self.assertTrue(any(h["chunk_id"] == "CUSTOM01#001" for h in hits))

            # 3. 在线切换为已废止并热刷新
            upd = await svc.update_status("CUSTOM01", "已废止")
            self.assertEqual(upd["status"], "已废止")
            self.assertEqual(store.metadata()["CUSTOM01#001"]["status"], "已废止")
            obsolete_list = await svc.list_documents(status="已废止")
            self.assertEqual([d["doc_id"] for d in obsolete_list["documents"]], ["CUSTOM01"])

            # 4. 在线删除并热刷新
            deleted = await svc.delete_document("CUSTOM01")
            self.assertEqual(deleted["action"], "deleted")
            self.assertEqual(deleted["total_chunks"], 1)
            self.assertNotIn("CUSTOM01#001", store.metadata())

        asyncio.run(_run())

    def test_validation_and_not_found_errors(self):
        svc, _, _ = self._make_service()

        async def _run() -> None:
            with self.assertRaises(BadRequest):
                await svc.upload_document(doc_id="bad id!", doc_title="标题", content="正文")
            with self.assertRaises(BadRequest):
                await svc.update_status("A01", "草稿")
            with self.assertRaises(NotFound):
                await svc.delete_document("NON_EXISTENT")

        asyncio.run(_run())

    def test_rest_api_endpoints_round_trip(self):
        svc, _, _ = self._make_service()
        app = FastAPI()
        install_errors(app)
        register(app)
        app.state.auth_enabled = False
        app.state.knowledge_service = svc

        client = TestClient(app)
        r_list = client.get("/api/knowledge/documents")
        self.assertEqual(r_list.status_code, 200)
        self.assertEqual(r_list.json()["total_docs"], 1)

        r_up = client.post(
            "/api/knowledge/documents",
            json={
                "doc_id": "A999",
                "doc_title": "在线测试临时细则",
                "content": "## 一、总则\n支持无停机热更新。",
                "status": "现行有效",
                "version": "V1.0",
            },
        )
        self.assertEqual(r_up.status_code, 201)
        self.assertEqual(r_up.json()["total_chunks"], 2)

        r_patch = client.patch(
            "/api/knowledge/documents/A999/status",
            json={"status": "已废止"},
        )
        self.assertEqual(r_patch.status_code, 200)
        self.assertEqual(r_patch.json()["status"], "已废止")

        r_del = client.delete("/api/knowledge/documents/A999")
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(r_del.json()["total_chunks"], 1)

        r_404 = client.delete("/api/knowledge/documents/A999")
        self.assertEqual(r_404.status_code, 404)


if __name__ == "__main__":
    unittest.main()
