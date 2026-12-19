"""知识库在线管理与原子热更新单元测试（纯内存，零外部容器）。"""

from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.errors import install as install_errors
from src.api.routes import register
from src.retrieval.contracts import ChunkRow
from src.retrieval.corpus import CorpusStore
from src.services.auth import AuthService
from src.services.errors import BadRequest, NotFound
from src.services.knowledge import KnowledgeService, chunk_markdown
from src.stores.users import UserStore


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

        # 单行超长无换行段落可自动安全折行切块，不抛出 HARD_MAX 异常
        long_md = "## 一、细则\n" + ("对公账户核验条款。" * 120)
        long_chunks = chunk_markdown(
            doc_id="A201",
            doc_title="超长段落测试细则",
            content=long_md,
        )
        self.assertGreaterEqual(len(long_chunks), 2)
        self.assertTrue(all(c["section"] == "一、细则" for c in long_chunks))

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
                await svc.upload_document(
                    doc_id="A02", doc_title="标题", content="正文", version="V" * 33
                )
            with self.assertRaises(BadRequest):
                await svc.upload_document(
                    doc_id="A02", doc_title="标题", content="正文", family="族" * 65
                )
            with self.assertRaises(BadRequest):
                await svc.upload_document(
                    doc_id="A02", doc_title="标题", content="正文", effective_date="2" * 33
                )
            with self.assertRaises(BadRequest):
                await svc.list_documents(keyword="k" * 101)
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

        r_kw_too_long = client.get("/api/knowledge/documents", params={"keyword": "k" * 101})
        self.assertEqual(r_kw_too_long.status_code, 422)
        self.assertEqual(r_kw_too_long.json()["code"], "INVALID_ARGUMENT")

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


class KnowledgeRbacTests(unittest.TestCase):
    def _make_app(self, admin_usernames: tuple[str, ...] = ()) -> tuple[TestClient, UserStore]:
        svc, _, _ = KnowledgeServiceTests()._make_service()
        users = UserStore(":memory:")
        auth = AuthService(
            users=users,
            secret="test-rbac-secret-key",
            admin_usernames=admin_usernames,
        )
        app = FastAPI()
        install_errors(app)
        register(app)
        app.state.auth_enabled = True
        app.state.auth_service = auth
        app.state.knowledge_service = svc
        return TestClient(app), users

    def test_first_user_is_admin_and_second_user_is_forbidden_from_mutations(self):
        client, _ = self._make_app()

        # 首个注册用户自动成为 admin
        r1 = client.post("/api/auth/register", json={"username": "boss", "password": "password123"})
        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r1.json()["user"]["role"], "admin")
        admin_hdr = {"Authorization": f"Bearer {r1.json()['access_token']}"}

        # 第二个注册用户默认为普通 user
        r2 = client.post(
            "/api/auth/register", json={"username": "staff", "password": "password123"}
        )
        self.assertEqual(r2.status_code, 201)
        self.assertEqual(r2.json()["user"]["role"], "user")
        user_hdr = {"Authorization": f"Bearer {r2.json()['access_token']}"}

        # 普通用户可以只读查看知识库列表
        self.assertEqual(client.get("/api/knowledge/documents", headers=user_hdr).status_code, 200)

        # 普通用户执行写操作全部返回 403 FORBIDDEN
        payload = {
            "doc_id": "A901",
            "doc_title": "普通用户尝试上传",
            "content": "## 一、总则\n无权限写入。",
            "status": "现行有效",
            "version": "V1.0",
        }
        r_forbid_post = client.post("/api/knowledge/documents", json=payload, headers=user_hdr)
        self.assertEqual(r_forbid_post.status_code, 403)
        self.assertEqual(r_forbid_post.json()["code"], "FORBIDDEN")

        r_forbid_patch = client.patch(
            "/api/knowledge/documents/A01/status",
            json={"status": "已废止"},
            headers=user_hdr,
        )
        self.assertEqual(r_forbid_patch.status_code, 403)
        self.assertEqual(r_forbid_patch.json()["code"], "FORBIDDEN")

        r_forbid_del = client.delete("/api/knowledge/documents/A01", headers=user_hdr)
        self.assertEqual(r_forbid_del.status_code, 403)
        self.assertEqual(r_forbid_del.json()["code"], "FORBIDDEN")

        # 管理员执行写操作全部放行
        self.assertEqual(
            client.post("/api/knowledge/documents", json=payload, headers=admin_hdr).status_code,
            201,
        )
        self.assertEqual(
            client.patch(
                "/api/knowledge/documents/A901/status",
                json={"status": "已废止"},
                headers=admin_hdr,
            ).status_code,
            200,
        )
        self.assertEqual(
            client.delete("/api/knowledge/documents/A901", headers=admin_hdr).status_code,
            200,
        )

    def test_admin_whitelist_and_legacy_db_migration(self):
        client, users = self._make_app(admin_usernames=("OpsAdmin",))
        r1 = client.post(
            "/api/auth/register", json={"username": "first", "password": "password123"}
        )
        self.assertEqual(r1.json()["user"]["role"], "admin")
        # 第二位命中白名单（忽略大小写）同样获得 admin
        r2 = client.post(
            "/api/auth/register", json={"username": "opsadmin", "password": "password123"}
        )
        self.assertEqual(r2.json()["user"]["role"], "admin")
        # 手动降权生效
        self.assertTrue(users.set_role(r2.json()["user"]["user_id"], "user"))
        updated = users.get_by_username("opsadmin")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated.role, "user")

        # 模拟旧版无 role 列的 SQLite 库自动迁移
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE users ("
                "user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE, "
                "password_hash TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO users VALUES('u1', 'olduser', 'hash', '2026-01-01', '2026-01-01')"
            )
            conn.commit()
            conn.close()

            migrated = UserStore(db_path)
            rec = migrated.get_by_id("u1")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec.role, "user")


if __name__ == "__main__":
    unittest.main()
