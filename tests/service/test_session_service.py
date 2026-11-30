"""SessionService 的应用层测试；不经过 FastAPI。"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from langgraph.checkpoint.memory import InMemorySaver

from src.service import session_access
from src.service.errors import Conflict, SessionBusy, SessionNotFound
from src.service.session_service import SessionService
from src.service.store import SessionStore


class SessionServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.store = SessionStore(":memory:")
        self.service = SessionService(checkpointer=InMemorySaver(), sessions=self.store)

    async def test_create_list_detail_rename_delete(self):
        tid = "t1"
        meta = self.service.create("local", "旧标题", tid)
        self.assertEqual(meta.title, "旧标题")
        self.assertEqual(
            await self.service.list("local"),
            [
                {
                    "thread_id": tid,
                    "title": "旧标题",
                    "last_question": "",
                    "created_at": meta.created_at,
                    "updated_at": meta.updated_at,
                }
            ],
        )
        detail = await self.service.detail("local", tid)
        self.assertEqual(detail["title"], "旧标题")
        self.assertEqual(detail["history"], [])
        renamed = await self.service.rename("local", tid, "新标题")
        self.assertEqual(renamed.title, "新标题")
        await self.service.delete("local", tid)
        with self.assertRaises(SessionNotFound):
            await self.service.detail("local", tid)

    async def test_create_conflict_is_neutral(self):
        tid = "t1"
        self.service.create("u1", "u1 的会话", tid)
        with self.assertRaises(Conflict) as ctx:
            self.service.create("local", "抢会话", tid)
        self.assertEqual(str(ctx.exception), "会话已存在")

    async def test_missing_session_errors(self):
        with self.assertRaises(SessionNotFound):
            await self.service.detail("local", "missing")
        with self.assertRaises(SessionNotFound):
            await self.service.rename("local", "missing", "x")
        with self.assertRaises(SessionNotFound):
            await self.service.delete("local", "missing")

    async def test_busy_delete_does_not_release_other_claim(self):
        tid = "t1"
        self.service.create("local", None, tid)
        self.assertTrue(session_access.try_claim(tid))
        self.addCleanup(session_access.release, tid)
        with self.assertRaises(SessionBusy):
            await self.service.delete("local", tid)
        self.assertTrue(session_access.is_claimed(tid))
        self.assertIsNotNone(self.store.get("local", tid))

    async def test_list_hides_other_owners(self):
        self.service.create("u1", "私密", "t1")
        self.assertEqual(await self.service.list("local"), [])
        self.assertEqual(len(await self.service.list("u1")), 1)

    async def test_delete_claims_before_authorization(self):
        tid = "t1"
        self.service.create("local", "标题", tid)
        order: list[str] = []

        def claim(thread_id):
            order.append("claim")
            return session_access.try_claim(thread_id)

        async def authorize(*args, **kwargs):
            order.append("authorize")
            return self.store.get("local", tid)

        with (
            patch("src.service.session_service.try_claim", side_effect=claim),
            patch(
                "src.service.session_service.authorize_session",
                new=AsyncMock(side_effect=authorize),
            ),
        ):
            await self.service.delete("local", tid)
        self.assertEqual(order[:2], ["claim", "authorize"])
        self.assertFalse(session_access.is_claimed(tid))

    async def test_unsupported_checkpoint_delete_keeps_metadata(self):
        class NoDelete:
            async def aget_tuple(self, config):
                raise AssertionError("删除前不应预读 checkpoint")

        tid = "t1"
        self.service.create("local", "标题", tid)
        service = SessionService(checkpointer=NoDelete(), sessions=self.store)
        with self.assertRaisesRegex(RuntimeError, "不支持 delete_thread"):
            await service.delete("local", tid)
        self.assertIsNotNone(self.store.get("local", tid))
        self.assertFalse(session_access.is_claimed(tid))

    async def test_list_rejects_non_positive_limit(self):
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await self.service.list("local", limit)


if __name__ == "__main__":
    unittest.main()
