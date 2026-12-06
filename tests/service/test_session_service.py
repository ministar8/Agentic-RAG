"""SessionService 的应用层测试；不经过 FastAPI。"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from langgraph.checkpoint.memory import InMemorySaver

from src.api.errors import Conflict, SessionBusy, SessionNotFound
from src.services import access
from src.services.sessions import SessionService, _session_row
from src.stores.sessions import SessionStore


class _FakeCheckpointer:
    """只回答「最新 state 长什么样」，够 detail / messages 用。

    `history` 缺省时按窗口语义取最后 3 条，模拟老 checkpoint 的 `history` 通道。
    """

    def __init__(self, turns: list[dict], history: list[dict] | None = None) -> None:
        self._values = {"turns": turns, "history": history if history is not None else turns[-3:]}

    async def aget_tuple(self, config: dict) -> object:
        values = self._values

        class _Tuple:
            checkpoint = {"channel_values": values}

        return _Tuple()


class _TimestampedCheckpointer:
    """只回答最新 state，并带上 `ts`；同时数 `aget_tuple` 被读了几次。"""

    def __init__(self, ts: str, turns: list[dict]) -> None:
        self._ts = ts
        self._turns = turns
        self.calls = 0

    async def aget_tuple(self, config: dict) -> object:
        self.calls += 1
        ts, turns = self._ts, self._turns

        class _Tuple:
            checkpoint = {"channel_values": {"turns": turns}, "ts": ts}

        return _Tuple()


class SessionServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.store = SessionStore(":memory:")
        self.service = SessionService(checkpointer=InMemorySaver(), sessions=self.store)

    async def test_foreign_session_is_rejected_before_reading_checkpoint(self):
        """越权请求不能碰对方的 checkpoint：归属裁决在读之前完成。"""
        await self.service.create("u1", "私密", "t1")

        class _NoRead:
            async def aget_tuple(self, config: dict) -> object:
                raise AssertionError("越权请求不该读 checkpoint")

        service = SessionService(checkpointer=_NoRead(), sessions=self.store)
        with self.assertRaises(SessionNotFound):
            await service.detail("local", "t1")
        with self.assertRaises(SessionNotFound):
            await service.messages("local", "t1", limit=20, before=None)

    async def test_detail_time_matches_list_for_legacy(self):
        """老会话：列表里有更新时间，详情不能变成 null——两处共用同一套合并规则。"""
        ts = "2026-03-03T00:00:00.000+00:00"
        turns = [{"turn": 1, "question": "老问题", "answer": "老答案", "sources": []}]
        cp = _TimestampedCheckpointer(ts, turns)
        service = SessionService(checkpointer=cp, sessions=self.store)
        detail = await service.detail("local", "legacy")
        row = _session_row(
            "legacy",
            None,
            {"session_id": "legacy", "last_question": "老问题", "updated_at": ts},
        )
        self.assertEqual(detail["updated_at"], ts, "详情要有 checkpoint 的时间")
        self.assertEqual(detail["updated_at"], row["updated_at"], "列表与详情必须同一口径")
        self.assertIsNone(detail["created_at"], "老会话没有创建时间")
        self.assertEqual(detail["title"], "老问题")
        self.assertEqual(cp.calls, 1, "存在性由快照带出，不该再读一次 checkpoint")

    async def test_messages_reads_checkpoint_once(self):
        """历史分页同样只读一次：快照既给轮次，也给 authorize 的存在性证据。"""
        cp = _TimestampedCheckpointer(
            "2026-03-03T00:00:00.000+00:00",
            [{"turn": 1, "question": "老问题", "answer": "老答案", "sources": []}],
        )
        service = SessionService(checkpointer=cp, sessions=self.store)
        page = await service.messages("local", "legacy", limit=20, before=None)
        self.assertEqual(page["turn_count"], 1)
        self.assertEqual([m["question"] for m in page["messages"]], ["老问题"])
        self.assertEqual(cp.calls, 1, "不该为老会话重复读 checkpoint")

    async def test_non_local_without_sessions_skips_projection(self):
        """非 local 且没有元数据会话：列表必空，连 checkpoint 投影都不查。"""
        with patch("src.services.sessions.list_sessions", new=AsyncMock()) as probe:
            self.assertEqual(await self.service.list("nobody"), [])
        probe.assert_not_awaited()

    async def test_owners_query_only_runs_for_local(self):
        """归属映射只在合并老会话时用；非 local 拉列表不该白扫全表。"""
        await self.service.create("u1", "标题", "t1")
        with patch.object(self.store, "owners", wraps=self.store.owners) as probe:
            await self.service.list("u1")
        probe.assert_not_called()

    async def test_authorize_returns_meta_and_allows_legacy(self):
        """唯一入口：查到的元数据直接返回；老会话返回 None；都没有才 404。"""
        meta, _ = await self.service.create("local", "标题", "t1")
        got = await self.service.authorize("local", "t1")
        self.assertIsNotNone(got)
        self.assertEqual(got.title, meta.title, "调用方不必再查一次")

        # 只有 checkpoint、没有元数据：放行，返回 None 交给调用方决定回退策略
        legacy = SessionService(checkpointer=_FakeCheckpointer([]), sessions=self.store)
        self.assertIsNone(await legacy.authorize("local", "legacy-thread"))

        with self.assertRaises(SessionNotFound):
            await self.service.authorize("local", "missing")

    async def test_old_session_times_are_null_not_empty(self):
        """只有 checkpoint 的老会话：时间字段与详情同口径，缺就是 None，不编空串。"""
        row = _session_row(
            "old",
            None,
            {
                "session_id": "old",
                "last_question": "老问题",
                "updated_at": "2026-01-01T00:00:00.000+00:00",
            },
        )
        self.assertIsNone(row["created_at"])
        self.assertEqual(row["updated_at"], "2026-01-01T00:00:00.000+00:00")
        self.assertEqual(row["title"], "老问题", "没有元数据时标题回退到首问")

        both_empty = _session_row(
            "x", None, {"session_id": "x", "last_question": "", "updated_at": ""}
        )
        self.assertIsNone(both_empty["updated_at"], "两侧都空时不能让空串漏出去")

    async def test_create_list_detail_rename_delete(self):
        tid = "t1"
        meta, created = await self.service.create("local", "旧标题", tid)
        self.assertTrue(created, "第一次创建必须报告「真的插入了」")
        self.assertEqual(meta.title, "旧标题")
        self.assertEqual(
            await self.service.list("local"),
            [
                {
                    "session_id": tid,
                    "title": "旧标题",
                    "last_question": "",
                    "created_at": meta.created_at,
                    "updated_at": meta.updated_at,
                }
            ],
        )
        detail = await self.service.detail("local", tid)
        self.assertEqual(detail["title"], "旧标题")
        self.assertEqual(detail["turn_count"], 0)
        self.assertEqual(
            await self.service.messages("local", tid, limit=20, before=None),
            {"messages": [], "has_more": False, "next_cursor": None, "turn_count": 0},
        )
        renamed = await self.service.rename("local", tid, "新标题")
        self.assertEqual(renamed.title, "新标题")
        await self.service.delete("local", tid)
        with self.assertRaises(SessionNotFound):
            await self.service.detail("local", tid)

    async def test_create_conflict_is_neutral(self):
        tid = "t1"
        await self.service.create("u1", "u1 的会话", tid)
        with self.assertRaises(Conflict) as ctx:
            await self.service.create("local", "抢会话", tid)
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
        await self.service.create("local", None, tid)
        self.assertTrue(access.try_claim(tid))
        self.addCleanup(access.release, tid)
        with self.assertRaises(SessionBusy):
            await self.service.delete("local", tid)
        self.assertTrue(access.is_claimed(tid))
        self.assertIsNotNone(self.store.get("local", tid))

    async def test_list_hides_other_owners(self):
        await self.service.create("u1", "私密", "t1")
        self.assertEqual(await self.service.list("local"), [])
        self.assertEqual(len(await self.service.list("u1")), 1)

    async def test_delete_claims_before_authorization(self):
        tid = "t1"
        await self.service.create("local", "标题", tid)
        order: list[str] = []

        def claim(session_id):
            order.append("claim")
            return access.try_claim(session_id)

        async def authorize(*args, **kwargs):
            order.append("authorize")
            return self.store.get("local", tid), None

        with (
            patch("src.services.sessions.try_claim", side_effect=claim),
            patch(
                "src.services.sessions.authorize_session",
                new=AsyncMock(side_effect=authorize),
            ),
        ):
            await self.service.delete("local", tid)
        self.assertEqual(order[:2], ["claim", "authorize"])
        self.assertFalse(access.is_claimed(tid))

    async def test_unsupported_checkpoint_delete_keeps_metadata(self):
        class NoDelete:
            async def aget_tuple(self, config):
                raise AssertionError("删除前不应预读 checkpoint")

        tid = "t1"
        await self.service.create("local", "标题", tid)
        service = SessionService(checkpointer=NoDelete(), sessions=self.store)
        with self.assertRaisesRegex(RuntimeError, "不支持 delete_thread"):
            await service.delete("local", tid)
        self.assertIsNotNone(self.store.get("local", tid))
        self.assertFalse(access.is_claimed(tid))

    async def test_messages_paginate_backwards_by_turn(self):
        """分页读全量 `turns`，与 3 轮窗口无关：能一页页翻回第一轮。"""
        turns = [
            {"turn": i, "question": f"第 {i} 问", "answer": "a", "sources": []} for i in range(1, 8)
        ]
        service = SessionService(checkpointer=_FakeCheckpointer(turns), sessions=self.store)

        self.assertEqual((await service.detail("local", "t1"))["turn_count"], 7)

        first = await service.messages("local", "t1", limit=3, before=None)
        self.assertEqual([m["turn"] for m in first["messages"]], [5, 6, 7], "首页取最新，页内升序")
        self.assertTrue(first["has_more"])
        self.assertEqual(first["next_cursor"], 5)

        second = await service.messages("local", "t1", limit=3, before=first["next_cursor"])
        self.assertEqual([m["turn"] for m in second["messages"]], [2, 3, 4])
        self.assertEqual(second["next_cursor"], 2)

        third = await service.messages("local", "t1", limit=3, before=second["next_cursor"])
        self.assertEqual([m["turn"] for m in third["messages"]], [1])
        self.assertFalse(third["has_more"], "到底了要给 false，否则前端会一直点")
        self.assertIsNone(third["next_cursor"])
        self.assertEqual(third["turn_count"], 7, "turn_count 是总数，与页大小无关")

    async def test_messages_fall_back_to_history_window_for_legacy_state(self):
        """老 checkpoint 没有 `turns` 通道：退回窗口里那几条，不要假装没有历史。"""
        history = [
            {"turn": i, "question": f"老 {i}", "answer": "a", "sources": []} for i in (5, 6, 7)
        ]
        service = SessionService(
            checkpointer=_FakeCheckpointer([], history=history), sessions=self.store
        )
        page = await service.messages("local", "t1", limit=20, before=None)
        self.assertEqual([m["turn"] for m in page["messages"]], [5, 6, 7])

    async def test_messages_untagged_items_still_have_cursor(self):
        """条目缺 `turn` 时按位置补序号：否则游标是 None，「加载更早」点了原地不动。"""
        turns = [{"question": f"无轮次 {i}", "answer": "a"} for i in range(4)]
        service = SessionService(checkpointer=_FakeCheckpointer(turns), sessions=self.store)
        first = await service.messages("local", "t1", limit=2, before=None)
        self.assertEqual([m["question"] for m in first["messages"]], ["无轮次 2", "无轮次 3"])
        self.assertEqual(first["next_cursor"], 3)
        second = await service.messages("local", "t1", limit=2, before=3)
        self.assertEqual([m["question"] for m in second["messages"]], ["无轮次 0", "无轮次 1"])
        self.assertFalse(second["has_more"])

    async def test_list_rejects_non_positive_limit(self):
        for limit in (0, -1, True, False):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await self.service.list("local", limit)  # type: ignore[arg-type]

    async def test_messages_reject_non_positive_limit(self):
        """limit=0 会让 `older[-0:]` 退化成整段历史：分页静默失效比报错难查。"""
        for limit in (0, -1, True, False):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await self.service.messages("local", "t1", limit=limit, before=None)  # type: ignore[arg-type]

    async def test_list_keeps_owner_projection_even_when_other_users_are_more_active(self):
        """多用户场景下他人更新的会话不应挤掉当前用户的 last_question 投影。"""
        await self.service.create("alice", "Alice 会话", "alice-1")
        projections = [
            {
                "session_id": "bob-1",
                "last_question": "Bob 问题1",
                "updated_at": "2026-04-02T00:00:00+00:00",
            },
            {
                "session_id": "bob-2",
                "last_question": "Bob 问题2",
                "updated_at": "2026-04-01T00:00:00+00:00",
            },
            {
                "session_id": "alice-1",
                "last_question": "Alice 最近问题",
                "updated_at": "2026-03-01T00:00:00+00:00",
            },
        ]

        async def fake_list_sessions(cp, limit=None, **kwargs):
            return projections if limit is None else projections[:limit]

        with patch("src.services.sessions.list_sessions", side_effect=fake_list_sessions):
            rows = await self.service.list("alice", limit=1)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["last_question"], "Alice 最近问题")

    async def test_messages_ignores_bool_turn_for_cursor(self):
        turns = [
            {"turn": True, "question": "脏1", "answer": "a"},
            {"turn": True, "question": "脏2", "answer": "b"},
        ]
        service = SessionService(checkpointer=_FakeCheckpointer(turns), sessions=self.store)
        page = await service.messages("local", "t1", limit=1, before=None)
        self.assertIs(type(page["next_cursor"]), int)
        self.assertEqual(page["next_cursor"], 2)

    async def test_create_conflict_with_whitespace_padded_session_id(self):
        await self.service.create("u1", "u1 会话", "t1")
        with self.assertRaises(Conflict):
            await self.service.create("local", "抢会话", "  t1  ")


if __name__ == "__main__":
    unittest.main()
