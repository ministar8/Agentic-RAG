"""ChatService 的应用层测试；不经过 FastAPI 或 SSE。"""

from __future__ import annotations

import asyncio
import unittest
from typing import cast
from unittest.mock import AsyncMock, patch

from src.agents.answer import AnswerValidationError
from src.api.errors import RunCancelled, SessionBusy, SessionNotFound
from src.infra.llm import build_chat_model
from src.retrieval.bootstrap import build_retrieval_context
from src.services import access, run_control
from src.services.chat import ChatCommand, ChatService, ChatStart
from src.stores.runs import RunStore
from src.stores.sessions import SessionStore


class ChatServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = SessionStore(":memory:")
        self.service = ChatService(
            checkpointer=None,
            sessions=self.store,
            retrieval_context=build_retrieval_context(),
            model_factory=build_chat_model,
        )

    async def _events(self, command: ChatCommand, *, owner: str = "local"):
        return [event async for event in self.service.stream(command, owner=owner)]

    async def test_success_projects_response_and_releases_claim(self):
        tid = "t1"

        async def ok(question: str, **kwargs):
            yield "token", "a"
            yield "done", {"answer": "a", "status": "ok"}

        with patch("src.services.chat.astream", ok):
            events = await self._events(ChatCommand("q", tid))
        self.assertEqual([kind for kind, _ in events], ["start", "token", "done"])
        self.assertEqual(events[-1][1]["session_id"], tid)
        # start 与 done 必须是同一个 run_id，否则日志和 runs 表对不上
        started = events[0][1]
        self.assertIsInstance(started, ChatStart)
        self.assertEqual(events[-1][1]["run_id"], started.run_id)
        self.assertEqual(started.session_id, tid)
        self.assertTrue(started.user_message_id and started.assistant_message_id and started.model)
        self.assertIsNotNone(self.store.get("local", tid))
        self.assertFalse(access.is_claimed(tid))

    async def test_authorization_error_does_not_touch_or_claim(self):
        """准入阶段失败：不碰会话、不占位，也不写 runs——这一轮根本没开跑。"""
        tid = "t1"
        self.store.create("other", "别人的会话", tid)
        runs = RunStore(":memory:")
        service = ChatService(
            checkpointer=None,
            sessions=self.store,
            retrieval_context=build_retrieval_context(),
            model_factory=build_chat_model,
            runs=runs,
        )
        events = [event async for event in service.stream(ChatCommand("q", tid))]
        self.assertEqual(events[0][0], "error")
        self.assertIsInstance(events[0][1], SessionNotFound)
        self.assertIsNone(self.store.get("local", tid))
        self.assertFalse(access.is_claimed(tid))
        self.assertEqual(runs.list_by_session(tid), [], "准入失败不该留运行记录")

    async def test_claim_precedes_authorization(self):
        tid = "t1"
        order: list[str] = []

        def claim(session_id):
            order.append("claim")
            return access.try_claim(session_id)

        async def authorize(*args, **kwargs):
            order.append("authorize")
            return None

        async def ok(question: str, **kwargs):
            yield "done", {"answer": "a", "status": "ok"}

        with (
            patch("src.services.chat.try_claim", side_effect=claim),
            patch("src.services.chat.authorize_session", new=AsyncMock(side_effect=authorize)),
            patch("src.services.chat.astream", ok),
        ):
            await self._events(ChatCommand("q", tid))
        self.assertEqual(order[:2], ["claim", "authorize"])
        self.assertFalse(access.is_claimed(tid))

    async def test_busy_session_returns_error_without_releasing_other_claim(self):
        tid = "t1"
        self.assertTrue(access.try_claim(tid))
        self.addCleanup(access.release, tid)
        events = await self._events(ChatCommand("q", tid))
        self.assertEqual(events[0][0], "error")
        self.assertIsInstance(events[0][1], SessionBusy)
        self.assertTrue(access.is_claimed(tid))

    async def test_agent_error_is_event_and_releases_claim(self):
        tid = "t1"

        async def boom(question: str, **kwargs):
            yield "token", "x"
            raise RuntimeError("agent failed")

        with patch("src.services.chat.astream", boom):
            events = await self._events(ChatCommand("q", tid))
        self.assertEqual([kind for kind, _ in events], ["start", "token", "error"])
        self.assertIsInstance(events[-1][1], RuntimeError)
        self.assertFalse(access.is_claimed(tid))

    async def test_answer_validation_error_has_no_token_event(self):
        async def boom(question: str, **kwargs):
            raise AnswerValidationError("结构化答案校验失败")
            yield

        with patch("src.services.chat.astream", boom):
            events = await self._events(ChatCommand("q", "t1"))
        # start 已经发出，随后直接 error：客户端能凭 start 里的 run_id 定位这次失败
        self.assertEqual([kind for kind, _ in events], ["start", "error"])
        self.assertIsInstance(events[-1][1], AnswerValidationError)
        self.assertFalse(access.is_claimed("t1"))

    async def test_cancel_mid_stream_ends_with_cancelled_event(self):
        """取消只掐「图执行」那一段：作用域外还能补一帧终止事件，占用也要放掉。"""
        tid = "t1"
        started = asyncio.Event()

        async def hang(question: str, **kwargs):
            yield "token", "半句"
            started.set()
            await asyncio.Event().wait()  # 永不返回，只能被取消

        runs = RunStore(":memory:")
        service = ChatService(
            checkpointer=None,
            sessions=self.store,
            retrieval_context=build_retrieval_context(),
            model_factory=build_chat_model,
            runs=runs,
        )
        events: list[tuple[str, object]] = []

        async def consume():
            with patch("src.services.chat.astream", hang):
                async for event in service.stream(ChatCommand("q", tid)):
                    events.append(event)
                    if len(events) == 2:  # 收到 start + 第一段 token 后停手，等外部取消
                        started.set()

        task = asyncio.create_task(consume())
        for _ in range(200):
            if len(events) >= 2:
                break
            await asyncio.sleep(0.01)
        self.assertEqual([kind for kind, _ in events], ["start", "token"])
        run_id = cast(ChatStart, events[0][1]).run_id
        self.assertTrue(run_control.cancel(run_id), "句柄必须已经登记，否则取消接口点不到")
        await asyncio.wait_for(task, timeout=5)
        self.assertEqual([kind for kind, _ in events][-1], "error")
        self.assertIsInstance(events[-1][1], RunCancelled)
        self.assertFalse(access.is_claimed(tid), "取消后占用必须放开")
        self.assertIsNone(run_control.lookup(run_id), "取消完要把句柄注销")
        records = runs.list_by_session(tid)
        self.assertEqual(records[0].status, "cancelled", "用户主动停止记 cancelled")
        self.assertEqual(records[0].error, "Cancelled")

    async def test_client_disconnect_records_interrupted(self):
        """连接层取消（不是点停止）记 `interrupted`，与主动停止分开。

        这条路径此前没有用例：取消来自连接层，不经过 `run_control`，走的是
        `except get_cancelled_exc_class()` 那条兜底分支。它守两件事——
        「断连后库里不留 running」，以及「断连不能和用户主动停止混成一个状态」。
        """
        tid = "t1"
        runs = RunStore(":memory:")
        service = ChatService(
            checkpointer=None,
            sessions=self.store,
            retrieval_context=build_retrieval_context(),
            model_factory=build_chat_model,
            runs=runs,
        )
        started = asyncio.Event()

        async def hang(question: str, **kwargs):
            yield "token", "半句"
            started.set()
            await asyncio.Event().wait()  # 永不返回，只能被取消

        async def consume() -> None:
            with patch("src.services.chat.astream", hang):
                async for _ in service.stream(ChatCommand("q", tid)):
                    pass

        task = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()  # 模拟客户端断开：取消直接砸在生成器上，不经过 run_control
        with self.assertRaises(asyncio.CancelledError):
            await task

        records = runs.list_by_session(tid)
        self.assertEqual(len(records), 1, "断连也要留一条终态记录，不能停在 running")
        self.assertEqual(records[0].status, "interrupted", "断连不是用户主动停止")
        self.assertEqual(records[0].error, "ClientDisconnected")
        self.assertFalse(access.is_claimed(tid), "断连后占用必须放开")

    async def test_injected_model_factory_and_context_reach_agent(self):
        factory = build_chat_model
        context = build_retrieval_context()
        seen: dict = {}

        async def ok(question: str, **kwargs):
            seen.update(kwargs)
            yield "done", {"answer": "a", "status": "ok"}

        service = ChatService(
            checkpointer=None,
            sessions=None,
            retrieval_context=context,
            model_factory=factory,
        )
        with patch("src.services.chat.astream", new=ok):
            events = [event async for event in service.stream(ChatCommand("q", "t1"))]
        self.assertEqual(events[-1][0], "done")
        self.assertIs(seen["retrieval_context"], context)
        self.assertIs(seen["model_factory"], factory)

    async def test_cancel_while_yielding_done_never_emits_double_terminal_or_overwrites_ok(self):
        """在 done 帧挂起瞬间触发取消：既不能补发 error，也不能把已落库的 ok 改写成 cancelled。"""
        tid = "t-done-race"
        runs = RunStore(":memory:")
        service = ChatService(
            checkpointer=None,
            sessions=self.store,
            retrieval_context=build_retrieval_context(),
            model_factory=build_chat_model,
            runs=runs,
        )

        async def ok(question: str, **kwargs):
            yield "done", {"status": "ok", "messages": [], "trace": [], "meta": {}}

        events: list[tuple[str, object]] = []
        run_id = ""
        with patch("src.services.chat.astream", new=ok):
            async for event in service.stream(ChatCommand("q", tid)):
                events.append(event)
                if event[0] == "start":
                    run_id = cast(ChatStart, event[1]).run_id
                elif event[0] == "done":
                    # done 发出时句柄已注销，并发点停止应返回 False 且不污染终态
                    self.assertFalse(run_control.cancel(run_id))

        self.assertEqual([kind for kind, _ in events], ["start", "done"])
        self.assertEqual(runs.list_by_session(tid)[0].status, "ok")


if __name__ == "__main__":
    unittest.main()
