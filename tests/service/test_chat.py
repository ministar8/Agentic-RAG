"""ChatService 的应用层测试；不经过 FastAPI 或 SSE。"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from src.agents.answer import AnswerValidationError
from src.infra.llm import build_chat_model
from src.retrieval.bootstrap import build_retrieval_context
from src.service import session_access
from src.service.chat import ChatCommand, ChatService
from src.service.errors import SessionBusy, SessionNotFound
from src.service.store import SessionStore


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

        with patch("src.service.chat.astream", ok):
            events = await self._events(ChatCommand("q", tid))
        self.assertEqual([kind for kind, _ in events], ["token", "done"])
        self.assertEqual(events[-1][1]["thread_id"], tid)
        self.assertIsNotNone(self.store.get("local", tid))
        self.assertFalse(session_access.is_claimed(tid))

    async def test_authorization_error_does_not_touch_or_claim(self):
        tid = "t1"
        self.store.create("other", "别人的会话", tid)
        events = await self._events(ChatCommand("q", tid))
        self.assertEqual(events[0][0], "error")
        self.assertIsInstance(events[0][1], SessionNotFound)
        self.assertIsNone(self.store.get("local", tid))
        self.assertFalse(session_access.is_claimed(tid))

    async def test_claim_precedes_authorization(self):
        tid = "t1"
        order: list[str] = []

        def claim(thread_id):
            order.append("claim")
            return session_access.try_claim(thread_id)

        async def authorize(*args, **kwargs):
            order.append("authorize")
            return None

        async def ok(question: str, **kwargs):
            yield "done", {"answer": "a", "status": "ok"}

        with (
            patch("src.service.chat.try_claim", side_effect=claim),
            patch("src.service.chat.authorize_session", new=AsyncMock(side_effect=authorize)),
            patch("src.service.chat.astream", ok),
        ):
            await self._events(ChatCommand("q", tid))
        self.assertEqual(order[:2], ["claim", "authorize"])
        self.assertFalse(session_access.is_claimed(tid))

    async def test_busy_session_returns_error_without_releasing_other_claim(self):
        tid = "t1"
        self.assertTrue(session_access.try_claim(tid))
        self.addCleanup(session_access.release, tid)
        events = await self._events(ChatCommand("q", tid))
        self.assertEqual(events[0][0], "error")
        self.assertIsInstance(events[0][1], SessionBusy)
        self.assertTrue(session_access.is_claimed(tid))

    async def test_agent_error_is_event_and_releases_claim(self):
        tid = "t1"

        async def boom(question: str, **kwargs):
            yield "token", "x"
            raise RuntimeError("agent failed")

        with patch("src.service.chat.astream", boom):
            events = await self._events(ChatCommand("q", tid))
        self.assertEqual([kind for kind, _ in events], ["token", "error"])
        self.assertIsInstance(events[-1][1], RuntimeError)
        self.assertFalse(session_access.is_claimed(tid))

    async def test_answer_validation_error_has_no_token_event(self):
        async def boom(question: str, **kwargs):
            raise AnswerValidationError("结构化答案校验失败")
            yield

        with patch("src.service.chat.astream", boom):
            events = await self._events(ChatCommand("q", "t1"))
        self.assertEqual([kind for kind, _ in events], ["error"])
        self.assertIsInstance(events[0][1], AnswerValidationError)
        self.assertFalse(session_access.is_claimed("t1"))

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
        with patch("src.service.chat.astream", new=ok):
            events = [event async for event in service.stream(ChatCommand("q", "t1"))]
        self.assertEqual(events[-1][0], "done")
        self.assertIs(seen["retrieval_context"], context)
        self.assertIs(seen["model_factory"], factory)


if __name__ == "__main__":
    unittest.main()
