"""会话读投影测试（docs/03 §2.2）：list_sessions / session_history，双后端。"""

from __future__ import annotations

import operator
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from unittest.mock import patch

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from src.agents.messages import last_human_text
from src.infra import settings as C
from src.infra.checkpointer import build_checkpointer
from src.memory.sessions import list_sessions, session_history


class _S(MessagesState):
    turn: int
    history: Annotated[list, operator.add]


async def _node(state: _S) -> dict:
    turn = state.get("turn", 0) + 1
    question = last_human_text(state["messages"])
    return {
        "turn": turn,
        "history": [{"turn": turn, "question": question, "answer": f"a{turn}", "sources": ["D"]}],
    }


def _graph(cp):
    g = StateGraph(_S)
    g.add_node("n", _node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile(checkpointer=cp)


class _Case(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def sqlite(self) -> AsyncIterator:
        cp = await build_checkpointer("sqlite")
        try:
            yield cp
        finally:
            await cp.conn.close()

    async def backends(self):
        yield await build_checkpointer("memory")
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                async with self.sqlite() as cp:
                    yield cp


class ProjectionTests(_Case):
    async def test_list_dedup_latest_and_order(self):
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                await g.ainvoke(
                    {"messages": [HumanMessage(content="q1")], "turn": 0, "history": []},
                    {"configurable": {"thread_id": "t1"}},
                )
                await g.ainvoke(
                    {"messages": [HumanMessage(content="q2")], "turn": 0, "history": []},
                    {"configurable": {"thread_id": "t2"}},
                )
                await g.ainvoke(
                    {"messages": [HumanMessage(content="q1b")]},
                    {"configurable": {"thread_id": "t1"}},
                )
                sessions = await list_sessions(cp)
                self.assertEqual({s["thread_id"] for s in sessions}, {"t1", "t2"})
                by_id = {s["thread_id"]: s for s in sessions}
                self.assertEqual(by_id["t1"]["last_question"], "q1b")
                self.assertEqual(by_id["t2"]["last_question"], "q2")
                self.assertEqual(sessions[0]["thread_id"], "t1")
                self.assertTrue(all(s["updated_at"] for s in sessions))

    async def test_history_window(self):
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                await g.ainvoke(
                    {"messages": [HumanMessage(content="q1")], "turn": 0, "history": []},
                    {"configurable": {"thread_id": "t1"}},
                )
                await g.ainvoke(
                    {"messages": [HumanMessage(content="q1b")]},
                    {"configurable": {"thread_id": "t1"}},
                )
                h = await session_history(cp, "t1")
                self.assertEqual(len(h), 2)
                self.assertEqual(h[-1]["question"], "q1b")
                self.assertEqual(h[-1]["sources"], ["D"])
                self.assertEqual(set(h[-1]), {"turn", "question", "answer", "sources"})

    async def test_limit_truncates(self):
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                for i in range(3):
                    await g.ainvoke(
                        {"messages": [HumanMessage(content=f"q{i}")], "turn": 0, "history": []},
                        {"configurable": {"thread_id": f"t{i}"}},
                    )
                self.assertEqual(len(await list_sessions(cp, limit=2)), 2)
                self.assertEqual(len(await list_sessions(cp, limit=None)), 3)

    async def test_non_positive_limit_rejected(self):
        cp = await build_checkpointer("memory")
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await list_sessions(cp, limit=limit)

    async def test_empty_and_unknown(self):
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                self.assertEqual(await list_sessions(cp), [])
                self.assertEqual(await session_history(cp, "nope"), [])


if __name__ == "__main__":
    unittest.main()
