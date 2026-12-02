"""会话读投影测试（docs/03 §2.2）：list_sessions 的去重、排序与扫描上界，双后端。"""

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
from src.memory.sessions import list_sessions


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
                self.assertEqual({s["session_id"] for s in sessions}, {"t1", "t2"})
                by_id = {s["session_id"]: s for s in sessions}
                self.assertEqual(by_id["t1"]["last_question"], "q1b")
                self.assertEqual(by_id["t2"]["last_question"], "q2")
                self.assertEqual(sessions[0]["session_id"], "t1")
                self.assertTrue(all(s["updated_at"] for s in sessions))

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

    async def test_subgraph_checkpoints_are_ignored(self):
        """子图 checkpoint 的 state 不含对话、ts 还可能更新：投影只看根图。

        不过滤时的表现是：侧栏副标题变空（子图 state 没有 messages），更新时间取到
        子图 ts，与只读根图的详情接口对不上。
        """
        from types import SimpleNamespace

        def tup(ns: str, ts: str, values: dict[str, object]):
            return SimpleNamespace(
                config={"configurable": {"thread_id": "t1", "checkpoint_ns": ns}},
                checkpoint={"ts": ts, "channel_values": values},
            )

        class _FakeCp:
            async def alist(self, config: object, *, limit: int | None = None):
                yield tup("p:child", "2026-01-02T00:00:00+00:00", {"step": "tool"})
                yield tup(
                    "",
                    "2026-01-01T00:00:00+00:00",
                    {"messages": [HumanMessage(content="真问题")]},
                )

        rows = await list_sessions(_FakeCp(), limit=10)  # type: ignore[arg-type]
        self.assertEqual([r["session_id"] for r in rows], ["t1"])
        self.assertEqual(rows[0]["last_question"], "真问题")
        self.assertEqual(rows[0]["updated_at"], "2026-01-01T00:00:00+00:00", "不能取子图的 ts")

    async def test_scan_limit_bounds_scan(self):
        """扫描条数有上界：会话很少但轮次很多时，不会退化成全表扫描。"""
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                for i in range(3):
                    await g.ainvoke(
                        {"messages": [HumanMessage(content=f"q{i}")], "turn": 0, "history": []},
                        {"configurable": {"thread_id": f"t{i}"}},
                    )
                capped = await list_sessions(cp, limit=None, scan_limit=2)
                self.assertLessEqual(len(capped), 2, "scan_limit 是本次扫描的 checkpoint 上限")
                with self.assertRaises(ValueError):
                    await list_sessions(cp, scan_limit=0)

    async def test_non_positive_limit_rejected(self):
        cp = await build_checkpointer("memory")
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await list_sessions(cp, limit=limit)

    async def test_empty_and_unknown(self):
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                self.assertEqual(await list_sessions(cp), [])


if __name__ == "__main__":
    unittest.main()
