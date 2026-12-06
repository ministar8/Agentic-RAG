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

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from src.agents.messages import last_human_text, project_turn_evidence
from src.infra import settings as C
from src.infra.checkpointer import build_checkpointer
from src.memory.sessions import list_sessions, session_snapshot, snapshot_from_tuple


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
                top2 = await list_sessions(cp, limit=2)
                self.assertEqual([s["session_id"] for s in top2], ["t2", "t1"])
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
        for limit in (0, -1, True, False):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await list_sessions(cp, limit=limit)
        for scan_limit in (0, -1, True, False):
            with self.subTest(scan_limit=scan_limit), self.assertRaises(ValueError):
                await list_sessions(cp, scan_limit=scan_limit)

    async def test_empty_and_unknown(self):
        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                self.assertEqual(await list_sessions(cp), [])

    async def test_snapshot_projects_turn_evidence_across_backends(self):
        """`include_evidence=True` 从 checkpoint messages 的 ToolMessage artifact 回填每轮证据。"""
        ev1 = [{"chunk_id": "D1#001", "rank": 1, "doc_id": "D1", "content": "第一轮条款"}]
        ev2 = [{"chunk_id": "D2#001", "rank": 1, "doc_id": "D2", "content": "第二轮条款"}]

        async def node_with_tool(state: _S) -> dict:
            turn = state.get("turn", 0) + 1
            question = last_human_text(state["messages"])
            if turn == 1:
                msgs = [
                    ToolMessage(
                        content="[1] D1",
                        name="rag_search",
                        tool_call_id="c1",
                        artifact={"evidence": ev1, "sources": ["D1"]},
                    ),
                    AIMessage(content="答案1[1]"),
                ]
                sources = ["D1"]
            elif turn == 2:
                msgs = [AIMessage(content="你好")]
                sources = []
            else:
                msgs = [
                    ToolMessage(
                        content="[1] D2",
                        name="rag_search",
                        tool_call_id="c3",
                        artifact={"evidence": ev2, "sources": ["D2"]},
                    ),
                    AIMessage(content="答案3[1]"),
                ]
                sources = ["D2"]
            return {
                "turn": turn,
                "messages": msgs,
                "history": [
                    {
                        "turn": turn,
                        "question": question,
                        "answer": msgs[-1].content,
                        "sources": sources,
                    }
                ],
            }

        async for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = StateGraph(_S)
                g.add_node("n", node_with_tool)
                g.add_edge(START, "n")
                g.add_edge("n", END)
                compiled = g.compile(checkpointer=cp)

                cfg = {"configurable": {"thread_id": "ev-thread"}}
                await compiled.ainvoke(
                    {"messages": [HumanMessage(content="问1")], "turn": 0, "history": []}, cfg
                )
                await compiled.ainvoke({"messages": [HumanMessage(content="你好")]}, cfg)
                await compiled.ainvoke({"messages": [HumanMessage(content="问3")]}, cfg)

                light = await session_snapshot(cp, "ev-thread", include_evidence=False)
                self.assertTrue(all("evidence" not in t for t in light["turns"]))

                full = await session_snapshot(cp, "ev-thread", include_evidence=True)
                self.assertEqual(full["turns"][0].get("evidence"), ev1)
                self.assertNotIn("evidence", full["turns"][1])
                self.assertEqual(full["turns"][2].get("evidence"), ev2)

    def test_project_turn_evidence_handles_orphan_interrupted_human_turn(self):
        """中断未落 turns 的孤立 HumanMessage 不应错位污染后续轮次的证据。"""
        ev = [{"chunk_id": "A01#001", "rank": 1, "doc_id": "A01", "content": "正式条款"}]
        messages = [
            HumanMessage(content="中途取消的问题"),
            HumanMessage(content="正式问题"),
            ToolMessage(
                content="[1] A01",
                name="rag_search",
                tool_call_id="c1",
                artifact={"evidence": ev, "sources": ["A01"]},
            ),
            AIMessage(content="正式答案[1]"),
        ]
        turns = [{"turn": 1, "question": "正式问题", "answer": "正式答案[1]", "sources": ["A01"]}]
        projected = project_turn_evidence(messages, turns)
        self.assertEqual(projected[0].get("evidence"), ev)
        self.assertNotIn("evidence", turns[0], "不应原地修改输入的 turns 条目")

    def test_project_turn_evidence_handles_same_question_retry_after_interrupt(self):
        """首轮中断后用户重问同一问题时，不应错配到中断空切片导致丢失证据。"""
        ev = [{"chunk_id": "A01#001", "rank": 1, "doc_id": "A01", "content": "正式条款"}]
        messages = [
            HumanMessage(content="基本户开户材料"),
            HumanMessage(content="基本户开户材料"),
            ToolMessage(
                content="[1] A01",
                name="rag_search",
                tool_call_id="c1",
                artifact={"evidence": ev, "sources": ["A01"]},
            ),
            AIMessage(content="需提供营业执照[1]"),
        ]
        turns = [
            {
                "turn": 1,
                "question": "基本户开户材料",
                "answer": "需提供营业执照[1]",
                "sources": ["A01"],
            }
        ]
        projected = project_turn_evidence(messages, turns)
        self.assertEqual(projected[0].get("evidence"), ev)

    async def test_list_sessions_closes_async_generator_on_early_break(self):
        """早停退出 `alist` 时必须确定性调用 `aclose()`，避免持久化锁悬挂。"""
        from types import SimpleNamespace

        closed = False

        class _TrackingCp:
            async def alist(self, config: object, *, limit: int | None = None):
                nonlocal closed
                try:
                    yield SimpleNamespace(
                        config={"configurable": {"thread_id": "t2", "checkpoint_ns": ""}},
                        checkpoint={"ts": "2026-01-02T00:00:00+00:00", "channel_values": {}},
                    )
                    yield SimpleNamespace(
                        config={"configurable": {"thread_id": "t1", "checkpoint_ns": ""}},
                        checkpoint={"ts": "2026-01-01T00:00:00+00:00", "channel_values": {}},
                    )
                finally:
                    closed = True

        rows = await list_sessions(_TrackingCp(), limit=1)  # type: ignore[arg-type]
        self.assertEqual([r["session_id"] for r in rows], ["t2"])
        self.assertTrue(closed)

    async def test_snapshot_handles_non_int_turns_missing_channels_and_isolates_copies(self):
        """非整数 turn 排序不抛 TypeError，缺 channel_values 不抛 KeyError，且隔离原对象。"""
        from types import SimpleNamespace

        empty_tup = SimpleNamespace(checkpoint={"ts": "2026-01-01T00:00:00+00:00"})
        self.assertEqual(
            snapshot_from_tuple(empty_tup),  # type: ignore[arg-type]
            {"turns": [], "updated_at": "2026-01-01T00:00:00+00:00"},
        )

        raw_sources = ["A01"]
        mixed_tup = SimpleNamespace(
            checkpoint={
                "ts": "2026-01-02T00:00:00+00:00",
                "channel_values": {
                    "turns": [
                        {"turn": 2, "question": "q2", "answer": "a2", "sources": raw_sources},
                        {"turn": "1", "question": "legacy", "answer": "a0", "sources": ["A00"]},
                        {"turn": True, "question": "bool", "answer": "ab", "sources": []},
                        {"turn": 1, "question": "q1", "answer": "a1", "sources": ["A01"]},
                    ]
                },
            }
        )
        snap = snapshot_from_tuple(mixed_tup, include_evidence=False)  # type: ignore[arg-type]
        self.assertEqual([t["question"] for t in snap["turns"]], ["legacy", "bool", "q1", "q2"])
        snap["turns"][-1]["sources"].append("MUTATED")
        self.assertEqual(raw_sources, ["A01"])

    async def test_session_snapshot_blank_session_id_skips_backend(self):
        class _BoomCp:
            async def aget_tuple(self, config: object):
                raise AssertionError("空白 session_id 不应查询后端")

        self.assertEqual(
            await session_snapshot(_BoomCp(), "   "),  # type: ignore[arg-type]
            {"turns": [], "updated_at": ""},
        )


if __name__ == "__main__":
    unittest.main()
