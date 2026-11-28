"""会话读投影测试（docs/03 §2.2）：list_sessions / session_history，双后端。"""

from __future__ import annotations

import operator
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, TypedDict
from unittest.mock import patch

from langgraph.graph import END, START, StateGraph

from src.infra import settings as C
from src.infra.checkpointer import build_checkpointer
from src.memory.sessions import list_sessions, session_history


class _S(TypedDict):
    question: str
    turn: int
    history: Annotated[list, operator.add]


def _node(state: _S) -> dict:
    turn = state.get("turn", 0) + 1
    return {
        "turn": turn,
        "question": state["question"],
        "history": [
            {"turn": turn, "question": state["question"], "answer": f"a{turn}", "sources": ["D"]}
        ],
    }


def _graph(cp):
    g = StateGraph(_S)
    g.add_node("n", _node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile(checkpointer=cp)


class _Case(unittest.TestCase):
    @contextmanager
    def sqlite(self):
        cp = build_checkpointer("sqlite")
        try:
            yield cp
        finally:
            cp.conn.close()

    def backends(self):
        yield build_checkpointer("memory")
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"), self.sqlite() as cp:
                yield cp


class ProjectionTests(_Case):
    def test_list_dedup_latest_and_order(self):
        for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                g.invoke(
                    {"question": "q1", "turn": 0, "history": []},
                    {"configurable": {"thread_id": "t1"}},
                )
                g.invoke(
                    {"question": "q2", "turn": 0, "history": []},
                    {"configurable": {"thread_id": "t2"}},
                )
                g.invoke({"question": "q1b"}, {"configurable": {"thread_id": "t1"}})
                sessions = list_sessions(cp)
                self.assertEqual({s["thread_id"] for s in sessions}, {"t1", "t2"})
                by_id = {s["thread_id"]: s for s in sessions}
                self.assertEqual(by_id["t1"]["last_question"], "q1b")
                self.assertEqual(by_id["t2"]["last_question"], "q2")
                self.assertEqual(sessions[0]["thread_id"], "t1")
                self.assertTrue(all(s["updated_at"] for s in sessions))

    def test_history_window(self):
        for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                g.invoke(
                    {"question": "q1", "turn": 0, "history": []},
                    {"configurable": {"thread_id": "t1"}},
                )
                g.invoke({"question": "q1b"}, {"configurable": {"thread_id": "t1"}})
                h = session_history(cp, "t1")
                self.assertEqual(len(h), 2)
                self.assertEqual(h[-1]["question"], "q1b")
                self.assertEqual(h[-1]["sources"], ["D"])

    def test_limit_truncates(self):
        for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                g = _graph(cp)
                for i in range(3):
                    g.invoke(
                        {"question": f"q{i}", "turn": 0, "history": []},
                        {"configurable": {"thread_id": f"t{i}"}},
                    )
                self.assertEqual(len(list_sessions(cp, limit=2)), 2)
                self.assertEqual(len(list_sessions(cp, limit=None)), 3)

    def test_empty_and_unknown(self):
        for cp in self.backends():
            with self.subTest(backend=type(cp).__name__):
                self.assertEqual(list_sessions(cp), [])
                self.assertEqual(session_history(cp, "nope"), [])


if __name__ == "__main__":
    unittest.main()
