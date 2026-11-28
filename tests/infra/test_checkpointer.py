"""checkpointer 工厂与 SQLite 持久化测试（docs/03 §2.1）。"""

from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.infra import settings as C
from src.infra.checkpointer import build_checkpointer


class _S(TypedDict):
    question: str


def _echo(state: _S) -> dict:
    return {"question": state["question"]}


def _graph(cp):
    g = StateGraph(_S)
    g.add_node("echo", _echo)
    g.add_edge(START, "echo")
    g.add_edge("echo", END)
    return g.compile(checkpointer=cp)


class _SqliteCase(unittest.TestCase):
    @contextmanager
    def sqlite(self):
        # Windows 下连接须在临时目录清理前关闭，否则文件被占用删不掉。
        cp = build_checkpointer("sqlite")
        try:
            yield cp
        finally:
            cp.conn.close()


class FactoryTests(_SqliteCase):
    def test_memory(self):
        self.assertIsInstance(build_checkpointer("memory"), InMemorySaver)

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            build_checkpointer("postgres")

    def test_sqlite_type_and_file(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "s.db"
            with patch.object(C, "SESSION_DB", db), self.sqlite() as cp:
                self.assertIsInstance(cp, SqliteSaver)
                self.assertTrue(db.exists())


class PersistenceTests(_SqliteCase):
    def test_survives_new_connection(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                cfg = {"configurable": {"thread_id": "t1"}}
                with self.sqlite() as cp1:
                    _graph(cp1).invoke({"question": "你好"}, cfg)
                with self.sqlite() as cp2:
                    tup = cp2.get_tuple(cfg)
                    self.assertIsNotNone(tup)
                    self.assertEqual(tup.checkpoint["channel_values"]["question"], "你好")

    def test_threads_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                with self.sqlite() as cp:
                    g = _graph(cp)
                    g.invoke({"question": "甲"}, {"configurable": {"thread_id": "a"}})
                    g.invoke({"question": "乙"}, {"configurable": {"thread_id": "b"}})
                with self.sqlite() as cp2:
                    ta = cp2.get_tuple({"configurable": {"thread_id": "a"}})
                    tb = cp2.get_tuple({"configurable": {"thread_id": "b"}})
                    self.assertEqual(ta.checkpoint["channel_values"]["question"], "甲")
                    self.assertEqual(tb.checkpoint["channel_values"]["question"], "乙")

    def test_unknown_thread_none(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"), self.sqlite() as cp:
                self.assertIsNone(cp.get_tuple({"configurable": {"thread_id": "nope"}}))


if __name__ == "__main__":
    unittest.main()
