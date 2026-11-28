"""checkpointer 工厂与 SQLite 持久化测试（docs/03 §2.1，异步 saver 版）。"""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from src.infra import settings as C
from src.infra.checkpointer import build_checkpointer


class _S(TypedDict):
    question: str


async def _echo(state: _S) -> dict:
    return {"question": state["question"]}


def _graph(cp):
    g = StateGraph(_S)
    g.add_node("echo", _echo)
    g.add_edge(START, "echo")
    g.add_edge("echo", END)
    return g.compile(checkpointer=cp)


class _SqliteCase(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def sqlite(self) -> AsyncIterator[AsyncSqliteSaver]:
        # Windows 下连接须在临时目录清理前关闭，否则文件被占用删不掉。
        cp = await build_checkpointer("sqlite")
        try:
            yield cp
        finally:
            await cp.conn.close()


class FactoryTests(_SqliteCase):
    async def test_memory(self):
        self.assertIsInstance(await build_checkpointer("memory"), InMemorySaver)

    async def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            await build_checkpointer("postgres")

    async def test_sqlite_type_and_file(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "s.db"
            with patch.object(C, "SESSION_DB", db):
                async with self.sqlite() as cp:
                    self.assertIsInstance(cp, AsyncSqliteSaver)
                    self.assertTrue(db.exists())


class PersistenceTests(_SqliteCase):
    async def test_survives_new_connection(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                cfg = {"configurable": {"thread_id": "t1"}}
                async with self.sqlite() as cp1:
                    await _graph(cp1).ainvoke({"question": "你好"}, cfg)
                async with self.sqlite() as cp2:
                    tup = await cp2.aget_tuple(cfg)
                    self.assertIsNotNone(tup)
                    self.assertEqual(tup.checkpoint["channel_values"]["question"], "你好")

    async def test_threads_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                async with self.sqlite() as cp:
                    g = _graph(cp)
                    await g.ainvoke({"question": "甲"}, {"configurable": {"thread_id": "a"}})
                    await g.ainvoke({"question": "乙"}, {"configurable": {"thread_id": "b"}})
                async with self.sqlite() as cp2:
                    ta = await cp2.aget_tuple({"configurable": {"thread_id": "a"}})
                    tb = await cp2.aget_tuple({"configurable": {"thread_id": "b"}})
                    self.assertEqual(ta.checkpoint["channel_values"]["question"], "甲")
                    self.assertEqual(tb.checkpoint["channel_values"]["question"], "乙")

    async def test_unknown_thread_none(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                async with self.sqlite() as cp:
                    self.assertIsNone(await cp.aget_tuple({"configurable": {"thread_id": "nope"}}))


if __name__ == "__main__":
    unittest.main()
