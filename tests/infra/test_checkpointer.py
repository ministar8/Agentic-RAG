"""checkpointer 工厂与 SQLite 持久化测试（docs/03 §2.1，异步 saver 版）。"""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict
from unittest.mock import AsyncMock, patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from src.infra import settings as C
from src.infra.checkpointer import aclose_checkpointer, build_checkpointer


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
    async def test_default_is_sqlite(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                cp = await build_checkpointer()
                try:
                    self.assertIsInstance(cp, AsyncSqliteSaver)
                finally:
                    await cp.conn.close()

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

    async def test_sqlite_setup_failure_closes_connection(self):
        conn = SimpleNamespace(execute=AsyncMock(), close=AsyncMock())
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(C, "SESSION_DB", Path(d) / "s.db"),
            patch("aiosqlite.connect", new=AsyncMock(return_value=conn)),
            patch(
                "langgraph.checkpoint.sqlite.aio.AsyncSqliteSaver.setup",
                new=AsyncMock(side_effect=RuntimeError("setup failed")),
            ),
            self.assertRaisesRegex(RuntimeError, "setup failed"),
        ):
            await build_checkpointer("sqlite")
        conn.close.assert_awaited_once()


class CloseTests(unittest.IsolatedAsyncioTestCase):
    """关闭契约：调用方不该自己去摸 `saver.conn`。"""

    async def test_aclose_closes_the_connection(self):
        class _Conn:
            def __init__(self) -> None:
                self.closed = False

            async def close(self) -> None:
                self.closed = True

        class _Saver:
            def __init__(self) -> None:
                self.conn = _Conn()

        saver: Any = _Saver()
        await aclose_checkpointer(saver)
        self.assertTrue(saver.conn.closed)

    async def test_aclose_real_sqlite_saver(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(C, "SESSION_DB", Path(d) / "s.db"):
                await aclose_checkpointer(await build_checkpointer("sqlite"))

    async def test_aclose_memory_is_noop(self):
        await aclose_checkpointer(await build_checkpointer("memory"))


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
