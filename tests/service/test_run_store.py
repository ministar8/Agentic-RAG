"""RunStore 测试：内存 SQLite 的追加 / 查询 / 聚合 / 按会话删除，以及与 sessions 表共用文件。

与 `test_service.py` 的分工：那边走 HTTP 验「聊天后确实落了一行」，这里直接打存储层。
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.stores.runs import (
    RunRecord,
    RunStore,
    build_run_store,
    record_from_failure,
    record_from_state,
    record_started,
)
from src.stores.sessions import SessionStore
from src.tools.contracts import ToolSuccessTrace


def _record(session_id: str, **overrides: object) -> RunRecord:
    """构造一条最小可用的运行记录；测试按需覆盖个别字段。"""
    base: dict[str, object] = {
        "run_id": f"run-{session_id}",
        "session_id": session_id,
        "turn": 1,
        "status": "ok",
        "route": "policy",
        "model": "stub",
        "channel_id": None,
        "prompt_sha": "abc",
        "latency_ms": 12,
        "tool_calls": 1,
        "trace": [],
        "created_at": "2026-12-02T00:00:00.000+00:00",
    }
    return RunRecord(**{**base, **overrides})  # type: ignore[arg-type]


class RunStoreTests(unittest.TestCase):
    """存储层单测：不经过 HTTP，钉住「只追加、按会话可查、trace 可还原」。"""

    def setUp(self):
        self.store = RunStore(":memory:")

    def test_placeholder_trace_is_stored_as_empty_object(self):
        """占位行用 `{}` 标记「还没产生 trace」，读回统一成空列表。"""
        self.store.add(record_started(run_id="r1", session_id="t1", model="m", channel_id=None))
        stored = self.store._mem.execute(
            "SELECT trace_json FROM runs WHERE run_id='r1'"
        ).fetchone()[0]
        self.assertEqual(stored, "{}")
        self.assertEqual(self.store.list_by_session("t1")[0].trace, [])

    def test_finished_run_replaces_placeholder_with_array(self):
        """终态 upsert 必须把 `{}` 改写成数组，否则占位标记会留在已完成的行上。"""
        self.store.add(record_started(run_id="r1", session_id="t1", model="m", channel_id=None))
        self.store.add(_record("t1", run_id="r1"))
        stored = self.store._mem.execute(
            "SELECT trace_json FROM runs WHERE run_id='r1'"
        ).fetchone()[0]
        self.assertEqual(stored, "[]")

    def test_corrupted_trace_json_is_skipped_not_fatal(self):
        """一行坏 JSON 不能拖垮整页：完好的行照常返回，日志里带 run_id。"""
        self.store.add(_record("t1", run_id="good"))
        self.store.add(_record("t1", run_id="bad"))
        self.store._mem.execute("UPDATE runs SET trace_json='{broken' WHERE run_id='bad'")
        self.store._mem.commit()
        with self.assertLogs("src.stores.runs", level="WARNING") as logs:
            records = self.store.list_by_session("t1")
        self.assertEqual([record.run_id for record in records], ["good"])
        self.assertIn("bad", logs.output[0])

    def test_add_then_read_back_preserves_trace(self):
        trace: list[ToolSuccessTrace] = [
            {
                "node": "rag_search",
                "query": "基本户 材料",
                "ok": True,
                "query_status": "ok",
                "n_evidence": 2,
                "sources": ["A09"],
                "top_score": 0.9,
                "elapsed_ms": 3.5,
                "turn": 1,
            }
        ]
        self.store.add(_record("t1", trace=trace))
        rows = self.store.list_by_session("t1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].trace, trace)
        self.assertEqual(rows[0].tool_calls, 1)

    def test_same_run_id_upserts_instead_of_duplicating(self):
        """占位行先占主键，终态必须改写它：这是「start 之前能查到」的前提。"""
        self.store.add(record_started(run_id="r1", session_id="t1", model="m", channel_id=None))
        self.assertEqual(self.store.list_by_session("t1")[0].status, "running")

        self.store.add(_record("t1", run_id="r1", status="ok", latency_ms=1234))
        rows = self.store.list_by_session("t1")
        self.assertEqual(len(rows), 1, "同 run_id 只能有一行")
        self.assertEqual(rows[0].status, "ok")
        self.assertEqual(rows[0].latency_ms, 1234)

    def test_mark_stale_running_closes_orphans(self):
        """进程被杀留下的 running 行收敛成 interrupted，不混进 generate_error。"""
        self.store.add(record_started(run_id="r1", session_id="t1", model="m", channel_id=None))
        self.store.add(_record("t1", run_id="r2", status="ok"))
        self.assertEqual(self.store.mark_stale_running(), 1)
        rows = {r.run_id: r for r in self.store.list_by_session("t1")}
        self.assertEqual(rows["r1"].status, "interrupted", "进程被杀不是模型失败")
        self.assertEqual(rows["r1"].error, "ProcessKilled")
        self.assertEqual(rows["r2"].status, "ok", "终态行不能被误伤")

    def test_list_orders_newest_first_and_filters_thread(self):
        self.store.add(_record("t1", run_id="a", created_at="2026-12-02T00:00:01.000+00:00"))
        self.store.add(_record("t1", run_id="b", created_at="2026-12-02T00:00:02.000+00:00"))
        self.store.add(_record("t2", run_id="c"))
        self.assertEqual([r.run_id for r in self.store.list_by_session("t1")], ["b", "a"])
        self.assertEqual(self.store.list_by_session("t2")[0].run_id, "c")
        self.assertEqual(len(self.store.list_by_session("t1", limit=1)), 1)
        for bad in (0, -1, True, False):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                self.store.list_by_session("t1", limit=bad)  # type: ignore[arg-type]

    def test_terminal_upsert_preserves_placeholder_model_and_channel_when_none(self):
        self.store.add(
            record_started(run_id="r1", session_id="t1", model="stub", channel_id="aliyun")
        )
        self.store.add(_record("t1", run_id="r1", model=None, channel_id=None))
        row = self.store.list_by_session("t1")[0]
        self.assertEqual(row.model, "stub")
        self.assertEqual(row.channel_id, "aliyun")

    def test_count_by_status_groups(self):
        self.store.add(_record("t1", run_id="a", status="ok"))
        self.store.add(_record("t1", run_id="b", status="citation_invalid"))
        self.store.add(_record("t2", run_id="c", status="ok"))
        self.assertEqual(self.store.count_by_status(), {"ok": 2, "citation_invalid": 1})

    def test_delete_thread_only_removes_that_session(self):
        self.store.add(_record("t1", run_id="a"))
        self.store.add(_record("t2", run_id="b"))
        self.assertEqual(self.store.delete_session("t1"), 1)
        self.assertEqual(self.store.list_by_session("t1"), [])
        self.assertEqual(len(self.store.list_by_session("t2")), 1)
        self.assertEqual(self.store.delete_session("t1"), 0)


class SharedFileTests(unittest.TestCase):
    """`runs` 与 `sessions` 同库共存：建 `runs` 表不能动 `sessions` 的 schema 版本。"""

    def test_runs_table_shows_up_beside_sessions_without_touching_user_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            sessions = SessionStore(path)
            runs = RunStore(path)
            sessions.create("local", "标题")
            runs.add(_record(sessions.list("local")[0].session_id))
            # sqlite3 的 with 只管事务不关连接；Windows 下不关会让临时目录删不掉
            conn = sqlite3.connect(path)
            try:
                tables = {
                    row[0]
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                scope = conn.execute(
                    "SELECT version FROM schema_migrations WHERE scope='sessions'"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertIn("sessions", tables)
            self.assertIn("runs", tables)
            self.assertEqual(version, 0, "库级版本槽位不归本项目")
            self.assertEqual(scope, 2)
            self.assertEqual(len(runs.count_by_status()), 1)

    def test_v1_database_is_migrated_to_session_id_column(self):
        """老库（thread_id 列）打开后列名改成 session_id，原行保留，版本记到表级。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            conn = sqlite3.connect(path)
            conn.executescript(
                "CREATE TABLE sessions (thread_id TEXT PRIMARY KEY, owner TEXT NOT NULL,"
                " title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);"
                "INSERT INTO sessions VALUES('t-old', 'local', '老标题', 'a', 'b');"
                "PRAGMA user_version=99;"  # 别的组件占着这个槽位，也不能影响迁移
            )
            conn.commit()
            conn.close()
            store = SessionStore(path)
            meta = store.get("local", "t-old")
            self.assertIsNotNone(meta)
            self.assertEqual(meta.title, "老标题")
            conn = sqlite3.connect(path)
            try:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                scope = conn.execute(
                    "SELECT version FROM schema_migrations WHERE scope='sessions'"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertIn("session_id", cols)
            self.assertNotIn("thread_id", cols)
            self.assertEqual(version, 99, "库级版本不被改写")
            self.assertEqual(scope, 2)

    def test_v1_runs_migration_drops_legacy_thread_index(self):
        """旧版 `runs` 表改名迁移后清理遗留 `idx_runs_thread`，避免与 `idx_runs_session` 重复。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            conn = sqlite3.connect(path)
            conn.executescript(
                "CREATE TABLE runs ("
                " run_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, turn INTEGER NOT NULL,"
                " status TEXT NOT NULL, route TEXT NOT NULL, model TEXT, channel_id TEXT,"
                " prompt_sha TEXT, latency_ms INTEGER NOT NULL, tool_calls INTEGER NOT NULL,"
                " input_tokens INTEGER, output_tokens INTEGER, error TEXT,"
                " trace_json TEXT NOT NULL, created_at TEXT NOT NULL);"
                "CREATE INDEX idx_runs_thread ON runs(thread_id, created_at);"
            )
            conn.commit()
            conn.close()
            RunStore(path)
            conn = sqlite3.connect(path)
            try:
                indexes = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='runs'"
                    )
                }
            finally:
                conn.close()
            self.assertIn("idx_runs_session", indexes)
            self.assertNotIn("idx_runs_thread", indexes)

    def test_build_run_store_targets_session_db(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.stores.runs.C.SESSION_DB", Path(tmp) / "sessions.db"),
        ):
            store = build_run_store()
            store.add(_record("t1"))
            self.assertEqual(len(store.list_by_session("t1")), 1)


class RecordProjectionTests(unittest.TestCase):
    """从 AgentState 投影运行记录：计数字段来自 trace，错误字段来自失败的工具调用。"""

    def test_record_from_state_counts_tool_calls_and_picks_error(self):
        state = {
            "turn": 3,
            "status": "retrieval_error",
            "route": "policy",
            "trace": [
                {"node": "route", "turn": 3, "action": "policy", "reason": "r", "source": "model"},
                {
                    "node": "rag_search",
                    "query": "q",
                    "ok": False,
                    "error": "ConnectionError",
                    "elapsed_ms": 1.0,
                    "turn": 3,
                },
            ],
            "meta": {"model": "deepseek-chat", "channel_id": "aliyun", "prompt_sha": "sha1"},
        }
        record = record_from_state(state, run_id="r1", session_id="t1", latency_ms=42)
        self.assertEqual(record.turn, 3)
        self.assertEqual(record.status, "retrieval_error")
        self.assertEqual(record.tool_calls, 1, "路由记录不是工具调用，不该被计入")
        self.assertEqual(record.error, "ConnectionError")
        self.assertEqual(record.model, "deepseek-chat")
        self.assertEqual(record.channel_id, "aliyun")
        self.assertIsNone(record.input_tokens)

    def test_record_from_state_defaults_when_state_is_empty(self):
        record = record_from_state({}, run_id="r1", session_id="t1", latency_ms=1)
        self.assertEqual(record.turn, 0)
        self.assertEqual(record.status, "generate_error")
        self.assertEqual(record.error, "EmptyAnswer")
        self.assertEqual(record.tool_calls, 0)
        self.assertIsNone(record.model)

    def test_record_from_state_aligns_error_with_terminal_status(self):
        ok_with_limit = {
            "turn": 1,
            "status": "ok",
            "route": "policy",
            "trace": [
                {
                    "node": "rag_search",
                    "query": "丙",
                    "ok": False,
                    "error": "ToolCallLimitError",
                    "elapsed_ms": 0.1,
                    "turn": 1,
                }
            ],
        }
        self.assertIsNone(
            record_from_state(ok_with_limit, run_id="r-ok", session_id="t1", latency_ms=5).error
        )
        cited_bad = {"turn": 1, "status": "citation_invalid", "route": "policy", "trace": []}
        self.assertEqual(
            record_from_state(cited_bad, run_id="r-bad", session_id="t1", latency_ms=5).error,
            "CitationOutOfRange",
        )

    def test_record_from_failure_marks_generate_error(self):
        record = record_from_failure(
            run_id="r-err", session_id="t1", latency_ms=7, error="LLMError"
        )
        self.assertEqual(record.status, "generate_error")
        self.assertEqual(record.error, "LLMError")
        self.assertEqual(record.trace, [])
        # run_id 必须原样沿用调用方给的值（客户端在 start 帧里看到的就是它），不能被替换
        self.assertEqual(record.run_id, "r-err")
