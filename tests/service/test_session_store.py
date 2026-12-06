"""SessionStore 测试：内存 SQLite 的 CRUD / 归属过滤 / 排序，以及文件 SQLite 的 WAL 与并发写。

与 `test_sessions.py` 的分工：那边走 HTTP 验会话生命周期，这里直接打存储层。
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from src.stores.sessions import _SCHEMA_VERSION, SessionStore, title_from_question


class StoreTests(unittest.TestCase):
    """存储层单测：不经过 HTTP，钉住 upsert 与归属语义。"""

    def setUp(self):
        self.store = SessionStore(":memory:")

    def test_touch_is_idempotent_and_keeps_title(self):
        meta = self.store.touch("local", "t1", "第一次提问是什么材料")
        self.assertEqual(meta.title, title_from_question("第一次提问是什么材料"))
        again = self.store.touch("local", "t1", "第二次问别的")
        self.assertEqual(again.title, meta.title, "已有会话不能被后续问题改名")
        self.assertGreaterEqual(again.updated_at, meta.updated_at)

    def test_get_and_list_filter_by_owner(self):
        self.store.create("u1", "u1 的")
        self.store.create("u2", "u2 的")
        self.assertEqual(len(self.store.list("u1")), 1)
        self.assertEqual(len(self.store.list("u2")), 1)
        only_u1 = self.store.list("u1")[0]
        self.assertIsNone(self.store.get("u2", only_u1.session_id))

    def test_create_or_get_flags_only_the_real_insert(self):
        """201/200 的唯一依据：DO NOTHING 命中时 rowcount 为 0。"""
        first, created_first = self.store.create_or_get("local", "标题", "t-flag")
        again, created_again = self.store.create_or_get("local", "新标题", "t-flag")
        self.assertTrue(created_first)
        self.assertFalse(created_again, "重放必须是幂等命中")
        self.assertEqual(again.session_id, first.session_id)
        self.assertEqual(again.title, "标题", "命中时不覆盖已有标题")
        self.assertEqual(again.created_at, first.created_at)

    def test_title_truncation(self):
        long = "这一句话特别长" * 10
        self.assertTrue(title_from_question(long).endswith("…"))
        self.assertLessEqual(len(title_from_question(long)), 26)

    def test_delete_returns_false_when_absent(self):
        self.assertFalse(self.store.delete("local", "nope"))

    def test_same_second_sessions_are_ordered_newest_first(self):
        # updated_at 只到秒：同秒连建三条时，靠 rowid 兜底才不会退化成插入顺序
        for i in range(3):
            self.store.create("local", f"第{i}条")
        titles = [m.title for m in self.store.list("local")]
        self.assertEqual(titles, ["第2条", "第1条", "第0条"])

    def test_owner_of_reports_real_owner(self):
        meta = self.store.create("u1", "u1 的")
        self.assertEqual(self.store.owner_of(meta.session_id), "u1")
        self.assertIsNone(self.store.owner_of("不存在"))

    def test_owners_maps_every_thread_regardless_of_owner(self):
        a = self.store.create("u1", "u1 的")
        b = self.store.create("u2", "u2 的")
        self.assertEqual(self.store.owners(), {a.session_id: "u1", b.session_id: "u2"})

    def test_create_refuses_session_id_owned_by_someone_else(self):
        meta = self.store.create("u1", "u1 的")
        with self.assertRaises(ValueError):
            self.store.create("u2", "抢", meta.session_id)
        # 原行一个字都不能变
        self.assertEqual(self.store.get("u1", meta.session_id).title, "u1 的")

    def test_touch_leaves_other_owner_row_untouched(self):
        meta = self.store.create("u1", "u1 的")
        touched = self.store.touch("u2", meta.session_id, "别人的问题")
        self.assertEqual(touched.owner, "u1", "返回原归属，交给路由判 404")
        self.assertEqual(self.store.get("u1", meta.session_id).title, "u1 的")

    def test_rename_keeps_activity_time(self):
        meta = self.store.create("local", "旧标题")
        # 把活跃时间改成过去，再看改名会不会顺手刷新它
        self.store._mem.execute(
            "UPDATE sessions SET updated_at='2020-01-01T00:00:00+00:00' WHERE session_id=?",
            (meta.session_id,),
        )
        renamed = self.store.rename("local", meta.session_id, "新标题")
        self.assertEqual(renamed.title, "新标题")
        self.assertEqual(renamed.updated_at, "2020-01-01T00:00:00+00:00", "改名不算一次活跃")

    def test_rename_reads_back_without_second_transaction(self):
        meta = self.store.create("local", "旧标题")
        with patch.object(
            self.store, "get", side_effect=AssertionError("rename 不应提交后另起事务读回")
        ):
            renamed = self.store.rename("local", meta.session_id, "新标题")
        self.assertIsNotNone(renamed)
        self.assertEqual(renamed.title, "新标题")
        self.assertEqual(self.store.get("local", meta.session_id).title, "新标题")

    def test_touch_missing_row_is_internal_error(self):
        meta = self.store.create("local", "标题")
        with (
            patch.object(self.store, "_row", return_value=None),
            self.assertRaisesRegex(RuntimeError, "touch 后未读到会话元数据"),
        ):
            self.store.touch("local", meta.session_id, "第一次提问")

    def test_list_query_uses_index_without_full_scan(self):
        plan = " ".join(
            row[3]
            for row in self.store._mem.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM sessions WHERE owner=?"
                " ORDER BY updated_at DESC, created_at DESC, rowid DESC",
                ("local",),
            )
        )
        self.assertIn("USING INDEX", plan, f"排序应走索引，实际计划：{plan}")
        self.assertNotIn("SCAN sessions", plan, f"不能退化成全表扫描：{plan}")

    def test_schema_version_is_recorded_per_table(self):
        """版本记在 schema_migrations；库级 user_version 保持 0，留给同库其它组件。"""
        row = self.store._mem.execute(
            "SELECT version FROM schema_migrations WHERE scope='sessions'"
        ).fetchone()
        self.assertEqual(row[0], _SCHEMA_VERSION)
        self.assertEqual(
            self.store._mem.execute("PRAGMA user_version").fetchone()[0],
            0,
            "本项目不再占用库级版本槽位",
        )

    def test_foreign_user_version_does_not_block_schema(self):
        """别的组件把 user_version 写到 99，也不能让 sessions 建表被跳过。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shared.db"
            conn = sqlite3.connect(path)
            conn.execute("PRAGMA user_version=99")
            conn.commit()
            conn.close()

            store = SessionStore(path)
            meta = store.create("local", "标题")
            self.assertEqual(store.get("local", meta.session_id).title, "标题")

            conn = sqlite3.connect(path)
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                row = conn.execute(
                    "SELECT version FROM schema_migrations WHERE scope='sessions'"
                ).fetchone()
            finally:
                conn.close()
            self.assertEqual(version, 99, "不能改写别人占用的库级版本")
            self.assertEqual(row[0], _SCHEMA_VERSION)

    def test_blank_owner_or_explicit_session_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.create_or_get("   ", "标题")
        with self.assertRaises(ValueError):
            self.store.create_or_get("local", "标题", "   ")
        with self.assertRaises(ValueError):
            self.store.touch("   ", "t1", "问题")
        with self.assertRaises(ValueError):
            self.store.touch("local", "   ", "问题")

    def test_memory_conn_rolls_back_on_base_exception(self):
        class _Abort(BaseException):
            pass

        with self.assertRaises(_Abort):
            with self.store._conn() as conn:
                conn.execute(
                    "INSERT INTO sessions(session_id, owner, title, created_at, updated_at)"
                    " VALUES('aborted', 'local', '未提交', 't', 't')"
                )
                raise _Abort
        self.assertIsNone(self.store.get("local", "aborted"))


class FileStoreConcurrencyTests(unittest.TestCase):
    """文件 SQLite 的并发写入：临时数据库，不污染运行时 sessions.db。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "sessions.db"
        self.store = SessionStore(self.db)

    def _journal_mode(self) -> str:
        conn = sqlite3.connect(self.db)
        try:
            return str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        finally:
            conn.close()

    def test_wal_and_same_id_create_has_one_winner(self):
        tid = "shared-thread"

        def create(index: int) -> str | None:
            try:
                return self.store.create(f"u{index}", f"title-{index}", tid).owner
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            owners = list(pool.map(create, range(32)))
        winners = {owner for owner in owners if owner is not None}
        self.assertEqual(len(winners), 1)
        self.assertEqual(len(self.store.owners()), 1)
        self.assertEqual(self._journal_mode(), "wal")

    def test_concurrent_touch_keeps_single_owned_row(self):
        tid = "touched-thread"
        self.store.create("local", "固定标题", tid)

        def touch(index: int):
            return self.store.touch("local", tid, f"问题 {index}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(touch, range(64)))
        self.assertTrue(all(row.owner == "local" for row in rows))
        self.assertTrue(all(row.title == "固定标题" for row in rows))
        self.assertEqual(len(self.store.owners()), 1)
        self.assertEqual(self.store.get("local", tid).title, "固定标题")

    def test_concurrent_foreign_touch_never_mutates_owner_row(self):
        tid = "foreign-thread"
        original = self.store.create("u1", "u1 的标题", tid)

        def touch(index: int):
            return self.store.touch("u2", tid, f"别人的问题 {index}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(touch, range(32)))
        self.assertTrue(all(row.owner == "u1" for row in rows))
        current = self.store.get("u1", tid)
        self.assertEqual(current.title, original.title)
        self.assertEqual(current.updated_at, original.updated_at)

    def test_concurrent_renames_return_existing_row(self):
        tid = "renamed-thread"
        self.store.create("local", "旧标题", tid)
        titles = [f"标题 {index}" for index in range(32)]

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(lambda title: self.store.rename("local", tid, title), titles))
        self.assertTrue(all(row is not None for row in rows))
        self.assertEqual(len(self.store.owners()), 1)
        self.assertIn(self.store.get("local", tid).title, titles)


class ReadonlyRetryTests(unittest.TestCase):
    """文件库的短连接在 Windows 上偶发只读：只重放一次，其余错误不重试。

    这个错误在压力实测里约 4.6 万次操作出现一次，靠压测断言不可行，所以这里直接
    给 `_conn` 打桩，把「第一次只读、第二次正常」这个时序钉死。
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = SessionStore(Path(self._tmp.name) / "s.db")

    def test_readonly_is_retried_and_write_succeeds(self):
        real = self.store._conn
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return real()

        with patch.object(self.store, "_conn", side_effect=flaky):
            meta, created = self.store.create_or_get("local", "标题", "tid")
        self.assertEqual(calls["n"], 2, "第一次只读、第二次成功：应恰好重放一次")
        self.assertTrue(created)
        self.assertEqual(meta.title, "标题")

    def test_other_operational_errors_are_not_retried(self):
        calls = {"n": 0}

        def broken():
            calls["n"] += 1
            raise sqlite3.OperationalError("no such column: nope")

        with patch.object(self.store, "_conn", side_effect=broken):
            with self.assertRaises(sqlite3.OperationalError):
                self.store.touch("local", "tid", "第一次提问")
        self.assertEqual(calls["n"], 1, "确定性错误重放只会把日志刷两遍")

    def test_persistent_readonly_gives_up_after_one_retry(self):
        calls = {"n": 0}

        def always():
            calls["n"] += 1
            raise sqlite3.OperationalError("attempt to write a readonly database")

        with patch.object(self.store, "_conn", side_effect=always):
            with self.assertRaises(sqlite3.OperationalError):
                self.store.rename("local", "tid", "新标题")
        self.assertEqual(calls["n"], 2, "重试有上限，不能变成死循环")


if __name__ == "__main__":
    unittest.main()
