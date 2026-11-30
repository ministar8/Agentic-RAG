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

from src.service.store import SessionStore, title_from_question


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
        self.assertIsNone(self.store.get("u2", only_u1.thread_id))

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
        self.assertEqual(self.store.owner_of(meta.thread_id), "u1")
        self.assertIsNone(self.store.owner_of("不存在"))

    def test_owners_maps_every_thread_regardless_of_owner(self):
        a = self.store.create("u1", "u1 的")
        b = self.store.create("u2", "u2 的")
        self.assertEqual(self.store.owners(), {a.thread_id: "u1", b.thread_id: "u2"})

    def test_create_refuses_thread_id_owned_by_someone_else(self):
        meta = self.store.create("u1", "u1 的")
        with self.assertRaises(ValueError):
            self.store.create("u2", "抢", meta.thread_id)
        # 原行一个字都不能变
        self.assertEqual(self.store.get("u1", meta.thread_id).title, "u1 的")

    def test_touch_leaves_other_owner_row_untouched(self):
        meta = self.store.create("u1", "u1 的")
        touched = self.store.touch("u2", meta.thread_id, "别人的问题")
        self.assertEqual(touched.owner, "u1", "返回原归属，交给路由判 404")
        self.assertEqual(self.store.get("u1", meta.thread_id).title, "u1 的")

    def test_rename_keeps_activity_time(self):
        meta = self.store.create("local", "旧标题")
        # 把活跃时间改成过去，再看改名会不会顺手刷新它
        self.store._mem.execute(
            "UPDATE sessions SET updated_at='2020-01-01T00:00:00+00:00' WHERE thread_id=?",
            (meta.thread_id,),
        )
        renamed = self.store.rename("local", meta.thread_id, "新标题")
        self.assertEqual(renamed.title, "新标题")
        self.assertEqual(renamed.updated_at, "2020-01-01T00:00:00+00:00", "改名不算一次活跃")

    def test_rename_reads_back_without_second_transaction(self):
        meta = self.store.create("local", "旧标题")
        with patch.object(
            self.store, "get", side_effect=AssertionError("rename 不应提交后另起事务读回")
        ):
            renamed = self.store.rename("local", meta.thread_id, "新标题")
        self.assertIsNotNone(renamed)
        self.assertEqual(renamed.title, "新标题")
        self.assertEqual(self.store.get("local", meta.thread_id).title, "新标题")

    def test_touch_missing_row_is_internal_error(self):
        meta = self.store.create("local", "标题")
        with (
            patch.object(self.store, "_row", return_value=None),
            self.assertRaisesRegex(RuntimeError, "touch 后未读到会话元数据"),
        ):
            self.store.touch("local", meta.thread_id, "第一次提问")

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

    def test_schema_version_is_recorded(self):
        self.assertEqual(self.store._mem.execute("PRAGMA user_version").fetchone()[0], 1)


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


if __name__ == "__main__":
    unittest.main()
