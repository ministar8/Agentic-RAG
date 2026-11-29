"""会话管理测试：创建 / 列表 / 重命名 / 删除 / 归属 / 统一异常信封。

与 `test_service.py` 的分工：那边管对话与 SSE 帧，这边只管会话生命周期与错误契约。
会话表用内存 SQLite，每个用例一份；checkpointer 保持默认的内存实现。
"""

from __future__ import annotations

import unittest
import uuid
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from src.service.app import create_app
from src.service.store import DEFAULT_TITLE, SessionStore, title_from_question

PACK = {
    "evidence": [
        {"chunk_id": "A01#001", "rank": 1, "doc_id": "A01", "section": "3.1", "content": "…"}
    ],
    "sources": ["A01"],
    "query_status": "ok",
    "stats": {"top_score": 0.9},
}


class SessionApiTests(unittest.TestCase):
    def setUp(self):
        self._pf = patch("src.service.app.preflight", new=AsyncMock(return_value=[]))
        self._pf.start()
        self._store = patch(
            "src.service.app.build_session_store", return_value=SessionStore(":memory:")
        )
        self._store.start()
        # 只替换检索结果：工具是否被调用、调几次仍由真实链路决定
        self._aretrieve = patch("src.tools.agent_tools.aretrieve")
        self._aretrieve_mock = self._aretrieve.start()

        async def fake_aretrieve(query, *args, **kwargs):
            return PACK

        self._aretrieve_mock.side_effect = fake_aretrieve
        self.app = create_app()
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self._aretrieve.stop()
        self._store.stop()
        self._pf.stop()

    def _create(self, **kw) -> dict:
        r = self.client.post("/api/sessions", json=kw)
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["session"]

    def test_create_returns_session_with_default_title(self):
        s = self._create()
        self.assertEqual(s["title"], DEFAULT_TITLE)
        uuid.UUID(s["thread_id"])  # 必须是合法 UUID，否则前端拿它开不了聊
        self.assertTrue(s["created_at"])
        self.assertEqual(s["created_at"], s["updated_at"])

    def test_create_with_title_and_custom_thread_id(self):
        tid = str(uuid.uuid4())
        s = self._create(title="  开户材料  ", thread_id=tid)
        self.assertEqual(s["thread_id"], tid)
        self.assertEqual(s["title"], "开户材料", "标题应去首尾空白")
        # 同一 thread_id 再建一次不应产生第二条、也不应改标题
        again = self._create(title="别的名字", thread_id=tid)
        self.assertEqual(again["title"], "开户材料")

    def test_create_rejects_blank_title_and_bad_thread_id(self):
        r = self.client.post("/api/sessions", json={"title": "   "})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

        r = self.client.post("/api/sessions", json={"thread_id": "not-a-uuid"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

    def test_list_is_empty_then_contains_created_session(self):
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        s = self._create(title="第一个会话")
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual([r["thread_id"] for r in rows], [s["thread_id"]])
        self.assertEqual(rows[0]["title"], "第一个会话")
        self.assertIn("last_question", rows[0])

    def test_chat_registers_session_with_first_question_as_title(self):
        tid = str(uuid.uuid4())
        r = self.client.post(
            "/api/chat", json={"question": "企业开立基本存款账户需要什么材料", "thread_id": tid}
        )
        self.assertEqual(r.status_code, 200)
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["thread_id"], tid)
        self.assertEqual(rows[0]["title"], title_from_question("企业开立基本存款账户需要什么材料"))

    def test_list_orders_by_recent_activity(self):
        first = self._create(title="先建")
        second = self._create(title="后建")
        # 与「先建后聊」等价：碰一下第一个会话
        self.client.post(
            "/api/chat", json={"question": "再问一次", "thread_id": first["thread_id"]}
        )
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual(rows[0]["thread_id"], first["thread_id"])
        self.assertEqual(rows[1]["thread_id"], second["thread_id"])

    def test_rename_updates_title(self):
        s = self._create(title="旧标题")
        r = self.client.patch(f"/api/sessions/{s['thread_id']}", json={"title": "新标题"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["session"]["title"], "新标题")
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual(rows[0]["title"], "新标题")

    def test_rename_unknown_or_blank(self):
        r = self.client.patch(f"/api/sessions/{uuid.uuid4()}", json={"title": "x"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")

        s = self._create()
        r = self.client.patch(f"/api/sessions/{s['thread_id']}", json={"title": "  "})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

    def test_delete_removes_session_and_history(self):
        tid = str(uuid.uuid4())
        self.client.post("/api/chat", json={"question": "开户要什么材料", "thread_id": tid})
        detail = self.client.get(f"/api/sessions/{tid}")
        self.assertEqual(detail.status_code, 200, "有 checkpoint 就该能读")
        self.assertEqual(len(detail.json()["history"]), 1, "一轮对话应落一条历史")
        r = self.client.delete(f"/api/sessions/{tid}")
        self.assertEqual(r.status_code, 204)
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        # checkpoint 一并删除，否则会在列表里以「首问兜底标题」复活
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)

    def test_delete_unknown_returns_404(self):
        r = self.client.delete(f"/api/sessions/{uuid.uuid4()}")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")

    def test_history_includes_title(self):
        tid = str(uuid.uuid4())
        self.client.post("/api/chat", json={"question": "日累计限额是多少", "thread_id": tid})
        body = self.client.get(f"/api/sessions/{tid}").json()
        self.assertEqual(body["thread_id"], tid)
        self.assertEqual(body["title"], title_from_question("日累计限额是多少"))

    def test_owner_header_isolates_sessions(self):
        mine = self.client.post(
            "/api/sessions", json={"title": "u1 的"}, headers={"X-User-Id": "u1"}
        )
        self.assertEqual(mine.status_code, 201)
        tid = mine.json()["session"]["thread_id"]
        # 默认用户看不到别人的会话，也读不到详情
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)

    def test_create_with_thread_id_of_another_owner_is_rejected(self):
        r = self.client.post("/api/sessions", json={"title": "u1 的"}, headers={"X-User-Id": "u1"})
        tid = r.json()["session"]["thread_id"]
        # 拿别人的 thread_id 建会话：宁可 409，也不能回一个 DB 里不存在的幽灵会话；
        # 文案不能确认「这个 id 存在且属于别人」
        r = self.client.post("/api/sessions", json={"thread_id": tid})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "CONFLICT")
        self.assertEqual(r.json()["message"], "会话已存在")
        self.assertEqual(
            self.client.get("/api/sessions", headers={"X-User-Id": "u1"}).json()["sessions"][0][
                "title"
            ],
            "u1 的",
        )

    def test_first_question_titles_empty_session(self):
        # 「新建会话」建出来是默认标题，首问要把它换成问题，否则侧栏永远显示「新会话」
        s = self._create()
        self.client.post(
            "/api/chat", json={"question": "对公账户开户需要哪些材料", "thread_id": s["thread_id"]}
        )
        row = self.client.get("/api/sessions").json()["sessions"][0]
        self.assertEqual(row["title"], title_from_question("对公账户开户需要哪些材料"))
        self.assertEqual(
            self.client.get(f"/api/sessions/{s['thread_id']}").json()["title"], row["title"]
        )

    def test_first_question_keeps_explicit_title(self):
        s = self._create(title="开户材料清单")
        self.client.post("/api/chat", json={"question": "第二个问题", "thread_id": s["thread_id"]})
        self.assertEqual(
            self.client.get(f"/api/sessions/{s['thread_id']}").json()["title"], "开户材料清单"
        )

    def test_chat_does_not_retitle_active_session(self):
        tid = str(uuid.uuid4())
        self.client.post("/api/chat", json={"question": "第一问", "thread_id": tid})
        self.client.post("/api/chat", json={"question": "第二问完全不同的问题", "thread_id": tid})
        self.assertEqual(
            self.client.get(f"/api/sessions/{tid}").json()["title"], title_from_question("第一问")
        )

    def test_list_hides_other_owners_chatted_session(self):
        tid = str(uuid.uuid4())
        self.client.post(
            "/api/chat",
            json={"question": "u1 的私密问题", "thread_id": tid},
            headers={"X-User-Id": "u1"},
        )
        # checkpoint 投影里没有归属，不查 store 就会把别人的会话当成「老会话」列出来
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        mine = self.client.get("/api/sessions", headers={"X-User-Id": "u1"}).json()["sessions"]
        self.assertEqual([r["thread_id"] for r in mine], [tid])

    def test_rename_legacy_thread_creates_metadata(self):
        tid = str(uuid.uuid4())
        self.client.post("/api/chat", json={"question": "老会话的问题", "thread_id": tid})
        self.app.state.sessions.delete("local", tid)  # 只剩 checkpoint
        r = self.client.patch(f"/api/sessions/{tid}", json={"title": "老会话改名"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["session"]["title"], "老会话改名")
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").json()["title"], "老会话改名")
        # 改名顺手补了 store 行，列表里也能看到
        titles = [x["title"] for x in self.client.get("/api/sessions").json()["sessions"]]
        self.assertIn("老会话改名", titles)

    def test_rename_legacy_thread_is_404_for_other_owner(self):
        tid = str(uuid.uuid4())
        self.client.post(
            "/api/chat",
            json={"question": "u1 的私密问题", "thread_id": tid},
            headers={"X-User-Id": "u1"},
        )
        self.app.state.sessions.delete("u1", tid)  # 老会话对谁都「无主」
        r = self.client.patch(
            f"/api/sessions/{tid}", json={"title": "抢过来"}, headers={"X-User-Id": "u2"}
        )
        self.assertEqual(r.status_code, 404)
        self.assertIsNone(self.app.state.sessions.owner_of(tid), "不能借改名把归属抢走")

    def test_delete_releases_claim(self):
        from src.service import session_access

        tid = self._create()["thread_id"]
        self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 204)
        self.assertFalse(session_access.is_claimed(tid), "删除完必须把占用放掉")

    def test_detail_is_404_for_another_owner(self):
        tid = str(uuid.uuid4())
        self.client.post(
            "/api/chat",
            json={"question": "u1 的私密问题", "thread_id": tid},
            headers={"X-User-Id": "u1"},
        )
        # checkpoint 里没有 owner，不能靠「thread 存在」放行
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)
        self.assertEqual(
            self.client.get(f"/api/sessions/{tid}", headers={"X-User-Id": "u1"}).status_code, 200
        )

    def test_delete_is_404_for_another_owner_and_keeps_history(self):
        tid = str(uuid.uuid4())
        self.client.post(
            "/api/chat",
            json={"question": "u1 的私密问题", "thread_id": tid},
            headers={"X-User-Id": "u1"},
        )
        self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 404)
        # 别人的 checkpoint 一个字都不能少
        detail = self.client.get(f"/api/sessions/{tid}", headers={"X-User-Id": "u1"}).json()
        self.assertEqual(len(detail["history"]), 1)
        self.assertEqual(detail["history"][0]["question"], "u1 的私密问题")

    def test_chat_cannot_take_over_legacy_thread(self):
        tid = str(uuid.uuid4())
        self.client.post(
            "/api/chat",
            json={"question": "u1 的私密问题", "thread_id": tid},
            headers={"X-User-Id": "u1"},
        )
        # 模拟升级前的老会话：只有 checkpoint，没有 store 行
        self.app.state.sessions.delete("u1", tid)
        r = self.client.post(
            "/api/chat",
            json={"question": "u2 插一句话", "thread_id": tid},
            headers={"X-User-Id": "u2"},
        )
        self.assertIn("SESSION_NOT_FOUND", r.text)
        self.assertNotIn("event: done", r.text, "抢会话不能跑出一轮答案")
        # 归属没有被改写，历史也没被追加
        self.assertIsNone(self.app.state.sessions.owner_of(tid))
        self.assertEqual(len(self.client.get(f"/api/sessions/{tid}").json()["history"]), 1)

    def test_delete_while_busy_is_409(self):
        from src.service import session_access

        tid = self._create()["thread_id"]
        self.assertTrue(session_access.try_claim(tid))
        try:
            r = self.client.delete(f"/api/sessions/{tid}")
        finally:
            session_access.release(tid)
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "SESSION_BUSY")

    def test_uppercase_uuid_is_normalized(self):
        up = str(uuid.uuid4()).upper()
        self.client.post("/api/chat", json={"question": "大写 id", "thread_id": up})
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertIn(up.lower(), [r["thread_id"] for r in rows])
        self.assertEqual(self.client.get(f"/api/sessions/{up.lower()}").status_code, 200)

    def test_legacy_detail_title_matches_list(self):
        tid = str(uuid.uuid4())
        self.client.post("/api/chat", json={"question": "企业开户流程是什么", "thread_id": tid})
        self.app.state.sessions.delete("local", tid)  # 变成「只有 checkpoint」的老会话
        listed = self.client.get("/api/sessions").json()["sessions"][0]["title"]
        detail = self.client.get(f"/api/sessions/{tid}").json()["title"]
        self.assertEqual(listed, detail)

    def test_error_frame_does_not_leak_internal_detail(self):
        with patch(
            "src.service.chat.astream", side_effect=RuntimeError("SELECT * FROM secrets 崩了")
        ):
            r = self.client.post(
                "/api/chat",
                json={"question": "q", "thread_id": str(uuid.uuid4())},
                headers={"X-Request-ID": "stream-rid"},
            )
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("secrets", r.text)
        self.assertEqual(r.text.count('"request_id": "stream-rid"'), 1)

    def test_invalid_owner_header_is_400(self):
        r = self.client.get("/api/sessions", headers={"X-User-Id": "bad owner!"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

    def test_error_envelope_carries_request_id(self):
        r = self.client.get("/api/sessions/not-a-uuid")
        self.assertEqual(r.status_code, 400)
        body = r.json()
        self.assertEqual(set(body) >= {"code", "message", "request_id"}, True)
        self.assertTrue(body["request_id"])
        self.assertEqual(r.headers.get("X-Request-ID"), body["request_id"])

    def test_request_id_from_client_is_reused(self):
        r = self.client.get("/api/sessions", headers={"X-Request-ID": "trace-abc"})
        self.assertEqual(r.headers.get("X-Request-ID"), "trace-abc")

    def test_validation_error_uses_same_envelope(self):
        r = self.client.post("/api/sessions", json={"title": 123})
        self.assertEqual(r.status_code, 400)
        body = r.json()
        self.assertEqual(body["code"], "INVALID_ARGUMENT")
        self.assertTrue(body["errors"], "校验错误要带字段级明细")

    def test_unknown_route_uses_same_envelope(self):
        r = self.client.get("/api/nope")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "NOT_FOUND")

    def test_unexpected_error_is_500_without_leaking_detail(self):
        boom = RuntimeError("SELECT * FROM secrets 崩了")
        with patch("src.service.session_service.SessionService.list", side_effect=boom):
            client = TestClient(create_app(), raise_server_exceptions=False)
            with client:
                r = client.get("/api/sessions")
        self.assertEqual(r.status_code, 500)
        body = r.json()
        self.assertEqual(body["code"], "INTERNAL_ERROR")
        self.assertEqual(body["message"], "服务器内部错误")
        self.assertNotIn("secrets", body["message"], "内部细节不能回给客户端")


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


if __name__ == "__main__":
    unittest.main()
