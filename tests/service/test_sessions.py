"""会话 HTTP API 测试：创建 / 列表 / 重命名 / 删除 / 归属 / 对话后自动登记 / 中间件接线。

与 `test_service.py` 的分工：那边管对话与 SSE 帧；存储层见 `test_session_store.py`。
会话表用内存 SQLite，每个用例一份；checkpointer 显式使用内存实现，避免污染仓库 data/。
"""

from __future__ import annotations

import unittest
import uuid
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from src.main import create_app
from src.services import access, run_control, sessions
from src.services.run_control import RunHandle
from src.stores.runs import RunStore
from src.stores.sessions import DEFAULT_TITLE, SessionStore, title_from_question
from src.stores.users import UserStore

PACK = {
    "evidence": [
        {"chunk_id": "A01#001", "rank": 1, "doc_id": "A01", "section": "3.1", "content": "…"}
    ],
    "sources": ["A01"],
    "query_status": "ok",
    "stats": {"top_score": 0.9},
}


class _FakeScope:
    """同步测试里的假取消作用域：只记录有没有被点，不参与真实的 anyio 任务栈。"""

    def __init__(self) -> None:
        self.cancel_called = False

    def cancel(self) -> None:
        self.cancel_called = True


class SessionApiTests(unittest.TestCase):
    def setUp(self):
        self._pf = patch("src.main.preflight", new=AsyncMock(return_value=[]))
        self._pf.start()
        self._cp = patch("src.main.build_checkpointer", new=AsyncMock(return_value=InMemorySaver()))
        self._cp.start()
        self._store = patch("src.main.build_session_store", return_value=SessionStore(":memory:"))
        self._store.start()
        # 运行记录同样换成内存库：不替换会直接写进仓库的 data/sessions.db
        self._runs = patch("src.main.build_run_store", return_value=RunStore(":memory:"))
        self._runs.start()
        self._users = patch("src.main.build_user_store", return_value=UserStore(":memory:"))
        self._users.start()
        self._jwt_secret = patch("src.main.resolve_jwt_secret", return_value="test-jwt-secret")
        self._jwt_secret.start()
        self._auth_off = patch("src.main.C.AUTH_ENABLED", False)
        self._auth_off.start()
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
        self._auth_off.stop()
        self._jwt_secret.stop()
        self._users.stop()
        self._cp.stop()
        self._store.stop()
        self._runs.stop()
        self._pf.stop()

    def _create(self, headers: dict | None = None, **kw) -> dict:
        r = self.client.post("/api/sessions", json=kw, headers=headers)
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["session"]

    def _chat(self, body: dict, headers: dict | None = None, *, register: bool = True):
        """按产品路径发一条消息：先登记会话，再 POST /api/sessions/{id}/messages。

        `register=False` 用来测「会话不存在」的分支。返回原始响应。
        """
        if register:
            self.client.post(
                "/api/sessions", json={"session_id": body["session_id"]}, headers=headers
            )
        return self.client.post(
            f"/api/sessions/{body['session_id']}/messages",
            json={k: v for k, v in body.items() if k != "session_id"},
            headers=headers,
        )

    def test_create_returns_session_with_default_title(self):
        s = self._create()
        self.assertEqual(s["title"], DEFAULT_TITLE)
        uuid.UUID(s["session_id"])  # 必须是合法 UUID，否则前端拿它开不了聊
        self.assertTrue(s["created_at"])
        self.assertEqual(s["created_at"], s["updated_at"])

    def test_create_with_title_and_custom_session_id(self):
        tid = str(uuid.uuid4())
        s = self._create(title="  开户材料  ", session_id=tid)
        self.assertEqual(s["session_id"], tid)
        self.assertEqual(s["title"], "开户材料", "标题应去首尾空白")
        # 同一 session_id 再建一次：不产生第二条、不改标题，且状态码降为 200（幂等命中）
        again = self.client.post("/api/sessions", json={"title": "别的名字", "session_id": tid})
        self.assertEqual(again.status_code, 200, "幂等命中不是「新建」")
        self.assertEqual(again.json()["session"]["title"], "开户材料")

    def test_create_rejects_blank_title_and_bad_session_id(self):
        r = self.client.post("/api/sessions", json={"title": "   "})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

        r = self.client.post("/api/sessions", json={"session_id": "not-a-uuid"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

        r = self.client.post("/api/sessions", json={"session_id": ""})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

        r = self.client.head("/api/nonexistent")
        self.assertEqual(r.status_code, 404)

    def test_list_is_empty_then_contains_created_session(self):
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        s = self._create(title="第一个会话")
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual([r["session_id"] for r in rows], [s["session_id"]])
        self.assertEqual(rows[0]["title"], "第一个会话")
        self.assertIn("last_question", rows[0])

    def test_message_to_unregistered_session_is_404(self):
        # 会话绑定在路径上：没登记过的 id 不能靠「发一条消息」凭空建出来
        tid = str(uuid.uuid4())
        body = {"question": "企业开立基本存款账户需要什么材料", "session_id": tid}
        r = self._chat(body, register=False)
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])

    def test_message_to_another_owners_session_is_404_before_stream(self):
        # 归属校验发生在开流前：拿别人的会话 id 发消息得到的是 HTTP 404，不是 SSE error 帧
        tid = self._create(headers={"X-User-Id": "u1"})["session_id"]
        r = self._chat({"question": "u2 想插话", "session_id": tid}, headers={"X-User-Id": "u2"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")
        self.assertNotIn("event:", r.text)
        detail = self.client.get(f"/api/sessions/{tid}", headers={"X-User-Id": "u1"}).json()
        self.assertEqual(detail["turn_count"], 0, "别人的会话不能被追加消息")
        msgs = self.client.get(f"/api/sessions/{tid}/messages", headers={"X-User-Id": "u1"}).json()
        self.assertEqual(msgs["messages"], [])

    def test_list_orders_by_recent_activity(self):
        first = self._create(title="先建")
        second = self._create(title="后建")
        # 与「先建后聊」等价：碰一下第一个会话
        self._chat({"question": "再问一次", "session_id": first["session_id"]})
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual(rows[0]["session_id"], first["session_id"])
        self.assertEqual(rows[1]["session_id"], second["session_id"])

    def test_rename_updates_title(self):
        s = self._create(title="旧标题")
        r = self.client.patch(f"/api/sessions/{s['session_id']}", json={"title": "新标题"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["session"]["title"], "新标题")
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual(rows[0]["title"], "新标题")

    def test_rename_unknown_or_blank(self):
        r = self.client.patch(f"/api/sessions/{uuid.uuid4()}", json={"title": "x"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")

        s = self._create()
        r = self.client.patch(f"/api/sessions/{s['session_id']}", json={"title": "  "})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

    def test_delete_removes_session_and_history(self):
        tid = str(uuid.uuid4())
        self._chat({"question": "开户要什么材料", "session_id": tid})
        detail = self.client.get(f"/api/sessions/{tid}")
        self.assertEqual(detail.status_code, 200, "有 checkpoint 就该能读")
        self.assertEqual(detail.json()["turn_count"], 1, "一轮对话应落一条历史")
        page = self.client.get(f"/api/sessions/{tid}/messages")
        self.assertEqual(len(page.json()["messages"]), 1)
        self.assertEqual(page.json()["messages"][0]["question"], "开户要什么材料")
        r = self.client.delete(f"/api/sessions/{tid}")
        self.assertEqual(r.status_code, 204)
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        # checkpoint 一并删除，否则会在列表里以「首问兜底标题」复活
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)

    def test_delete_unknown_returns_404(self):
        r = self.client.delete(f"/api/sessions/{uuid.uuid4()}")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")

    def test_delete_twice_does_not_500(self):
        """重复删除不是错误路径：第二次照样 404，且不能把占用留死、把 runs 弄回来。"""
        tid = self._create()["session_id"]
        self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 204)
        again = self.client.delete(f"/api/sessions/{tid}")
        self.assertEqual(again.status_code, 404)
        self.assertEqual(again.json()["code"], "SESSION_NOT_FOUND")
        self.assertEqual(self.app.state.run_store.list_by_session(tid), [])
        self.assertIsNone(self.app.state.session_service.sessions.get("local", tid))

    def test_delete_is_retryable_after_partial_failure(self):
        """中途失败时元数据必须还在：它是「删没删完」的判据，重试才能从头走一遍。"""
        tid = self._create()["session_id"]
        self._chat({"question": "对公账户开户", "session_id": tid})
        self.assertEqual(len(self.app.state.run_store.list_by_session(tid)), 1)
        real = sessions._delete_session_state
        state = {"calls": 0}

        async def flaky(cp, sid):
            state["calls"] += 1
            if state["calls"] == 1:
                raise RuntimeError("checkpoint 删到一半失败")
            await real(cp, sid)

        with patch("src.services.sessions._delete_session_state", flaky):
            # 这个客户端默认把服务端异常抛出来，这里要看真实状态码，单开一个宽松的
            lenient = TestClient(self.app, raise_server_exceptions=False)
            self.assertEqual(lenient.delete(f"/api/sessions/{tid}").status_code, 500)
            # 半失败不留残局：会话仍在、占用已放、运行记录还没删
            self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 200)
            self.assertFalse(access.is_claimed(tid))
            self.assertEqual(len(self.app.state.run_store.list_by_session(tid)), 1)
            self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 204)
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)
        self.assertEqual(self.app.state.run_store.list_by_session(tid), [])

    def test_delete_legacy_session_removes_its_runs(self):
        """只有 checkpoint 的老会话也要连 runs 一起清：否则全局统计里留孤儿行。"""
        tid = str(uuid.uuid4())
        self._chat({"question": "老会话", "session_id": tid})
        self.app.state.session_service.sessions.delete("local", tid)  # 变回「只有 checkpoint」
        self.assertEqual(len(self.app.state.run_store.list_by_session(tid)), 1)
        self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 204)
        self.assertEqual(self.app.state.run_store.list_by_session(tid), [])

    def test_cancel_endpoint_accepts_and_triggers(self):
        """取消幂等：有任务就 trigger 并回 true，连点几次都是 200，不报错。"""
        scope = _FakeScope()
        run_control.register(
            RunHandle(run_id="r-1", session_id=str(uuid.uuid4()), owner="local", scope=scope)
        )
        self.addCleanup(run_control.unregister, "r-1")
        r = self.client.post("/api/runs/r-1/cancel")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"run_id": "r-1", "cancelled": True})
        self.assertTrue(scope.cancel_called)
        # 重复点：句柄还在，照样 200 + true，不会 409/404
        r2 = self.client.post("/api/runs/r-1/cancel")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["cancelled"], True)

    def test_cancel_unknown_or_foreign_run_is_false_not_error(self):
        """没有可取消的任务不算错误：200 + cancelled=false，前端不必写容错分支。"""
        r = self.client.post("/api/runs/nope/cancel")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"run_id": "nope", "cancelled": False})

        scope = _FakeScope()
        run_control.register(
            RunHandle(run_id="r-2", session_id=str(uuid.uuid4()), owner="u1", scope=scope)
        )
        self.addCleanup(run_control.unregister, "r-2")
        r = self.client.post("/api/runs/r-2/cancel")  # 默认用户想取消 u1 的
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["cancelled"], False)
        self.assertFalse(scope.cancel_called, "别人的运行一个字节都不能动")
        # 假阴性不能把句柄弄丢：原主自己还能取消
        self.assertTrue(run_control.cancel("r-2", owner="u1"))

    def test_cancel_after_finish_is_false(self):
        """跑完就注销了：再点停止只会拿到 false，库里状态不会被改写。"""
        scope = _FakeScope()
        run_control.register(
            RunHandle(run_id="r-3", session_id=str(uuid.uuid4()), owner="local", scope=scope)
        )
        run_control.unregister("r-3")
        r = self.client.post("/api/runs/r-3/cancel")
        self.assertEqual(r.json(), {"run_id": "r-3", "cancelled": False})
        self.assertFalse(scope.cancel_called)

    def test_history_includes_title(self):
        tid = str(uuid.uuid4())
        self._chat({"question": "日累计限额是多少", "session_id": tid})
        body = self.client.get(f"/api/sessions/{tid}").json()
        self.assertEqual(body["session_id"], tid)
        self.assertEqual(body["title"], title_from_question("日累计限额是多少"))

    def test_owner_header_isolates_sessions(self):
        mine = self.client.post(
            "/api/sessions", json={"title": "u1 的"}, headers={"X-User-Id": "u1"}
        )
        self.assertEqual(mine.status_code, 201)
        tid = mine.json()["session"]["session_id"]
        # 默认用户看不到别人的会话，也读不到详情
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)

    def test_create_with_session_id_of_another_owner_is_rejected(self):
        r = self.client.post("/api/sessions", json={"title": "u1 的"}, headers={"X-User-Id": "u1"})
        tid = r.json()["session"]["session_id"]
        # 拿别人的 session_id 建会话：宁可 409，也不能回一个 DB 里不存在的幽灵会话；
        # 文案不能确认「这个 id 存在且属于别人」
        r = self.client.post("/api/sessions", json={"session_id": tid})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "CONFLICT")
        self.assertEqual(r.json()["message"], "会话已存在")
        self.assertEqual(
            self.client.get("/api/sessions", headers={"X-User-Id": "u1"}).json()["sessions"][0][
                "title"
            ],
            "u1 的",
        )

    def test_create_invalid_title_precedes_thread_conflict(self):
        r = self.client.post("/api/sessions", json={"title": "u1 的"}, headers={"X-User-Id": "u1"})
        tid = r.json()["session"]["session_id"]
        r = self.client.post("/api/sessions", json={"title": "   ", "session_id": tid})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")
        self.assertEqual(
            self.client.get("/api/sessions", headers={"X-User-Id": "u1"}).json()["sessions"][0][
                "title"
            ],
            "u1 的",
        )

    def test_first_question_titles_empty_session(self):
        # 「新建会话」建出来是默认标题，首问要把它换成问题，否则侧栏永远显示「新会话」
        s = self._create()
        self._chat(
            {"question": "对公账户开户需要哪些材料", "session_id": s["session_id"]},
        )
        row = self.client.get("/api/sessions").json()["sessions"][0]
        self.assertEqual(row["title"], title_from_question("对公账户开户需要哪些材料"))
        self.assertEqual(
            self.client.get(f"/api/sessions/{s['session_id']}").json()["title"], row["title"]
        )

    def test_first_question_keeps_explicit_title(self):
        s = self._create(title="开户材料清单")
        self._chat({"question": "第二个问题", "session_id": s["session_id"]})
        self.assertEqual(
            self.client.get(f"/api/sessions/{s['session_id']}").json()["title"], "开户材料清单"
        )

    def test_chat_does_not_retitle_active_session(self):
        tid = str(uuid.uuid4())
        self._chat({"question": "第一问", "session_id": tid})
        self._chat({"question": "第二问完全不同的问题", "session_id": tid})
        self.assertEqual(
            self.client.get(f"/api/sessions/{tid}").json()["title"], title_from_question("第一问")
        )

    def test_list_hides_other_owners_chatted_session(self):
        tid = str(uuid.uuid4())
        self._chat(
            {"question": "u1 的私密问题", "session_id": tid},
            headers={"X-User-Id": "u1"},
        )
        # checkpoint 投影里没有归属，不查 store 就会把别人的会话当成「老会话」列出来
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])
        mine = self.client.get("/api/sessions", headers={"X-User-Id": "u1"}).json()["sessions"]
        self.assertEqual([r["session_id"] for r in mine], [tid])

    def test_rename_legacy_thread_creates_metadata(self):
        tid = str(uuid.uuid4())
        self._chat({"question": "老会话的问题", "session_id": tid})
        self.app.state.session_service.sessions.delete("local", tid)  # 只剩 checkpoint
        r = self.client.patch(f"/api/sessions/{tid}", json={"title": "老会话改名"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["session"]["title"], "老会话改名")
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").json()["title"], "老会话改名")
        # 改名顺手补了 store 行，列表里也能看到
        titles = [x["title"] for x in self.client.get("/api/sessions").json()["sessions"]]
        self.assertIn("老会话改名", titles)

    def test_rename_legacy_thread_is_404_for_other_owner(self):
        tid = str(uuid.uuid4())
        self._chat(
            {"question": "u1 的私密问题", "session_id": tid},
            headers={"X-User-Id": "u1"},
        )
        self.app.state.session_service.sessions.delete("u1", tid)  # 老会话对谁都「无主」
        r = self.client.patch(
            f"/api/sessions/{tid}", json={"title": "抢过来"}, headers={"X-User-Id": "u2"}
        )
        self.assertEqual(r.status_code, 404)
        self.assertIsNone(
            self.app.state.session_service.sessions.owner_of(tid), "不能借改名把归属抢走"
        )

    def test_delete_releases_claim(self):
        from src.services import access

        tid = self._create()["session_id"]
        self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 204)
        self.assertFalse(access.is_claimed(tid), "删除完必须把占用放掉")

    def test_detail_is_404_for_another_owner(self):
        tid = str(uuid.uuid4())
        self._chat(
            {"question": "u1 的私密问题", "session_id": tid},
            headers={"X-User-Id": "u1"},
        )
        # checkpoint 里没有 owner，不能靠「thread 存在」放行
        self.assertEqual(self.client.get(f"/api/sessions/{tid}").status_code, 404)
        self.assertEqual(
            self.client.get(f"/api/sessions/{tid}", headers={"X-User-Id": "u1"}).status_code, 200
        )

    def test_delete_is_404_for_another_owner_and_keeps_history(self):
        tid = str(uuid.uuid4())
        self._chat(
            {"question": "u1 的私密问题", "session_id": tid},
            headers={"X-User-Id": "u1"},
        )
        self.assertEqual(self.client.delete(f"/api/sessions/{tid}").status_code, 404)
        # 别人的 checkpoint 一个字都不能少
        page = self.client.get(f"/api/sessions/{tid}/messages", headers={"X-User-Id": "u1"}).json()
        self.assertEqual(len(page["messages"]), 1)
        self.assertEqual(page["messages"][0]["question"], "u1 的私密问题")

    def test_chat_cannot_take_over_legacy_thread(self):
        tid = str(uuid.uuid4())
        self._chat(
            {"question": "u1 的私密问题", "session_id": tid},
            headers={"X-User-Id": "u1"},
        )
        # 模拟升级前的老会话：只有 checkpoint，没有 store 行
        self.app.state.session_service.sessions.delete("u1", tid)
        r = self._chat(
            {"question": "u2 插一句话", "session_id": tid},
            headers={"X-User-Id": "u2"},
            register=False,  # 不能借「先登记」把无主的老会话抢过来，直接发消息
        )
        self.assertIn("SESSION_NOT_FOUND", r.text)
        self.assertNotIn("event: done", r.text, "抢会话不能跑出一轮答案")
        # 归属没有被改写，历史也没被追加
        self.assertIsNone(self.app.state.session_service.sessions.owner_of(tid))
        self.assertEqual(
            len(self.client.get(f"/api/sessions/{tid}/messages").json()["messages"]), 1
        )

    def test_delete_while_busy_is_409(self):
        from src.services import access

        tid = self._create()["session_id"]
        self.assertTrue(access.try_claim(tid))
        try:
            r = self.client.delete(f"/api/sessions/{tid}")
        finally:
            access.release(tid)
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "SESSION_BUSY")

    def test_uppercase_uuid_is_normalized(self):
        up = str(uuid.uuid4()).upper()
        self._chat({"question": "大写 id", "session_id": up})
        rows = self.client.get("/api/sessions").json()["sessions"]
        self.assertIn(up.lower(), [r["session_id"] for r in rows])
        self.assertEqual(self.client.get(f"/api/sessions/{up.lower()}").status_code, 200)

    def test_legacy_detail_title_matches_list(self):
        tid = str(uuid.uuid4())
        self._chat({"question": "企业开户流程是什么", "session_id": tid})
        self.app.state.session_service.sessions.delete(
            "local", tid
        )  # 变成「只有 checkpoint」的老会话
        listed = self.client.get("/api/sessions").json()["sessions"][0]["title"]
        detail = self.client.get(f"/api/sessions/{tid}").json()["title"]
        self.assertEqual(listed, detail)

    def test_invalid_owner_header_is_400(self):
        r = self.client.get("/api/sessions", headers={"X-User-Id": "bad owner!"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")

    def test_unexpected_error_is_500_without_leaking_detail(self):
        boom = RuntimeError("SELECT * FROM secrets 崩了")
        with patch("src.services.sessions.SessionService.list", side_effect=boom):
            client = TestClient(create_app(), raise_server_exceptions=False)
            with client:
                r = client.get("/api/sessions")
        self.assertEqual(r.status_code, 500)
        body = r.json()
        self.assertEqual(body["code"], "INTERNAL_ERROR")
        self.assertEqual(body["message"], "服务器内部错误")
        self.assertNotIn("secrets", body["message"], "内部细节不能回给客户端")

    def test_sessions_list_and_history(self):
        body = {"question": "企业开立基本存款账户需要什么材料", "session_id": str(uuid.uuid4())}
        self._chat(body)
        listing = self.client.get("/api/sessions").json()["sessions"]
        self.assertIn(body["session_id"], {s["session_id"] for s in listing})
        detail = self.client.get(f"/api/sessions/{body['session_id']}").json()
        self.assertEqual(detail["turn_count"], 1)
        self.assertNotIn("history", detail, "详情不再捎带消息正文")
        page = self.client.get(f"/api/sessions/{body['session_id']}/messages").json()
        self.assertEqual(len(page["messages"]), 1)
        self.assertEqual(page["messages"][0]["question"], body["question"])
        self.assertEqual(
            page["messages"][0].get("evidence"),
            PACK["evidence"],
            "历史消息接口应从 checkpoint 投影条款原文，供刷新后展示引用抽屉",
        )
        self.assertFalse(page["has_more"])

    def test_messages_page_order_and_empty_cursor(self):
        tid = str(uuid.uuid4())
        self._chat({"question": "唯一一轮", "session_id": tid})
        page = self.client.get(f"/api/sessions/{tid}/messages?limit=20&before=1").json()
        self.assertEqual(page["messages"], [], "before 早于第一轮就是空页")
        self.assertFalse(page["has_more"])
        self.assertEqual(page["turn_count"], 1)

    def test_messages_of_unknown_session_is_404(self):
        r = self.client.get(f"/api/sessions/{uuid.uuid4()}/messages")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")

    def test_messages_limit_is_bounded(self):
        r = self.client.get(f"/api/sessions/{uuid.uuid4()}/messages?limit=0")
        # 越界属于 schema 校验：400 留给「形状对、值不能用」的语义错
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["data"]["errors"][0]["field"], "query.limit")

    def test_messages_before_must_be_positive_turn(self):
        """`before` 是轮次编号（1 起），不是偏移量：0 与非法类型都属于 schema 错。"""
        tid = str(uuid.uuid4())
        self._chat({"question": "唯一一轮", "session_id": tid})
        for query in ("before=0", "before=abc", "before=-3"):
            with self.subTest(query):
                r = self.client.get(f"/api/sessions/{tid}/messages?{query}")
                self.assertEqual(r.status_code, 422, query)
                self.assertEqual(r.json()["data"]["errors"][0]["field"], "query.before")

    def test_session_invalid_uuid(self):
        r = self.client.get("/api/sessions/bad-id")
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
