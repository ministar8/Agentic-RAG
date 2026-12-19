"""FastAPI 服务测试（docs/03 §1）：SSE 帧序 / 400 校验 / 密钥不泄漏 / 会话 / 错误帧。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from src.api import routes
from src.api.contracts import (
    HealthResponse,
    ModelChannel,
    ModelDefaults,
    ModelsResponse,
    SessionDetailResponse,
    SessionListResponse,
    SessionMessagesResponse,
    SessionMetaResponse,
    SessionResponse,
    SessionRow,
)
from src.infra.llm import LLMError, build_chat_model
from src.main import create_app, lifespan
from src.retrieval.bootstrap import build_retrieval_context
from src.retrieval.context import RetrievalContext
from src.services import access
from src.services.auth import AuthService
from src.services.chat import ChatCommand, ChatService
from src.services.errors import ServiceError
from src.services.health import Check, StartupError, _timed, report
from src.services.sessions import SessionService
from src.stores.runs import RunStore
from src.stores.sessions import SessionStore
from src.stores.users import UserStore

FAKE_PACK = {
    "evidence": [
        {
            "chunk_id": "A09#001",
            "doc_id": "A09",
            "doc_title": "账户管理",
            "version": "V4.2",
            "status": "现行有效",
            "section": "申请材料",
            "content": "需营业执照",
            "score": 0.9,
            "rank": 1,
            "hit_by": ["semantic", "keyword"],
        },
        {
            "chunk_id": "A14#001",
            "doc_id": "A14",
            "doc_title": "开户规程",
            "version": "V1",
            "status": "现行有效",
            "section": "材料",
            "content": "需身份证明",
            "score": 0.8,
            "rank": 2,
            "hit_by": ["semantic"],
        },
    ],
    "sources": ["A09《账户管理》", "A14《开户规程》"],
    "query_status": "ok",
    "stats": {"top_score": 0.9},
}


def parse_sse(text: str) -> list[dict]:
    """按空行切帧；纯注释块（框架的 `: ping`）没有 `event`/`data`，不能当成事件。"""
    events = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        ev: dict = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                ev["event"] = line[len("event: ") :]
            elif line.startswith("data: "):
                ev["data"] = json.loads(line[len("data: ") :])
        if ev:
            events.append(ev)
    return events


def req(question: str = "企业开立基本存款账户需要什么材料", **kw) -> dict:
    body = {"question": question, "session_id": str(uuid.uuid4()), "channel_id": "stub"}
    body.update(kw)
    return body


class ApiContractTests(unittest.TestCase):
    def test_stable_response_keys_are_frozen(self):
        self.assertEqual(
            set(SessionMetaResponse.__required_keys__),
            {"session_id", "title", "created_at", "updated_at"},
        )
        self.assertEqual(
            set(SessionRow.__required_keys__),
            {"session_id", "title", "created_at", "updated_at", "last_question"},
        )
        self.assertEqual(set(SessionResponse.__required_keys__), {"session"})
        self.assertEqual(set(SessionListResponse.__required_keys__), {"sessions"})
        self.assertEqual(
            set(SessionDetailResponse.__required_keys__),
            {"session_id", "title", "turn_count", "created_at", "updated_at"},
            "详情只给元数据；消息在 /messages 分页接口",
        )
        self.assertEqual(
            set(SessionMessagesResponse.__required_keys__),
            {"messages", "has_more", "next_cursor", "turn_count"},
        )
        self.assertEqual(set(ModelsResponse.__required_keys__), {"channels", "default"})
        self.assertEqual(set(ModelChannel.__required_keys__), {"channel_id", "label", "models"})
        self.assertEqual(set(ModelDefaults.__required_keys__), {"is_stub", "model"})
        self.assertEqual(set(HealthResponse.__required_keys__), {"ok", "checks"})


class HealthReportTests(unittest.TestCase):
    def test_empty_checks_are_safe_to_log(self):
        self.assertEqual(report([]), "（无检查项）")

    def test_failure_detail_is_publicly_sanitized_but_logged_in_full(self):
        async def fail() -> str:
            raise RuntimeError("http://internal.example/secret")

        with self.assertLogs("src.services.health", level="ERROR"):
            check = asyncio.run(_timed("embedding", fail))
        self.assertEqual(check.detail, "检查失败（详情见服务日志）")
        self.assertIn("internal.example", check.log_detail or "")
        self.assertIn("internal.example", report([check]))
        self.assertIn("internal.example", str(StartupError([check])))
        self.assertNotIn("internal.example", check.detail)


class LifespanResourceTests(unittest.IsolatedAsyncioTestCase):
    """启动装配失败时，已创建的外部资源也必须释放。"""

    async def test_assembly_failure_closes_checkpointer_and_qdrant(self):
        cp = object()
        with (
            patch("src.main.setup_logging"),
            patch("src.main.validate_prompts"),
            patch("src.main.build_retrieval_context", return_value=object()),
            patch("src.main.preflight", new=AsyncMock(return_value=[])),
            patch("src.main.build_checkpointer", new=AsyncMock(return_value=cp)) as cp_builder,
            patch("src.main.build_session_store", side_effect=RuntimeError("store failed")),
            patch("src.main.aclose_checkpointer", new=AsyncMock()) as close_cp,
            patch("src.main.reset_async_client", new=AsyncMock()) as reset_qdrant,
            self.assertRaisesRegex(RuntimeError, "store failed"),
        ):
            async with lifespan(FastAPI()):
                pass
        close_cp.assert_awaited_once_with(cp)
        cp_builder.assert_awaited_once_with("sqlite")
        reset_qdrant.assert_awaited_once()

    async def test_successful_preflight_is_logged(self):
        checks = [Check(name="qdrant", ok=True, detail="可达", elapsed_ms=1.0)]
        with (
            patch("src.main.setup_logging"),
            patch("src.main.validate_prompts"),
            patch("src.main.build_retrieval_context", return_value=object()),
            patch("src.main.preflight", new=AsyncMock(return_value=checks)),
            patch("src.main.build_checkpointer", new=AsyncMock(return_value=object())),
            patch("src.main.build_session_store", return_value=SessionStore(":memory:")),
            patch("src.main.build_run_store", return_value=RunStore(":memory:")),
            patch("src.main.build_user_store", return_value=UserStore(":memory:")),
            patch("src.main.resolve_jwt_secret", return_value="test-jwt-secret"),
            patch("src.main.aclose_checkpointer", new=AsyncMock()),
            patch("src.main.reset_async_client", new=AsyncMock()),
            patch("src.main.report_preflight", return_value="PASS qdrant") as report,
            patch("src.main.logger") as logger,
        ):
            async with lifespan(FastAPI()):
                pass
        report.assert_called_once_with(checks)
        logger.info.assert_called_once_with("启动自检通过：\n%s", "PASS qdrant")

    async def test_preflight_failure_resets_qdrant(self):
        with (
            patch("src.main.setup_logging"),
            patch("src.main.validate_prompts"),
            patch("src.main.build_retrieval_context", return_value=object()),
            patch(
                "src.main.preflight",
                new=AsyncMock(side_effect=RuntimeError("bad config")),
            ),
            patch("src.main.aclose_checkpointer", new=AsyncMock()) as close_cp,
            patch("src.main.reset_async_client", new=AsyncMock()) as reset_qdrant,
            self.assertRaisesRegex(RuntimeError, "bad config"),
        ):
            async with lifespan(FastAPI()):
                pass
        close_cp.assert_not_awaited()
        reset_qdrant.assert_awaited_once()

    async def test_lifespan_purges_expired_refresh_tokens(self):
        user_store = UserStore(":memory:")
        user_store.save_refresh_token(
            jti="expired-jti",
            user_id="u1",
            token_hash="h1",
            expires_at="2020-01-01T00:00:00.000+00:00",
        )
        with (
            patch("src.main.setup_logging"),
            patch("src.main.validate_prompts"),
            patch("src.main.build_retrieval_context", return_value=object()),
            patch("src.main.preflight", new=AsyncMock(return_value=[])),
            patch("src.main.build_checkpointer", new=AsyncMock(return_value=object())),
            patch("src.main.build_session_store", return_value=SessionStore(":memory:")),
            patch("src.main.build_run_store", return_value=RunStore(":memory:")),
            patch("src.main.build_user_store", return_value=user_store),
            patch("src.main.resolve_jwt_secret", return_value="x" * 32),
            patch("src.main.aclose_checkpointer", new=AsyncMock()),
            patch("src.main.reset_async_client", new=AsyncMock()),
        ):
            async with lifespan(FastAPI()):
                pass
        self.assertIsNone(user_store.get_refresh_token("expired-jti"))


class ServiceTests(unittest.TestCase):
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

    def setUp(self):
        self._pf_app = patch("src.main.preflight", new=AsyncMock(return_value=[]))
        self._pf_app.start()
        self._cp_app = patch(
            "src.main.build_checkpointer", new=AsyncMock(return_value=InMemorySaver())
        )
        self._cp_app.start()
        # 会话表换成内存库：每个用例一份，互不污染，也不往仓库的 data/ 里写文件。
        self._store = patch("src.main.build_session_store", return_value=SessionStore(":memory:"))
        self._store.start()
        # 运行记录表同样换成内存库；不替换的话每次聊天都会往仓库的 data/sessions.db 里追加行
        self._runs = patch("src.main.build_run_store", return_value=RunStore(":memory:"))
        self._runs.start()
        self._users = patch("src.main.build_user_store", return_value=UserStore(":memory:"))
        self._users.start()
        self._jwt_secret = patch("src.main.resolve_jwt_secret", return_value="test-jwt-secret")
        self._jwt_secret.start()
        self._auth_off = patch("src.main.C.AUTH_ENABLED", False)
        self._auth_off.start()
        # 编排层是模型驱动：打桩点放在工具的检索实现上，而不是工具本身——这样
        # 「工具是否被模型调用、调用几次」仍由真实链路决定，测试只替换检索结果。
        # 工具只有一个异步入口（coroutine → aretrieve），不再有同步打桩点。
        self._atool = patch("src.tools.agent_tools.aretrieve")
        self.aretrieve = self._atool.start()

        async def fake_aretrieve(query, *args, **kwargs):
            if not (query or "").strip():
                return {"evidence": [], "sources": [], "query_status": "empty_query", "stats": {}}
            return FAKE_PACK

        self.aretrieve.side_effect = fake_aretrieve
        self.client = TestClient(create_app())
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self._atool.stop()
        self._auth_off.stop()
        self._jwt_secret.stop()
        self._users.stop()
        self._cp_app.stop()
        self._store.stop()
        self._runs.stop()
        self._pf_app.stop()

    def test_composition_root_injects_dependencies(self):
        self.assertIsInstance(self.client.app.state.retrieval_context, RetrievalContext)
        self.assertIs(self.client.app.state.model_factory, build_chat_model)
        self.assertIsInstance(self.client.app.state.chat_service, ChatService)
        self.assertIsInstance(self.client.app.state.session_service, SessionService)
        self.assertIsInstance(self.client.app.state.auth_service, AuthService)
        self.assertIsInstance(self.client.app.state.run_store, RunStore)
        self.assertIs(self.client.app.state.chat_service.runs, self.client.app.state.run_store)

    def test_chat_sse_frames(self):
        r = self._chat(req())
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers["content-type"])
        events = parse_sse(r.text)
        kinds = [e["event"] for e in events]
        self.assertIn("status", kinds)
        self.assertIn("delta", kinds)
        self.assertEqual(kinds[0], "start")
        self.assertEqual(kinds[-1], "done")
        self.assertEqual(kinds.count("done"), 1, "终止帧只能有一个")
        done = events[-1]["data"]
        streamed = "".join(e["data"]["text"] for e in events if e["event"] == "delta")
        self.assertEqual(streamed, done["answer"])
        self.assertEqual(done["status"], "ok")
        self.assertTrue(done["answer"])
        self.assertIn("session_id", done)
        self.assertEqual(
            set(done),
            {
                "answer",
                "status",
                "sources",
                "evidence",
                "query",
                "trace",
                "errors",
                "meta",
                "verdict",
                "session_id",
                "run_id",
            },
        )
        self.assertEqual(len(done["evidence"]), 2)
        self.assertEqual(events[0]["data"]["run_id"], done["run_id"], "start 与 done 必须同 run_id")

    def test_sse_start_frame_carries_run_identity(self):
        body = req()
        r = self._chat(body)
        start = parse_sse(r.text)[0]
        self.assertEqual(start["event"], "start")
        self.assertEqual(
            set(start["data"]),
            {
                "protocol_version",
                "request_id",
                "session_id",
                "run_id",
                "user_message_id",
                "assistant_message_id",
                "model",
            },
        )
        self.assertEqual(start["data"]["protocol_version"], 2)
        self.assertEqual(start["data"]["request_id"], r.headers.get("X-Request-ID"))
        self.assertEqual(start["data"]["session_id"], body["session_id"])
        self.assertEqual(start["data"]["model"], "stub")
        uuid.UUID(start["data"]["run_id"])
        uuid.UUID(start["data"]["user_message_id"])
        uuid.UUID(start["data"]["assistant_message_id"])
        self.assertEqual(
            len(
                {
                    start["data"]["run_id"],
                    start["data"]["user_message_id"],
                    start["data"]["assistant_message_id"],
                }
            ),
            3,
            "三个 id 用途不同，不能同值",
        )
        done = parse_sse(r.text)[-1]
        self.assertEqual(done["event"], "done")
        for key in ("user_message_id", "assistant_message_id"):
            self.assertNotIn(
                key,
                done["data"],
                "消息 id 只在本轮 start 出现：它们不落库，done 也不重复下发"
                "（定位这一轮请用 run_id）",
            )

    def test_sse_path_uses_async_retrieval(self):
        """SSE 路径必须走 `aretrieve`：工具的 coroutine 是唯一检索入口。"""
        self._chat(req())
        self.assertGreaterEqual(self.aretrieve.await_count, 1)

    def test_chat_empty_query_canned(self):
        r = self._chat(req(question=""))
        events = parse_sse(r.text)
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(events[-1]["data"]["status"], "empty_query")
        self.assertNotIn("delta", [e["event"] for e in events])

    def test_chat_invalid_session_id(self):
        r = self._chat(req(session_id="not-a-uuid"))
        self.assertEqual(r.status_code, 400)

    def test_chat_question_too_long(self):
        r = self._chat(req(question="x" * 2001))
        self.assertEqual(r.status_code, 400)

    def test_chat_unknown_channel(self):
        r = self._chat(req(channel_id="bogus", model="m"))
        self.assertEqual(r.status_code, 400)

    def test_chat_model_not_in_allowlist(self):
        r = self._chat(req(channel_id="aliyun", model="not-enabled"))
        self.assertEqual(r.status_code, 400)

    def test_chat_error_frame(self):
        async def boom(question: str, **kw: Any):
            yield "token", "x"
            raise RuntimeError("模拟节点异常")

        with patch("src.services.chat.astream", boom):
            r = self._chat(req())
        events = parse_sse(r.text)
        self.assertEqual(events[-1]["event"], "error")
        # 内置异常不回类名/原文：帧里只有通用文案，能修的是日志
        self.assertEqual(events[-1]["data"]["code"], "INTERNAL_ERROR")
        self.assertEqual(events[-1]["data"]["message"], "服务器内部错误")
        self.assertNotIn("模拟节点异常", events[-1]["data"]["message"])
        self.assertEqual(events[-1]["data"]["request_id"], r.headers.get("X-Request-ID"))
        self.assertTrue(events[-1]["data"]["retryable"], "5xx 类失败原样重试是有意义的")
        # start 已经发过，所以 error 帧必须带上同一个 run_id
        self.assertEqual(events[-1]["data"]["run_id"], events[0]["data"]["run_id"])

    def test_busy_is_409_before_any_frame(self):
        """占用挡在开流前：状态码 409 + JSON 信封，一个 SSE 帧都不该出现。

        放在依赖里才做得到——生成器跑起来时 200 与响应头已经发出去了。
        """
        body = req()
        self.assertTrue(access.try_claim(body["session_id"]))
        self.addCleanup(access.release, body["session_id"])
        r = self._chat(body)
        self.assertEqual(r.status_code, 409)
        self.assertIn("application/json", r.headers.get("content-type", ""))
        payload = r.json()
        self.assertEqual(payload["code"], "SESSION_BUSY")
        self.assertIsNone(payload["data"])
        self.assertNotIn("event:", r.text, "占用失败不能开流")
        # 被别人占着，不能顺手把对方的占用放掉
        self.assertTrue(access.is_claimed(body["session_id"]))

    def test_authorization_failure_releases_claim(self):
        """授权失败（404）也要立刻归还占用，否则这个会话后续永远 409。

        `claimed_session` 先占用再授权，授权失败必须走 except 分支显式释放，
        不能等 yield 之后的 finally——那时已经不会 yield 了。
        """
        tid = str(uuid.uuid4())
        self.client.post("/api/sessions", json={"session_id": tid}, headers={"X-User-Id": "u1"})
        denied = self.client.post(
            f"/api/sessions/{tid}/messages",
            json={"question": "u2 插话", "channel_id": "stub"},
            headers={"X-User-Id": "u2"},
        )
        self.assertEqual(denied.status_code, 404)
        self.assertNotIn("event:", denied.text, "归属失败不能开流")
        self.assertFalse(access.is_claimed(tid), "授权失败后占用必须归还")
        allowed = self.client.post(
            f"/api/sessions/{tid}/messages",
            json={"question": "u1 正常提问", "channel_id": "stub"},
            headers={"X-User-Id": "u1"},
        )
        self.assertEqual(allowed.status_code, 200, "占用泄漏会让主人的下一次请求变成 409")
        self.assertEqual(parse_sse(allowed.text)[-1]["event"], "done")

    def test_run_row_exists_while_streaming(self):
        """start 帧一发出，客户端就能按 run_id 查到行：整段流式期间它必须在库里。

        断言点放在 stub 生成器内部——那里正是「已经发了 start、还没 done」的窗口。
        """
        body = req()
        seen: dict[str, list[str]] = {}

        async def probe(question: str, **kw: Any):
            rows = self.client.app.state.run_store.list_by_session(body["session_id"])
            seen["statuses"] = [r.status for r in rows]
            seen["run_ids"] = [r.run_id for r in rows]
            yield "done", {"status": "ok", "answer": "x"}

        with patch("src.services.chat.astream", probe):
            events = parse_sse(self._chat(body).text)
        self.assertEqual(seen["statuses"], ["running"], "流式期间库里应是占位行")
        self.assertEqual(
            seen["run_ids"], [events[0]["data"]["run_id"]], "占位行的 run_id 就是 start 里那个"
        )
        # 收尾后同一行被改写成终态，不新增一行
        rows = self.client.app.state.run_store.list_by_session(body["session_id"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].status, "ok")
        self.assertEqual(rows[0].run_id, events[0]["data"]["run_id"])

    def test_chat_persists_one_run_row(self):
        """收到 done 时必须已有运行记录：统计口径以 done 为准，不能晚于客户端可见。"""
        body = req()
        events = parse_sse(self._chat(body).text)
        done = events[-1]["data"]
        runs = self.client.app.state.run_store.list_by_session(body["session_id"])
        self.assertEqual(len(runs), 1)
        row = runs[0]
        # 三处必须是同一个 id：start 帧、done、runs 表主键
        self.assertEqual(row.run_id, events[0]["data"]["run_id"])
        self.assertEqual(row.run_id, done["run_id"])
        self.assertEqual(row.status, done["status"])
        self.assertEqual(row.route, done["verdict"]["route"])
        self.assertEqual(row.model, done["meta"]["model"])
        self.assertEqual(row.prompt_sha, done["meta"]["prompt_sha"])
        self.assertEqual(row.tool_calls, sum(1 for t in done["trace"] if t["node"] == "rag_search"))
        self.assertEqual(row.trace, done["trace"])
        self.assertGreaterEqual(row.latency_ms, 0)
        self.assertIsNone(row.error)

    def test_idle_stream_emits_ping_comment(self):
        """空闲时的保活是 `: ping` 注释帧（SSE 规范推荐形式）。

        判定必须**按行首**看：注释帧的唯一特征是整行以 `:` 开头，子串匹配会被
        `event: ping` 这种正式事件骗过去。这里同时钉住「没有伪事件式保活」——
        前端 `parseBlock` 只认带 `event` 键的块，注释帧天然被忽略，不需要特判。
        """

        async def slow(question: str, **kw: Any):
            await asyncio.sleep(0.2)
            yield "token", "晚到的答案"
            yield "done", {"status": "ok"}

        with (
            patch("src.services.chat.astream", slow),
            patch("fastapi.routing._PING_INTERVAL", 0.01),  # 把空闲阈值缩到测试可等
        ):
            text = self._chat(req()).text
        comments = [line for line in text.splitlines() if line.startswith(":")]
        self.assertIn(": ping", comments)
        self.assertNotIn("event: ping", text, "保活不能伪装成事件，否则前端会当成未知事件")
        # 保活帧不干扰正常帧序
        events = parse_sse(text)
        self.assertEqual(events[0]["event"], "start")
        self.assertEqual(events[-1]["event"], "done")

    def test_chat_error_persists_failed_run(self):
        async def boom(question: str, **kw: Any):
            raise RuntimeError("模拟节点异常")
            yield "token", "never"  # pragma: no cover - 让函数成为异步生成器，永不执行

        body = req()
        with patch("src.services.chat.astream", boom):
            text = self._chat(body).text
        events = parse_sse(text)
        runs = self.client.app.state.run_store.list_by_session(body["session_id"])
        self.assertEqual(len(runs), 1)
        # 失败也要能用 start 帧里的 run_id 查到这一行，否则前端报错时无处对号
        self.assertEqual(runs[0].run_id, events[0]["data"]["run_id"])
        self.assertEqual(events[-1]["data"]["run_id"], runs[0].run_id)
        self.assertEqual(runs[0].status, "generate_error")
        self.assertEqual(runs[0].error, "RuntimeError")
        self.assertEqual(runs[0].trace, [])

    def test_run_row_write_failure_does_not_break_chat(self):
        """运行记录是观测数据：写不进去只记日志，答案照常返回。"""
        with patch.object(
            self.client.app.state.run_store, "add", side_effect=sqlite3.OperationalError("locked")
        ):
            events = parse_sse(self._chat(req()).text)
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(events[-1]["data"]["status"], "ok")

    def test_deleting_session_removes_its_runs(self):
        body = req()
        self._chat(body)
        runs = self.client.app.state.run_store
        self.assertEqual(len(runs.list_by_session(body["session_id"])), 1)
        self.assertEqual(self.client.delete(f"/api/sessions/{body['session_id']}").status_code, 204)
        self.assertEqual(runs.list_by_session(body["session_id"]), [])

    def test_chat_5xx_error_frame_hides_internal_detail(self):
        async def boom(question: str, **kw: Any):
            raise ServiceError("SELECT * FROM secrets 崩了")
            yield  # pragma: no cover - 让函数成为异步生成器

        with (
            patch("src.services.chat.astream", boom),
            self.assertLogs("src.api.sse", level="ERROR") as logs,
        ):
            r = self._chat(req(), headers={"X-Request-ID": "sse-500"})
        event = parse_sse(r.text)[-1]
        self.assertEqual(event["event"], "error")
        self.assertEqual(event["data"]["code"], "INTERNAL_ERROR")
        self.assertEqual(event["data"]["message"], "服务器内部错误")
        self.assertEqual(event["data"]["request_id"], "sse-500")
        self.assertNotIn("secrets", event["data"]["message"])
        self.assertIn("secrets", "\n".join(logs.output))
        self.assertIn("sse-500", "\n".join(logs.output))

    def test_chat_model_timeout_frame_is_retryable(self):
        """模型超时要有自己的码：报 INTERNAL_ERROR 会让「上游慢」和「我们写崩了」混在一起。"""

        async def boom(question: str, **kw: Any):
            raise LLMError("重试 2 次仍失败：连接失败（http://x）: ReadTimeout", retryable=True)
            yield  # pragma: no cover - 让函数成为异步生成器

        with patch("src.services.chat.astream", boom):
            text = self._chat(req()).text
        data = parse_sse(text)[-1]["data"]
        self.assertEqual(data["code"], "MODEL_TIMEOUT")
        self.assertTrue(data["retryable"])
        self.assertNotIn("http://x", data["message"], "上游地址不该出现在用户可见文案里")

    def test_chat_model_config_error_is_not_retryable(self):
        """配置错（缺 key、模型名错）重试也没用，不能给前端「重新发送」。"""

        async def boom(question: str, **kw: Any):
            raise LLMError("模型配置缺少 LLM_API_KEY")
            yield  # pragma: no cover - 让函数成为异步生成器

        with patch("src.services.chat.astream", boom):
            text = self._chat(req()).text
        data = parse_sse(text)[-1]["data"]
        self.assertEqual(data["code"], "MODEL_ERROR")
        self.assertFalse(data["retryable"])
        self.assertIn("LLM_API_KEY", data["message"], "配置错要让人看得懂怎么改")

    def test_chat_astream_raises_before_any_frame(self):
        """起手就抛：也要先给 error 帧、再释放占用，不能留一个永久占位的会话。"""

        async def boom(question: str, **kw: Any):
            raise RuntimeError("开局就炸")
            yield  # pragma: no cover - 让函数成为异步生成器

        tid = str(uuid.uuid4())
        with patch("src.services.chat.astream", boom):
            r = self._chat(req(session_id=tid))
        # start 已发出（占用与归属都通过了），随后才是 error
        self.assertEqual([e["event"] for e in parse_sse(r.text)], ["start", "error"])
        self.assertFalse(access.is_claimed(tid))
        r2 = self._chat(req(session_id=tid, question="重试"))
        self.assertEqual(parse_sse(r2.text)[-1]["event"], "done")

    def test_chat_sse_headers(self):
        r = self._chat(req())
        self.assertEqual(r.headers.get("cache-control"), "no-cache")
        self.assertEqual(r.headers.get("x-accel-buffering"), "no")

    def test_same_thread_concurrent_keeps_turns(self):
        """同 thread 并发：要么被占用挡掉，要么串行跑完，都不能静默丢轮次。

        「挡掉」现在是开流前的 409（没有 SSE 帧），所以按状态码判，不再解析帧。
        """
        tid = str(uuid.uuid4())
        bodies = [
            {"question": "并发提问", "session_id": tid, "channel_id": "stub"} for _ in range(2)
        ]
        with ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(lambda b: self._chat(b), bodies))
        busy = sum(1 for r in results if r.status_code == 409)
        self.assertEqual({r.status_code for r in results} - {200, 409}, set(), "只允许成功或忙")
        page = self.client.get(f"/api/sessions/{tid}/messages").json()
        self.assertEqual(
            len(page["messages"]) + busy, 2, f"messages={len(page['messages'])} busy={busy}"
        )

    def test_overlapping_requests_get_409_then_claim_releases(self):
        """首个请求仍占用时，同会话的并发请求必须全部是开流前的 409。

        用可控 astream 把首请求钉在 token 之后，保证并发请求到达时占用一定还在；
        相比同时起跑，这个断言不受调度顺序影响。释放后占用要归还，后续请求能正常跑。
        """
        tid = str(uuid.uuid4())
        started, release = threading.Event(), threading.Event()

        async def pending(question: str, **kw: Any):
            started.set()
            yield "token", "x"
            while not release.is_set():
                await asyncio.sleep(0.01)
            yield "done", {"answer": "x", "status": "ok", "pack": FAKE_PACK}

        def first() -> Any:
            return self._chat(req(session_id=tid, question="先到"))

        def contender(_: int) -> Any:
            # 会话已由首请求登记，直接打消息端点，避免并发创建会话干扰本次断言
            return self.client.post(
                f"/api/sessions/{tid}/messages",
                json={"question": "后到", "channel_id": "stub"},
            )

        with patch("src.services.chat.astream", pending):
            with ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(first)
                try:
                    self.assertTrue(started.wait(timeout=5), "首请求应已占用并开始流式")
                    with ThreadPoolExecutor(max_workers=4) as contenders:
                        blocked = list(contenders.map(contender, range(4)))
                    for response in blocked:
                        self.assertEqual(response.status_code, 409)
                        self.assertEqual(response.json()["code"], "SESSION_BUSY")
                        self.assertNotIn("event:", response.text, "409 不能开流")
                    self.assertIn("application/json", blocked[0].headers.get("content-type", ""))
                    self.assertTrue(access.is_claimed(tid), "409 不能把别人的占用放掉")
                finally:
                    release.set()
                first_response = future.result(timeout=10)

        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(
            [e["event"] for e in parse_sse(first_response.text)],
            ["start", "delta", "done"],
        )
        runs = self.client.app.state.run_store.list_by_session(tid)
        self.assertEqual(len(runs), 1, "被 409 挡掉的请求不能留下运行记录")
        self.assertFalse(access.is_claimed(tid), "流结束后占用必须释放")
        third = self._chat(req(session_id=tid, question="释放后再发"))
        self.assertEqual(parse_sse(third.text)[-1]["event"], "done")

    def test_busy_session_does_not_block_other_session(self):
        """占用按 session_id 隔离：一个会话在跑，另一个会话仍能正常回答。"""
        busy_id, free_id = str(uuid.uuid4()), str(uuid.uuid4())
        started, release = threading.Event(), threading.Event()

        async def gate(question: str, **kw: Any):
            if kw.get("session_id") == busy_id:
                started.set()
                yield "token", "a"
                while not release.is_set():
                    await asyncio.sleep(0.01)
                yield "done", {"answer": "a", "status": "ok", "pack": FAKE_PACK}
            else:
                yield "done", {"answer": "b", "status": "ok", "pack": FAKE_PACK}

        with patch("src.services.chat.astream", gate):
            with ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(self._chat, req(session_id=busy_id, question="占用中"))
                try:
                    self.assertTrue(started.wait(timeout=5), "首请求应已占用并开始流式")
                    other = self._chat(req(session_id=free_id, question="另一个会话"))
                    self.assertEqual(other.status_code, 200)
                    self.assertEqual(parse_sse(other.text)[-1]["event"], "done")
                    self.assertTrue(access.is_claimed(busy_id))
                    self.assertFalse(access.is_claimed(free_id))
                finally:
                    release.set()
                self.assertEqual(future.result(timeout=10).status_code, 200)

    def test_many_concurrent_sessions_all_succeed(self):
        """占用键是 session_id：6 个会话同时开跑，谁也不该被挡。

        与上一个用例互补——那边验「同一会话互斥」，这边验「互斥没有扩大到全局」。
        顺带盯住两件容易并发写坏的事：每个会话只留一条 run 行、跑完占用全部归还。
        """
        bodies = [req(question=f"并发会话{i}") for i in range(6)]
        for body in bodies:
            self.client.post("/api/sessions", json={"session_id": body["session_id"]})

        def send(body: dict[str, Any]) -> Any:
            return self.client.post(
                f"/api/sessions/{body['session_id']}/messages",
                json={k: v for k, v in body.items() if k != "session_id"},
            )

        with ThreadPoolExecutor(max_workers=len(bodies)) as ex:
            results = list(ex.map(send, bodies))

        self.assertEqual([r.status_code for r in results], [200] * len(bodies))
        for response in results:
            self.assertEqual(parse_sse(response.text)[-1]["event"], "done")
        counts = [
            len(self.client.app.state.run_store.list_by_session(b["session_id"])) for b in bodies
        ]
        self.assertEqual(counts, [1] * len(bodies), "每个会话恰好一条 run 行")
        self.assertFalse(
            any(access.is_claimed(b["session_id"]) for b in bodies), "并发跑完不能有残留占用"
        )

    @staticmethod
    def _pending_stream(started: threading.Event, cancelled: threading.Event):
        """可控的假 astream：出一帧后永久挂起，只能被取消（用于断连语义）。"""

        async def pending(question: str, **kw: Any):
            try:
                started.set()
                yield "token", "x"
                await asyncio.Event().wait()  # 永不返回，只能被取消
            finally:
                cancelled.set()

        return pending

    def test_disconnect_cancels_run_and_releases_claim(self):
        """断连 = 取消图运行 + 释放占用，**不**再是「孤儿任务继续写盘」。

        旧实现把图放在线程里跑，断连后线程仍写 checkpoint，所以锁必须持有到跑完；
        新实现取消会一路传到 `astream`，因此不存在与孤儿并发覆盖 state 的窗口，
        占用标记可以随生成器一起收。
        """
        tid = str(uuid.uuid4())
        started, cancelled = threading.Event(), threading.Event()
        frame_req = ChatCommand(question="断连测试", session_id=tid, channel_id="stub", model=None)

        async def drive() -> None:
            service = ChatService(
                checkpointer=None,
                sessions=None,
                retrieval_context=build_retrieval_context(),
                model_factory=build_chat_model,
            )

            async def consume() -> None:
                async for _ in routes.stream_frames(frame_req, service):
                    pass

            task = asyncio.create_task(consume())
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(started.is_set(), "假流应已开始")
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        with patch("src.services.chat.astream", self._pending_stream(started, cancelled)):
            asyncio.run(drive())
        self.assertTrue(cancelled.is_set(), "取消必须传到被包装的图运行")
        self.assertFalse(access.is_claimed(tid), "断连后占用必须释放")
        r = self._chat(req(session_id=tid, question="重试"))
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")

    def test_claim_released_after_stream_finishes(self):
        """正常跑完必须释放占用，否则该会话永久 ThreadBusy。"""
        tid = str(uuid.uuid4())

        async def ok(question: str, **kw: Any):
            yield "token", "a"
            yield "done", {"answer": "a", "status": "ok", "pack": FAKE_PACK}

        with patch("src.services.chat.astream", ok):
            r = self._chat(req(session_id=tid))
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")
        self.assertFalse(access.is_claimed(tid))

    def test_lifespan_validates_prompts(self):
        """M2 回归：提示词契约闸门必须真的接进 lifespan，不能只在测试里调。"""
        with patch("src.main.validate_prompts") as v:
            with TestClient(create_app()):
                pass
        v.assert_called_once()

    def test_lifespan_blocks_on_broken_prompt(self):
        with patch("src.main.validate_prompts", side_effect=ValueError("占位符与契约不一致")):
            with self.assertRaises(ValueError):
                with TestClient(create_app()):
                    pass

    def test_models_no_secrets(self):
        r = self.client.get("/api/models")
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("base_url", r.text)
        self.assertNotIn("api_key", r.text)
        data = r.json()
        self.assertEqual(
            {c["channel_id"] for c in data["channels"]}, {"aliyun", "deepseek", "xiaomi"}
        )
        self.assertIn("is_stub", data["default"])

    def test_health(self):
        checks = [Check(name="qdrant", ok=True, detail="可达", elapsed_ms=1.0)]
        with patch("src.api.routes.preflight", new=AsyncMock(return_value=checks)):
            r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        self.assertEqual(r.json()["checks"][0]["name"], "qdrant")

    def test_health_failure_detail_is_sanitized(self):
        async def fail() -> str:
            raise RuntimeError("http://internal.example/secret")

        with self.assertLogs("src.services.health", level="ERROR"):
            check = asyncio.run(_timed("embedding", fail))
        with patch("src.api.routes.preflight", new=AsyncMock(return_value=[check])):
            r = self.client.get("/api/health")
        row = r.json()["checks"][0]
        self.assertEqual(set(row), {"name", "ok", "detail", "elapsed_ms", "blocking"})
        self.assertEqual(row["detail"], "检查失败（详情见服务日志）")
        self.assertNotIn("internal.example", r.text)
        self.assertIn("internal.example", check.log_detail or "")


if __name__ == "__main__":
    unittest.main()
