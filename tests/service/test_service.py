"""FastAPI 服务测试（docs/03 §1）：SSE 帧序 / 400 校验 / 密钥不泄漏 / 会话 / 错误帧。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from src.infra.llm import build_chat_model
from src.retrieval.bootstrap import build_retrieval_context
from src.retrieval.context import RetrievalContext
from src.service import routes, session_access
from src.service.chat import ChatService
from src.service.contracts import (
    HealthResponse,
    ModelChannel,
    ModelDefaults,
    ModelsResponse,
    SessionDetailResponse,
    SessionListResponse,
    SessionMetaResponse,
    SessionResponse,
    SessionRow,
)
from src.service.errors import AppError
from src.service.health import Check, StartupError, _timed, report
from src.service.main import create_app, lifespan
from src.service.session_service import SessionService
from src.service.store import SessionStore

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
        events.append(ev)
    return events


def req(question: str = "企业开立基本存款账户需要什么材料", **kw) -> dict:
    body = {"question": question, "thread_id": str(uuid.uuid4()), "channel_id": "stub"}
    body.update(kw)
    return body


class ApiContractTests(unittest.TestCase):
    def test_stable_response_keys_are_frozen(self):
        self.assertEqual(
            set(SessionMetaResponse.__required_keys__),
            {"thread_id", "title", "created_at", "updated_at"},
        )
        self.assertEqual(
            set(SessionRow.__required_keys__),
            {"thread_id", "title", "created_at", "updated_at", "last_question"},
        )
        self.assertEqual(set(SessionResponse.__required_keys__), {"session"})
        self.assertEqual(set(SessionListResponse.__required_keys__), {"sessions"})
        self.assertEqual(
            set(SessionDetailResponse.__required_keys__), {"thread_id", "title", "history"}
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

        with self.assertLogs("src.service.health", level="ERROR"):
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
            patch("src.service.main.setup_logging"),
            patch("src.service.main.validate_prompts"),
            patch("src.service.main.build_retrieval_context", return_value=object()),
            patch("src.service.main.preflight", new=AsyncMock(return_value=[])),
            patch(
                "src.service.main.build_checkpointer", new=AsyncMock(return_value=cp)
            ) as cp_builder,
            patch("src.service.main.build_session_store", side_effect=RuntimeError("store failed")),
            patch("src.service.main.aclose_checkpointer", new=AsyncMock()) as close_cp,
            patch("src.service.main.reset_async_client", new=AsyncMock()) as reset_qdrant,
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
            patch("src.service.main.setup_logging"),
            patch("src.service.main.validate_prompts"),
            patch("src.service.main.build_retrieval_context", return_value=object()),
            patch("src.service.main.preflight", new=AsyncMock(return_value=checks)),
            patch("src.service.main.build_checkpointer", new=AsyncMock(return_value=object())),
            patch("src.service.main.build_session_store", return_value=SessionStore(":memory:")),
            patch("src.service.main.aclose_checkpointer", new=AsyncMock()),
            patch("src.service.main.reset_async_client", new=AsyncMock()),
            patch("src.service.main.report_preflight", return_value="PASS qdrant") as report,
            patch("src.service.main.logger") as logger,
        ):
            async with lifespan(FastAPI()):
                pass
        report.assert_called_once_with(checks)
        logger.info.assert_called_once_with("启动自检通过：\n%s", "PASS qdrant")

    async def test_preflight_failure_resets_qdrant(self):
        with (
            patch("src.service.main.setup_logging"),
            patch("src.service.main.validate_prompts"),
            patch("src.service.main.build_retrieval_context", return_value=object()),
            patch(
                "src.service.main.preflight",
                new=AsyncMock(side_effect=RuntimeError("bad config")),
            ),
            patch("src.service.main.aclose_checkpointer", new=AsyncMock()) as close_cp,
            patch("src.service.main.reset_async_client", new=AsyncMock()) as reset_qdrant,
            self.assertRaisesRegex(RuntimeError, "bad config"),
        ):
            async with lifespan(FastAPI()):
                pass
        close_cp.assert_not_awaited()
        reset_qdrant.assert_awaited_once()


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self._pf_app = patch("src.service.main.preflight", new=AsyncMock(return_value=[]))
        self._pf_app.start()
        self._cp_app = patch(
            "src.service.main.build_checkpointer", new=AsyncMock(return_value=InMemorySaver())
        )
        self._cp_app.start()
        # 会话表换成内存库：每个用例一份，互不污染，也不往仓库的 data/ 里写文件。
        self._store = patch(
            "src.service.main.build_session_store", return_value=SessionStore(":memory:")
        )
        self._store.start()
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
        self._cp_app.stop()
        self._store.stop()
        self._pf_app.stop()

    def test_composition_root_injects_dependencies(self):
        self.assertIsInstance(self.client.app.state.retrieval_context, RetrievalContext)
        self.assertIs(self.client.app.state.model_factory, build_chat_model)
        self.assertIsInstance(self.client.app.state.chat_service, ChatService)
        self.assertIsInstance(self.client.app.state.session_service, SessionService)

    def test_chat_sse_frames(self):
        r = self.client.post("/api/chat", json=req())
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers["content-type"])
        events = parse_sse(r.text)
        kinds = [e["event"] for e in events]
        self.assertNotIn("delta", kinds)
        self.assertEqual(kinds[-1], "done")
        done = events[-1]["data"]
        self.assertEqual(done["status"], "ok")
        self.assertTrue(done["answer"])
        self.assertIn("thread_id", done)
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
                "thread_id",
            },
        )
        self.assertEqual(len(done["evidence"]), 2)

    def test_sse_path_uses_async_retrieval(self):
        """SSE 路径必须走 `aretrieve`：工具的 coroutine 是唯一检索入口。"""
        self.client.post("/api/chat", json=req())
        self.assertGreaterEqual(self.aretrieve.await_count, 1)

    def test_chat_empty_query_canned(self):
        r = self.client.post("/api/chat", json=req(question=""))
        events = parse_sse(r.text)
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(events[-1]["data"]["status"], "empty_query")
        self.assertNotIn("delta", [e["event"] for e in events])

    def test_chat_invalid_thread_id(self):
        r = self.client.post("/api/chat", json=req(thread_id="not-a-uuid"))
        self.assertEqual(r.status_code, 400)

    def test_chat_question_too_long(self):
        r = self.client.post("/api/chat", json=req(question="x" * 2001))
        self.assertEqual(r.status_code, 400)

    def test_chat_unknown_channel(self):
        r = self.client.post("/api/chat", json=req(channel_id="bogus", model="m"))
        self.assertEqual(r.status_code, 400)

    def test_chat_model_not_in_allowlist(self):
        r = self.client.post("/api/chat", json=req(channel_id="aliyun", model="not-enabled"))
        self.assertEqual(r.status_code, 400)

    def test_chat_error_frame(self):
        async def boom(question: str, **kw: Any):
            yield "token", "x"
            raise RuntimeError("模拟节点异常")

        with patch("src.service.chat.astream", boom):
            r = self.client.post("/api/chat", json=req())
        events = parse_sse(r.text)
        self.assertEqual(events[-1]["event"], "error")
        # 内置异常不回类名/原文：帧里只有通用文案，能修的是日志
        self.assertEqual(events[-1]["data"]["type"], "INTERNAL_ERROR")
        self.assertEqual(events[-1]["data"]["message"], "服务器内部错误")
        self.assertNotIn("模拟节点异常", events[-1]["data"]["message"])
        self.assertEqual(events[-1]["data"]["request_id"], r.headers.get("X-Request-ID"))

    def test_chat_5xx_error_frame_hides_internal_detail(self):
        async def boom(question: str, **kw: Any):
            raise AppError("SELECT * FROM secrets 崩了")
            yield  # pragma: no cover - 让函数成为异步生成器

        with (
            patch("src.service.chat.astream", boom),
            self.assertLogs("src.service.routes", level="ERROR") as logs,
        ):
            r = self.client.post("/api/chat", json=req(), headers={"X-Request-ID": "sse-500"})
        event = parse_sse(r.text)[-1]
        self.assertEqual(event["event"], "error")
        self.assertEqual(event["data"]["type"], "INTERNAL_ERROR")
        self.assertEqual(event["data"]["message"], "服务器内部错误")
        self.assertEqual(event["data"]["request_id"], "sse-500")
        self.assertNotIn("secrets", event["data"]["message"])
        self.assertIn("secrets", "\n".join(logs.output))
        self.assertIn("sse-500", "\n".join(logs.output))

    def test_chat_astream_raises_before_any_frame(self):
        """起手就抛：也要先给 error 帧、再释放占用，不能留一个永久占位的会话。"""

        async def boom(question: str, **kw: Any):
            raise RuntimeError("开局就炸")
            yield  # pragma: no cover - 让函数成为异步生成器

        tid = str(uuid.uuid4())
        with patch("src.service.chat.astream", boom):
            r = self.client.post("/api/chat", json=req(thread_id=tid))
        self.assertEqual([e["event"] for e in parse_sse(r.text)], ["error"])
        self.assertFalse(session_access.is_claimed(tid))
        r2 = self.client.post("/api/chat", json=req(thread_id=tid, question="重试"))
        self.assertEqual(parse_sse(r2.text)[-1]["event"], "done")

    def test_chat_sse_headers(self):
        r = self.client.post("/api/chat", json=req())
        self.assertEqual(r.headers.get("cache-control"), "no-cache")
        self.assertEqual(r.headers.get("x-accel-buffering"), "no")

    def test_same_thread_concurrent_keeps_turns(self):
        """同 thread 并发：要么被 ThreadBusy 挡掉，要么串行跑完，都不能静默丢轮次。"""
        tid = str(uuid.uuid4())
        bodies = [
            {"question": "并发提问", "thread_id": tid, "channel_id": "stub"} for _ in range(2)
        ]
        with ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(lambda b: self.client.post("/api/chat", json=b), bodies))
        busy = sum(1 for r in results if parse_sse(r.text)[-1]["event"] == "error")
        hist = self.client.get(f"/api/sessions/{tid}").json()["history"]
        self.assertEqual(len(hist) + busy, 2, f"history={len(hist)} busy={busy}")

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
        frame_req = routes.ChatRequest(question="断连测试", thread_id=tid, channel_id="stub")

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

        with patch("src.service.chat.astream", self._pending_stream(started, cancelled)):
            asyncio.run(drive())
        self.assertTrue(cancelled.is_set(), "取消必须传到被包装的图运行")
        self.assertFalse(session_access.is_claimed(tid), "断连后占用必须释放")
        r = self.client.post("/api/chat", json=req(thread_id=tid, question="重试"))
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")

    def test_claim_released_after_stream_finishes(self):
        """正常跑完必须释放占用，否则该会话永久 ThreadBusy。"""
        tid = str(uuid.uuid4())

        async def ok(question: str, **kw: Any):
            yield "token", "a"
            yield "done", {"answer": "a", "status": "ok", "pack": FAKE_PACK}

        with patch("src.service.chat.astream", ok):
            r = self.client.post("/api/chat", json=req(thread_id=tid))
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")
        self.assertFalse(session_access.is_claimed(tid))

    def test_framework_keepalive_ping(self):
        """保活由框架给：慢流超过 ping 间隔时插 `: ping`，且**不**取消生成器。

        这条替换掉旧实现里手写的 `_PING` 心跳：框架在路由层用内存流把生成器
        推进与保活计时解耦（`fastapi/routing.py` 的 `_keepalive_inserter`），
        所以慢 await 只被插入注释帧，不会收到 CancelledError。
        """

        async def slow(question: str, **kw: Any):
            await asyncio.sleep(0.30)
            yield "token", "x"
            yield "done", {"answer": "x", "status": "ok", "pack": FAKE_PACK}

        with (
            patch("src.service.chat.astream", slow),
            patch("fastapi.routing._PING_INTERVAL", 0.05),
        ):
            r = self.client.post("/api/chat", json=req())
        self.assertIn(": ping", r.text)
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")

    def test_lifespan_validates_prompts(self):
        """M2 回归：提示词契约闸门必须真的接进 lifespan，不能只在测试里调。"""
        with patch("src.service.main.validate_prompts") as v:
            with TestClient(create_app()):
                pass
        v.assert_called_once()

    def test_lifespan_blocks_on_broken_prompt(self):
        with patch(
            "src.service.main.validate_prompts", side_effect=ValueError("占位符与契约不一致")
        ):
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
        with patch("src.service.routes.preflight", new=AsyncMock(return_value=checks)):
            r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        self.assertEqual(r.json()["checks"][0]["name"], "qdrant")

    def test_health_failure_detail_is_sanitized(self):
        async def fail() -> str:
            raise RuntimeError("http://internal.example/secret")

        with self.assertLogs("src.service.health", level="ERROR"):
            check = asyncio.run(_timed("embedding", fail))
        with patch("src.service.routes.preflight", new=AsyncMock(return_value=[check])):
            r = self.client.get("/api/health")
        row = r.json()["checks"][0]
        self.assertEqual(set(row), {"name", "ok", "detail", "elapsed_ms", "blocking"})
        self.assertEqual(row["detail"], "检查失败（详情见服务日志）")
        self.assertNotIn("internal.example", r.text)
        self.assertIn("internal.example", check.log_detail or "")


if __name__ == "__main__":
    unittest.main()
