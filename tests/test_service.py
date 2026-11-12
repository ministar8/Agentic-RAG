"""FastAPI 服务测试（docs/03 §1）：SSE 帧序 / 400 校验 / 密钥不泄漏 / 会话 / 错误帧。"""

from __future__ import annotations

import json
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.service.app import create_app
from src.service.health import Check

FAKE_PACK = {
    "evidence": [
        {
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


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self._pf_app = patch("src.service.app.preflight", return_value=[])
        self._pf_app.start()
        self._tool = patch("src.workflow.nodes.retrieve.rag_search")
        self.tool = self._tool.start()

        def fake_invoke(args):
            if not (args.get("query") or "").strip():
                return {"evidence": [], "sources": [], "query_status": "empty_query", "stats": {}}
            return FAKE_PACK

        self.tool.invoke.side_effect = fake_invoke
        self.client = TestClient(create_app())
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self._tool.stop()
        self._pf_app.stop()

    def test_chat_sse_frames(self):
        r = self.client.post("/api/chat", json=req())
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers["content-type"])
        events = parse_sse(r.text)
        kinds = [e["event"] for e in events]
        self.assertIn("delta", kinds)
        self.assertEqual(kinds[-1], "done")
        done = events[-1]["data"]
        self.assertEqual(done["status"], "ok")
        self.assertTrue(done["answer"])
        self.assertIn("thread_id", done)
        self.assertEqual(len(done["evidence"]), 2)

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
        def boom(*a, **k):
            yield "token", "x"
            raise RuntimeError("模拟节点异常")

        with patch("src.service.routes.stream", boom):
            r = self.client.post("/api/chat", json=req())
        events = parse_sse(r.text)
        self.assertEqual(events[-1]["event"], "error")
        self.assertEqual(events[-1]["data"]["type"], "RuntimeError")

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

    def _slow_stream(self, started, release, finished):
        """可控时长的假 stream：worker 卡在 release 上，用于制造断连重叠窗口。"""

        def slow(question, **kw):
            started.set()
            release.wait(10)
            yield "token", "x"
            yield (
                "done",
                {
                    "answer": "a",
                    "status": "ok",
                    "pack": FAKE_PACK,
                    "trace": [],
                    "errors": [],
                    "meta": {},
                    "verdict": {},
                    "turn": 1,
                },
            )
            finished.set()

        return slow

    def test_disconnect_holds_lock_until_worker_done(self):
        """C3 回归：断连后 worker 仍在跑图，锁不能提前释放。

        提前放锁会让同会话新请求与孤儿 worker 并发写 checkpoint，静默丢轮次
        （实测断连后 history 只剩后一轮）。本用例在修复前失败：worker 未结束
        时第二个请求竟能拿到锁并正常返回 done。
        """
        tid = str(uuid.uuid4())
        started, release, finished = (threading.Event() for _ in range(3))
        try:
            with patch(
                "src.service.routes.stream",
                side_effect=self._slow_stream(started, release, finished),
            ):
                with self.client.stream("POST", "/api/chat", json=req(thread_id=tid)) as r:
                    self.assertEqual(r.status_code, 200)
                self.assertTrue(started.is_set(), "worker 应已启动")
                self.assertFalse(finished.is_set(), "worker 应仍在跑图")
                rb = self.client.post("/api/chat", json=req(thread_id=tid, question="第二问"))
                ev = parse_sse(rb.text)[-1]
                self.assertEqual(ev["event"], "error")
                self.assertEqual(ev["data"]["type"], "ThreadBusy")
        finally:
            release.set()
        self.assertTrue(finished.wait(5), "worker 应最终跑完")

    def test_lock_released_after_worker_finishes(self):
        """worker 跑完后必须放锁，否则该会话永久 ThreadBusy。"""
        tid = str(uuid.uuid4())
        started, release, finished = (threading.Event() for _ in range(3))
        with patch(
            "src.service.routes.stream",
            side_effect=self._slow_stream(started, release, finished),
        ):
            with self.client.stream("POST", "/api/chat", json=req(thread_id=tid)):
                pass
            release.set()
            self.assertTrue(finished.wait(5))
        r = self.client.post("/api/chat", json=req(thread_id=tid, question="第二问"))
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")

    def test_thread_start_failure_releases_lock(self):
        """线程起不来时也要放锁，否则该会话永久 ThreadBusy。"""
        tid = str(uuid.uuid4())
        with patch("src.service.routes.threading") as th:
            th.Event = threading.Event
            th.Thread.return_value.start.side_effect = RuntimeError("cannot start")
            with self.assertRaises(RuntimeError):
                self.client.post("/api/chat", json=req(thread_id=tid))
        r = self.client.post("/api/chat", json=req(thread_id=tid, question="重试"))
        self.assertEqual(parse_sse(r.text)[-1]["event"], "done")

    def test_lifespan_validates_prompts(self):
        """M2 回归：提示词契约闸门必须真的接进 lifespan，不能只在测试里调。"""
        with patch("src.service.app.validate_prompts") as v:
            with TestClient(create_app()):
                pass
        v.assert_called_once()

    def test_lifespan_blocks_on_broken_prompt(self):
        with patch(
            "src.service.app.validate_prompts", side_effect=ValueError("占位符与契约不一致")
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
        with patch("src.service.routes.preflight", return_value=checks):
            r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        self.assertEqual(r.json()["checks"][0]["name"], "qdrant")

    def test_sessions_list_and_history(self):
        body = req()
        self.client.post("/api/chat", json=body)
        listing = self.client.get("/api/sessions").json()["sessions"]
        self.assertIn(body["thread_id"], {s["thread_id"] for s in listing})
        hist = self.client.get(f"/api/sessions/{body['thread_id']}").json()["history"]
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["question"], body["question"])

    def test_session_invalid_uuid(self):
        r = self.client.get("/api/sessions/bad-id")
        self.assertEqual(r.status_code, 400)

    def test_sessions_empty_initially(self):
        self.assertEqual(self.client.get("/api/sessions").json()["sessions"], [])


if __name__ == "__main__":
    unittest.main()
