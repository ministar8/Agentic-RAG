"""API 契约测试：状态码、SSE 帧序、错误信封——只断言对外承诺，不碰内部实现。

为什么单独一册：api 包拆成 routes / deps / sse / contracts / errors 之后，这些承诺
分散在五个文件里，改任何一处都可能悄悄改掉契约。这里的断言是唯一把它们绑在一起的地方，
后续新增端点或更换校验方式时，先让本册继续通过。

覆盖矩阵（与答辩材料里的接口一览表对应）：

| 场景 | 期望 |
|---|---|
| 正常一轮 | 200 + `text/event-stream`，帧序 `start → delta* → done` |
| 参数不合法（值错） | 400 `INVALID_REQUEST`，JSON 信封，0 帧 |
| 会话不存在 / 不属于我 | 404 `SESSION_NOT_FOUND` |
| 同一会话正在回答 | 409 `SESSION_BUSY`，JSON 信封，0 帧 |
| 请求形状不合 schema | 422 `INVALID_ARGUMENT`，明细在 `data.errors` |
| 流内失败 | 200 已是既成事实，只能发 `error` 帧，载荷 code 起头 |
| 所有错误 | 恒为 `{code, message, data, request_id}` 四键 |
"""

from __future__ import annotations

import json
import unittest
import uuid
from collections.abc import AsyncIterator
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from src.infra.llm import LLMError
from src.main import create_app
from src.services import access
from src.stores.runs import RunStore
from src.stores.sessions import SessionStore
from src.stores.users import UserStore

ENVELOPE_KEYS = {"code", "message", "data", "request_id"}
REQUEST_ID_HEADER = "X-Request-ID"

# 打桩终态：`to_response` 与 `record_from_state` 都只按 key 取值，缺的键有默认值，
# 所以这份最小 state 足够驱动一次「成功的一轮」，不需要真模型。
FINAL_STATE: dict[str, Any] = {"status": "ok", "messages": [], "trace": [], "meta": {}}


async def fake_astream(question: str, **kwargs: Any) -> AsyncIterator[tuple[str, Any]]:
    """两段增量 + 终态。

    `delta` 帧只有真流式才有：桩模型一次给完整答案，所以想测帧序必须换掉 `astream`，
    否则「帧序」用例会退化成「只有 start 和 done」。
    """
    yield "token", "需"
    yield "token", "营业执照"
    yield "final", FINAL_STATE


async def failing_astream(exc: Exception):
    """先出一个 token 再抛：验证「已经开流」之后的失败只能写成 error 帧。"""
    yield "token", "半"
    raise exc


def parse_sse(text: str) -> list[dict[str, Any]]:
    """按空行切帧；`event:` / `data:` 之外的注释行（框架的 `: ping`）自然被忽略。"""
    events = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        item: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                item["event"] = line[len("event: ") :]
            elif line.startswith("data: "):
                item["data"] = json.loads(line[len("data: ") :])
        if item:
            events.append(item)
    return events


class ApiContractCase(unittest.TestCase):
    """一次生命周期内复用 app；每个用例用独立会话 id，互不干扰。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls._stack = ExitStack()
        # 四件外部资源全部换成内存/桩：契约测试不该依赖 Qdrant、TEI 或真实密钥。
        cls._stack.enter_context(patch("src.main.preflight", new=AsyncMock(return_value=[])))
        cls._stack.enter_context(
            patch("src.main.build_checkpointer", new=AsyncMock(return_value=InMemorySaver()))
        )
        cls._stack.enter_context(
            patch("src.main.build_session_store", return_value=SessionStore(":memory:"))
        )
        cls._stack.enter_context(
            patch("src.main.build_run_store", return_value=RunStore(":memory:"))
        )
        cls._stack.enter_context(
            patch("src.main.build_user_store", return_value=UserStore(":memory:"))
        )
        cls._stack.enter_context(
            patch("src.main.resolve_jwt_secret", return_value="test-jwt-secret")
        )
        # 契约测试测的是 X-User-Id / 会话 / SSE 协议；JWT 鉴权由 test_auth.py 单独覆盖。
        cls._stack.enter_context(patch("src.main.C.AUTH_ENABLED", False))
        cls.client = TestClient(create_app())
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        cls._stack.close()

    def new_session(self, headers: dict[str, str] | None = None) -> str:
        """按产品路径建会话：契约测试不直接写库，避免绕开路由自己的校验。"""
        sid = str(uuid.uuid4())
        r = self.client.post(
            "/api/sessions", json={"session_id": sid, "title": "契约"}, headers=headers
        )
        self.assertEqual(r.status_code, 201, r.text)
        return sid

    def send(self, sid: str, headers: dict[str, str] | None = None, **body: Any):
        payload: dict[str, Any] = {"question": "企业开立基本存款账户需要什么材料"}
        payload.update(body)
        return self.client.post(f"/api/sessions/{sid}/messages", json=payload, headers=headers)

    def assert_envelope(self, r, code: str, *, status: int, data_is_null: bool = True) -> dict:
        """所有错误响应共用的形状断言：四键、request_id 双写、无 FastAPI 默认 detail。"""
        self.assertEqual(r.status_code, status, r.text)
        self.assertIn("application/json", r.headers["content-type"])
        body = r.json()
        self.assertEqual(set(body), ENVELOPE_KEYS, "信封字段集合必须恒定")
        self.assertEqual(body["code"], code)
        self.assertTrue(body["message"], "message 不能为空：前端直接展示")
        self.assertEqual(body["request_id"], r.headers.get(REQUEST_ID_HEADER))
        self.assertNotIn("detail", body, "不能漏出 FastAPI 默认的错误形状")
        if data_is_null:
            self.assertIsNone(body["data"], "无明细时 data 必须是 null，不能缺键")
        return body


class SuccessContractTests(ApiContractCase):
    """正常路径：成功响应是类型化载荷，不套信封。"""

    def test_message_stream_is_200_with_frames_in_order(self):
        sid = self.new_session()
        with patch("src.services.chat.astream", fake_astream):
            r = self.send(sid)

        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers["content-type"])
        events = parse_sse(r.text)
        self.assertEqual([e["event"] for e in events], ["start", "delta", "delta", "done"])

        start, done = events[0]["data"], events[-1]["data"]
        self.assertEqual(start["protocol_version"], 2)
        self.assertEqual(start["session_id"], sid)
        self.assertEqual(start["request_id"], r.headers.get(REQUEST_ID_HEADER))
        self.assertEqual(
            done["run_id"], start["run_id"], "start 与 done 必须是同一轮，否则前端拼不回一次问答"
        )
        self.assertEqual(done["session_id"], sid)
        self.assertEqual(done["status"], "ok")
        self.assertEqual([e["data"]["text"] for e in events[1:-1]], ["需", "营业执照"])

    def test_create_is_201_and_delete_is_204_without_envelope(self):
        sid = self.new_session()
        created = self.client.get(f"/api/sessions/{sid}")
        self.assertEqual(created.status_code, 200)
        self.assertEqual(
            set(created.json()), {"session_id", "title", "turn_count", "created_at", "updated_at"}
        )

        deleted = self.client.delete(f"/api/sessions/{sid}")
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(deleted.content, b"", "204 不能有响应体")

    def test_user_message_id_is_echoed_for_optimistic_update(self):
        """前端先渲染气泡再发请求：回显同一个 id，它才能认领这张气泡而不是再画一张。"""
        sid = self.new_session()
        uid = str(uuid.uuid4())
        with patch("src.services.chat.astream", fake_astream):
            r = self.send(sid, user_message_id=uid)
        self.assertEqual(r.status_code, 200)
        start = parse_sse(r.text)[0]
        self.assertEqual(start["data"]["user_message_id"], uid)
        self.assertNotEqual(
            start["data"]["assistant_message_id"], uid, "回答 id 与提问 id 必须是两个"
        )

    def test_replay_create_is_200_and_keeps_title(self):
        """幂等命中不是「新建」：201 会让客户端以为又建了一个，标题也不能被覆盖。"""
        sid = str(uuid.uuid4())
        first = self.client.post("/api/sessions", json={"session_id": sid, "title": "第一次"})
        self.assertEqual(first.status_code, 201)
        self.assertEqual(first.json()["session"]["title"], "第一次")

        again = self.client.post("/api/sessions", json={"session_id": sid, "title": "第二次"})
        self.assertEqual(again.status_code, 200)
        self.assertEqual(again.json()["session"]["session_id"], sid)
        self.assertEqual(again.json()["session"]["title"], "第一次", "重放不该改掉已有标题")
        self.assertEqual(again.json()["session"], first.json()["session"], "返回同一行")

        listing = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual([row["session_id"] for row in listing].count(sid), 1)


class BadRequestContractTests(ApiContractCase):
    """400：形状合法但值不能用——这些错都在依赖层拦下，一个 SSE 帧都不会有。"""

    def test_bad_values_are_400(self):
        sid = self.new_session()
        bad_owner = {REQUEST_ID_HEADER: "x", "X-User-Id": "a b"}
        cases = {
            "问题超长": lambda: self.send(sid, question="x" * 2001),
            "渠道不存在": lambda: self.send(sid, channel_id="bogus", model="m"),
            "模型不在白名单": lambda: self.send(sid, channel_id="aliyun", model="not-enabled"),
            "会话 id 非 UUID": lambda: self.send("not-a-uuid"),
            "提问消息 id 非 UUID": lambda: self.send(sid, user_message_id="not-a-uuid"),
            "归属头不合法": lambda: self.send(sid, headers=bad_owner),
        }
        for name, call in cases.items():
            with self.subTest(name):
                r = call()
                self.assert_envelope(r, "INVALID_REQUEST", status=400)
                self.assertEqual(r.text.count("event:"), 0, "400 不能先开流")

    def test_unknown_extra_body_fields_are_rejected_with_422(self):
        """未声明的多余字段（如前端拼写错误 channelId）不得静默忽略，必须返回 422。"""
        sid = self.new_session()
        r = self.client.post(
            f"/api/sessions/{sid}/messages",
            json={"question": "基本户怎么开", "channelId": "aliyun"},
        )
        body = self.assert_envelope(r, "INVALID_ARGUMENT", status=422, data_is_null=False)
        self.assertEqual(body["data"]["errors"][0]["field"], "body.channelId")
        self.assertEqual(r.text.count("event:"), 0, "422 不能先开流")


class NotFoundContractTests(ApiContractCase):
    """404：不存在与「不属于我」必须同码，否则 UUID 会变成探针。"""

    def test_unknown_session_is_404_on_every_endpoint(self):
        missing = str(uuid.uuid4())
        with patch("src.services.chat.astream", fake_astream):
            r = self.send(missing)
        self.assert_envelope(r, "SESSION_NOT_FOUND", status=404)
        self.assertEqual(r.text.count("event:"), 0)

        for method, url in (
            ("GET", f"/api/sessions/{missing}"),
            ("PATCH", f"/api/sessions/{missing}"),
            ("DELETE", f"/api/sessions/{missing}"),
        ):
            with self.subTest(f"{method} {url}"):
                r = self.client.request(method, url, json={"title": "改名"})
                self.assert_envelope(r, "SESSION_NOT_FOUND", status=404)

    def test_other_owner_sees_404_not_403(self):
        sid = self.new_session(headers={"X-User-Id": "alice"})
        r = self.client.get(f"/api/sessions/{sid}", headers={"X-User-Id": "bob"})
        self.assert_envelope(r, "SESSION_NOT_FOUND", status=404)
        self.assertIs(access.is_claimed(sid), False)

    def test_unknown_api_path_is_404_for_every_method(self):
        """静态目录挂在 `/` 上：不兜这一层，POST 未命中会被它答成 405。"""
        for method in ("GET", "POST", "DELETE"):
            with self.subTest(method):
                r = self.client.request(method, "/api/typo", json={})
                body = self.assert_envelope(r, "NOT_FOUND", status=404)
                self.assertEqual(body["message"], "接口不存在")

        nested = self.client.get(f"/api/sessions/{uuid.uuid4()}/nope")
        self.assert_envelope(nested, "NOT_FOUND", status=404)


class BusyContractTests(ApiContractCase):
    """409：占用挡在开流之前——成功与失败的边界就是「响应头有没有发出去」。"""

    def test_claimed_session_is_409_before_any_frame(self):
        sid = self.new_session()
        self.assertTrue(access.try_claim(sid))
        try:
            with patch("src.services.chat.astream", fake_astream):
                r = self.send(sid)
        finally:
            access.release(sid)

        self.assert_envelope(r, "SESSION_BUSY", status=409)
        self.assertEqual(r.text.count("event:"), 0, "409 必须是纯净的 JSON，不能混进 SSE 帧")
        self.assertIs(access.is_claimed(sid), False)

        # 释放后同一会话立刻可以再发，且走完整流：占用不会把会话永久锁死
        with patch("src.services.chat.astream", fake_astream):
            again = self.send(sid)
        self.assertEqual(again.status_code, 200)
        self.assertEqual([e["event"] for e in parse_sse(again.text)][-1], "done")


class ValidationContractTests(ApiContractCase):
    """422：请求形状/类型不合 schema；400 只说「值不合法」，两者不混用。"""

    def test_body_schema_violation_is_422_with_field_detail(self):
        sid = self.new_session()
        r = self.client.post(f"/api/sessions/{sid}/messages", json={"question": 123})
        body = self.assert_envelope(r, "INVALID_ARGUMENT", status=422, data_is_null=False)
        first = body["data"]["errors"][0]
        self.assertEqual(first["source"], "body")
        self.assertEqual(first["field"], "body.question")
        self.assertTrue(first["message"])

    def test_query_schema_violation_is_422(self):
        sid = self.new_session()
        r = self.client.get(f"/api/sessions/{sid}/messages?limit=0")
        body = self.assert_envelope(r, "INVALID_ARGUMENT", status=422, data_is_null=False)
        self.assertEqual(body["data"]["errors"][0]["field"], "query.limit")

    def test_missing_required_body_field_is_422(self):
        sid = self.new_session()
        r = self.client.post(f"/api/sessions/{sid}/messages", json={})
        self.assert_envelope(r, "INVALID_ARGUMENT", status=422, data_is_null=False)


class EnvelopeContractTests(ApiContractCase):
    """四种 4xx 放在一张表里比：形状必须完全一致，只有状态码与 code 不同。"""

    def test_all_4xx_share_one_shape(self):
        sid = self.new_session()

        def busy():
            self.assertTrue(access.try_claim(sid))
            try:
                return self.send(sid)
            finally:
                access.release(sid)

        def missing_question():
            return self.client.post(f"/api/sessions/{sid}/messages", json={})

        cases = {
            "400": (lambda: self.send(sid, question="x" * 2001), "INVALID_REQUEST"),
            "404": (lambda: self.client.get(f"/api/sessions/{uuid.uuid4()}"), "SESSION_NOT_FOUND"),
            "409": (busy, "SESSION_BUSY"),
            "422": (missing_question, "INVALID_ARGUMENT"),
        }
        seen: dict[str, dict] = {}
        for status, (call, code) in cases.items():
            with self.subTest(status):
                r = call()
                seen[status] = self.assert_envelope(
                    r, code, status=int(status), data_is_null=status != "422"
                )
        self.assertEqual(
            {status: set(body) for status, body in seen.items()},
            {status: ENVELOPE_KEYS for status in cases},
            "四种状态码的信封字段集合必须一模一样",
        )


class CancelContractTests(ApiContractCase):
    """取消接口：形状合规的 id 恒 200 + bool，只有畸形输入才 400。"""

    def test_unknown_run_id_is_200_and_false(self):
        r = self.client.post(f"/api/runs/{uuid.uuid4()}/cancel")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(set(r.json()), {"run_id", "cancelled"})
        self.assertIs(r.json()["cancelled"], False)

    def test_absurd_length_run_id_is_400(self):
        r = self.client.post("/api/runs/" + "a" * 65 + "/cancel")
        self.assert_envelope(r, "INVALID_REQUEST", status=400)


class SseErrorFrameContractTests(ApiContractCase):
    """流内失败：200 已经发出，只能靠 error 帧表达；载荷同样以 code 起头。"""

    def test_retryable_model_failure_is_masked_and_flagged(self):
        sid = self.new_session()
        upstream = LLMError("上游 503，base_url=http://x", retryable=True)
        with patch("src.services.chat.astream", lambda *a, **kw: failing_astream(upstream)):
            r = self.send(sid)

        self.assertEqual(r.status_code, 200, "开流之后状态码已经没有意义")
        events = parse_sse(r.text)
        self.assertEqual(events[-1]["event"], "error")
        err = events[-1]["data"]
        self.assertEqual(
            set(err), {"code", "message", "request_id", "run_id", "retryable"}, "error 帧键集固定"
        )
        self.assertEqual(err["code"], "MODEL_ERROR")
        self.assertTrue(err["retryable"])
        self.assertNotIn("base_url", err["message"], "可重试失败只回通用文案")
        self.assertEqual(err["run_id"], events[0]["data"]["run_id"])
        self.assertEqual(err["request_id"], r.headers.get(REQUEST_ID_HEADER))
        self.assertEqual([e["event"] for e in events], ["start", "delta", "error"])

    def test_timeout_is_a_distinct_code(self):
        sid = self.new_session()

        def timeout_stream(*args, **kwargs):
            async def run():
                try:
                    raise TimeoutError("read timeout")
                except TimeoutError as e:
                    raise LLMError("模型超时", retryable=True) from e
                yield  # pragma: no cover - 让函数成为异步生成器

            return run()

        with patch("src.services.chat.astream", timeout_stream):
            r = self.send(sid)
        err = parse_sse(r.text)[-1]["data"]
        self.assertEqual(err["code"], "MODEL_TIMEOUT")
        self.assertIn("超时", err["message"])

    def test_config_error_keeps_actionable_message(self):
        sid = self.new_session()
        detail = "缺少 DASHSCOPE_API_KEY：请检查 .env"
        with patch(
            "src.services.chat.astream",
            lambda *a, **kw: failing_astream(LLMError(detail, retryable=False)),
        ):
            r = self.send(sid)
        err = parse_sse(r.text)[-1]["data"]
        self.assertEqual(err["code"], "MODEL_ERROR")
        self.assertFalse(err["retryable"], "配置错重试也没用，前端不该给「重新发送」")
        self.assertIn("DASHSCOPE_API_KEY", err["message"], "不可重试的配置错要保留原文")

    def test_unexpected_error_is_internal_error(self):
        sid = self.new_session()
        with patch(
            "src.services.chat.astream",
            lambda *a, **kw: failing_astream(RuntimeError("SELECT * FROM secrets")),
        ):
            r = self.send(sid)
        err = parse_sse(r.text)[-1]["data"]
        self.assertEqual(err["code"], "INTERNAL_ERROR")
        self.assertEqual(err["message"], "服务器内部错误")
        self.assertTrue(err["retryable"])
        self.assertNotIn("secrets", err["message"])


class CorsContractTests(unittest.TestCase):
    """CORS 只在显式配置了来源时才挂：同源部署不该多出任何响应头。"""

    PREFLIGHT = {
        "Origin": "https://app.example.com",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }

    def test_preflight_is_answered_only_when_origins_configured(self):
        with patch("src.main.C.CORS_ORIGINS", ("https://app.example.com",)):
            configured = TestClient(create_app())
        r = configured.options("/api/sessions", headers=self.PREFLIGHT)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers.get("access-control-allow-origin"), "https://app.example.com")

        # Expose-Headers 只出现在实际响应上（预检响应没有这个头）：
        # 不暴露 X-Request-ID 的话，跨域前端读不到排障 id。
        ok = configured.get("/api/models", headers={"Origin": "https://app.example.com"})
        self.assertEqual(ok.status_code, 200)
        self.assertIn(REQUEST_ID_HEADER, ok.headers.get("access-control-expose-headers", ""))

        with patch("src.main.C.CORS_ORIGINS", ()):
            plain = TestClient(create_app())
        denied = plain.options("/api/sessions", headers=self.PREFLIGHT)
        self.assertIsNone(
            denied.headers.get("access-control-allow-origin"),
            "没配来源就不该挂中间件：同源部署多一个头都算契约变化",
        )


class OpenApiContractTests(unittest.TestCase):
    """OpenAPI 文档的 422 响应必须与真实四键错误信封一致，不暴露默认 HTTPValidationError。"""

    def test_openapi_422_uses_custom_error_envelope(self):
        schema = create_app().openapi()
        schemas = schema["components"]["schemas"]
        self.assertNotIn("HTTPValidationError", schemas)
        self.assertIn("ValidationErrorEnvelope", schemas)
        resp_422 = schema["paths"]["/api/sessions"]["post"]["responses"]["422"]
        ref = resp_422["content"]["application/json"]["schema"]["$ref"]
        self.assertEqual(ref, "#/components/schemas/ValidationErrorEnvelope")


if __name__ == "__main__":
    unittest.main()
