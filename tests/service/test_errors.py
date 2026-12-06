"""统一异常层测试：信封形状、5xx 不泄漏、500 带头、白名单、日志可对号。

这里用**裸 FastAPI + `install()`**，不建服务、不碰 checkpointer：错误契约是应用级配置，
与具体路由无关，单独测才不会被业务代码干扰。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from src.api.errors import (
    REQUEST_ID_HEADER,
    install,
    status_for,
)
from src.api.sse import error_frame
from src.infra.llm import LLMError
from src.main import create_app
from src.services.errors import (
    BadRequest,
    Conflict,
    RunCancelled,
    ServiceError,
    SessionBusy,
    SessionNotFound,
    Unauthorized,
)


def _client(app: FastAPI) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        install(self.app)
        self.client = _client(self.app)

    def test_4xx_business_error_keeps_message(self):
        @self.app.get("/mine")
        def mine():
            raise SessionNotFound("这不是你的会话")

        r = self.client.get("/mine")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "SESSION_NOT_FOUND")
        self.assertEqual(r.json()["message"], "这不是你的会话")

    def test_5xx_business_error_hides_internal_detail(self):
        @self.app.get("/boom")
        def boom():
            raise ServiceError("SELECT * FROM secrets 崩了")

        r = self.client.get("/boom")
        self.assertEqual(r.status_code, 500)
        body = r.json()
        self.assertEqual(body["code"], "INTERNAL_ERROR")
        self.assertEqual(body["message"], "服务器内部错误")
        self.assertNotIn("secrets", body["message"])
        # 真相只进日志，日志里必须带 request_id
        with self.assertLogs("src.api.errors", level="ERROR") as logs:
            self.client.get("/boom", headers={REQUEST_ID_HEADER: "log-500"})
        self.assertIn("log-500", "\n".join(logs.output))
        self.assertIn("secrets", "\n".join(logs.output))

    def test_5xx_http_exception_hides_internal_detail(self):
        @self.app.get("/boom-http")
        def boom_http():
            raise HTTPException(500, "SELECT * FROM secrets 崩了")

        with self.assertLogs("src.api.errors", level="ERROR") as logs:
            r = self.client.get("/boom-http", headers={REQUEST_ID_HEADER: "http-500"})
        self.assertEqual(r.status_code, 500)
        body = r.json()
        # 框架 500 与兜底 handler 必须同一个 code，否则前端按 code 分支会分叉
        self.assertEqual(body["code"], "INTERNAL_ERROR")
        self.assertEqual(body["message"], "服务器内部错误")
        self.assertEqual(body["request_id"], "http-500")
        self.assertNotIn("secrets", body["message"])
        self.assertIn("secrets", "\n".join(logs.output))
        self.assertIn("http-500", "\n".join(logs.output))

    def test_cancelled_never_escapes_as_499(self):
        """499 只服务流内 retryable 推导，HTTP 通道归一到 500。

        499 是 nginx 的「客户端关闭请求」，由代理生成；应用真发出去，客户端会拿到一个
        它没有定义的码。走到这里说明取消被抛到了生成器之外——那是调用方的错。
        """

        @self.app.get("/cancelled")
        def cancelled():
            raise RunCancelled

        r = self.client.get("/cancelled")
        self.assertEqual(r.status_code, 500)
        self.assertEqual(r.json()["code"], "CANCELLED", "code 保留真实原因，便于对日志")
        self.assertEqual(r.json()["message"], "服务器内部错误", "5xx 不回业务文案")

    def test_unexpected_error_carries_request_id_header(self):
        @self.app.get("/x")
        def x():
            raise RuntimeError("boom")

        r = self.client.get("/x", headers={REQUEST_ID_HEADER: "rid-42"})
        self.assertEqual(r.status_code, 500)
        self.assertEqual(r.json()["code"], "INTERNAL_ERROR")
        self.assertEqual(r.headers.get(REQUEST_ID_HEADER), "rid-42")

    def test_http_exception_headers_are_preserved(self):
        @self.app.get("/teapot")
        def teapot():
            raise HTTPException(
                418,
                "短胖炸毛",
                headers={"WWW-Authenticate": "Bearer realm=x", "Retry-After": "5"},
            )

        r = self.client.get("/teapot")
        self.assertEqual(r.status_code, 418)
        self.assertEqual(r.json()["code"], "HTTP_ERROR")
        self.assertEqual(r.headers.get("www-authenticate"), "Bearer realm=x")
        self.assertEqual(r.headers.get("retry-after"), "5")

    def test_unknown_route_uses_envelope(self):
        r = self.client.get("/nope")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["code"], "NOT_FOUND")

    def test_validation_error_is_422_with_field_detail(self):
        """形状/类型不合 schema → 422 INVALID_ARGUMENT；400 留给「值不合法」的语义错。"""

        @self.app.post("/p")
        def p(title: int):  # noqa: ANN001 - 故意用错类型触发校验
            return {"ok": title}

        r = self.client.post("/p")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["code"], "INVALID_ARGUMENT")
        first = r.json()["data"]["errors"][0]
        self.assertEqual(first["source"], "query")
        self.assertEqual(first["field"], "query.title")

    def test_envelope_keys_are_fixed(self):
        """信封字段集合恒定，payload 一律走 data——客户端不必按状态码猜形状。"""
        r = self.client.get("/nope")
        self.assertEqual(set(r.json()), {"code", "message", "data", "request_id"})
        self.assertIsNone(r.json()["data"], "无明细时 data 必须是 null，不能缺键")

        @self.app.get("/mine")
        def mine():
            raise SessionNotFound("不是你的")

        r = self.client.get("/mine")
        self.assertEqual(set(r.json()), {"code", "message", "data", "request_id"})
        self.assertIsNone(r.json()["data"])


class RequestIdTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        install(self.app)
        self.client = _client(self.app)

    def test_generated_id_matches_header_and_body(self):
        r = self.client.get("/nope")
        rid = r.headers.get(REQUEST_ID_HEADER)
        self.assertTrue(rid)
        self.assertEqual(r.json()["request_id"], rid)

    def test_invalid_client_id_is_regenerated(self):
        for bad in ("bad id", "a;b", "x" * 100, "id\r\nInjected: 1"):
            r = self.client.get("/nope", headers={REQUEST_ID_HEADER: bad})
            rid = r.headers.get(REQUEST_ID_HEADER) or ""
            self.assertNotEqual(rid, bad)
            self.assertRegex(rid, r"^[A-Za-z0-9._:-]{1,64}$")
            self.assertEqual(r.json()["request_id"], rid)

    def test_client_id_is_reused_when_legal(self):
        r = self.client.get("/nope", headers={REQUEST_ID_HEADER: "trace.v1:abc_01"})
        self.assertEqual(r.headers.get(REQUEST_ID_HEADER), "trace.v1:abc_01")

    def test_handler_set_header_does_not_duplicate(self):
        @self.app.get("/custom")
        def custom():
            return JSONResponse({"ok": True}, headers={REQUEST_ID_HEADER: "from-handler"})

        r = self.client.get("/custom", headers={REQUEST_ID_HEADER: "from-client"})
        values = [v for k, v in r.headers.multi_items() if k.lower() == REQUEST_ID_HEADER.lower()]
        self.assertEqual(values, ["from-client"], "同名头必须只有一个，且以中间件为准")


class BadRequestMessageTests(unittest.TestCase):
    def test_bad_request_is_400(self):
        app = FastAPI()
        install(app)

        @app.get("/b")
        def b():
            raise BadRequest("参数不对")

        r = _client(app).get("/b")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_REQUEST")
        self.assertEqual(r.json()["message"], "参数不对")


class LoggingTests(unittest.TestCase):
    def test_4xx_log_carries_request_id(self):
        app = FastAPI()
        install(app)

        @app.get("/m")
        def m():
            raise SessionNotFound

        with self.assertLogs("src.api.errors", level="WARNING") as logs:
            _client(app).get("/m", headers={REQUEST_ID_HEADER: "w-1"})
        self.assertIn("w-1", "\n".join(logs.output))


class StatusForTests(unittest.TestCase):
    """映射表在 api 层：领域异常自己不知道 HTTP，改状态码不该动 services。"""

    def test_mapping(self):
        cases = [
            (BadRequest("x"), 400),
            (Unauthorized("x"), 401),
            (SessionNotFound("x"), 404),
            (SessionBusy("x"), 409),
            (Conflict("x"), 409),
            (RunCancelled("x"), 499),
            (ServiceError("x"), 500),
        ]
        for exc, expected in cases:
            self.assertEqual(status_for(exc), expected, type(exc).__name__)

    def test_unknown_subclass_falls_back_to_500(self):
        class Weird(ServiceError):
            code = "WEIRD"

        self.assertEqual(status_for(Weird("x")), 500)


class SseAndCorsTests(unittest.TestCase):
    def test_lowercase_timeout_messages_map_to_model_timeout(self):
        for msg in ("Request timed out", "read timeout", "gateway timeout"):
            with self.subTest(msg=msg):
                frame = error_frame(LLMError(msg, retryable=True), "rid-1")
                self.assertEqual(frame.data["code"], "MODEL_TIMEOUT")
                self.assertTrue(frame.data["retryable"])

    def test_wildcard_cors_disables_credentials(self):
        with patch("src.main.C.CORS_ORIGINS", ("*",)):
            app = create_app()
        cors = next(m for m in app.user_middleware if m.cls is CORSMiddleware)
        self.assertFalse(cors.kwargs["allow_credentials"])

        with patch("src.main.C.CORS_ORIGINS", ("http://localhost:5173",)):
            app2 = create_app()
        cors2 = next(m for m in app2.user_middleware if m.cls is CORSMiddleware)
        self.assertTrue(cors2.kwargs["allow_credentials"])


if __name__ == "__main__":
    unittest.main()
