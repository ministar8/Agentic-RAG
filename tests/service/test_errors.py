"""统一异常层测试：信封形状、5xx 不泄漏、500 带头、白名单、日志可对号。

这里用**裸 FastAPI + `install()`**，不建服务、不碰 checkpointer：错误契约是应用级配置，
与具体路由无关，单独测才不会被业务代码干扰。
"""

from __future__ import annotations

import unittest

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from src.service.errors import (
    REQUEST_ID_HEADER,
    AppError,
    BadRequest,
    SessionNotFound,
    install,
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
            raise AppError("SELECT * FROM secrets 崩了")

        r = self.client.get("/boom")
        self.assertEqual(r.status_code, 500)
        body = r.json()
        self.assertEqual(body["code"], "INTERNAL_ERROR")
        self.assertEqual(body["message"], "服务器内部错误")
        self.assertNotIn("secrets", body["message"])
        # 真相只进日志，日志里必须带 request_id
        with self.assertLogs("src.service.errors", level="ERROR") as logs:
            self.client.get("/boom", headers={REQUEST_ID_HEADER: "log-500"})
        self.assertIn("log-500", "\n".join(logs.output))
        self.assertIn("secrets", "\n".join(logs.output))

    def test_5xx_http_exception_hides_internal_detail(self):
        @self.app.get("/boom-http")
        def boom_http():
            raise HTTPException(500, "SELECT * FROM secrets 崩了")

        with self.assertLogs("src.service.errors", level="ERROR") as logs:
            r = self.client.get("/boom-http", headers={REQUEST_ID_HEADER: "http-500"})
        self.assertEqual(r.status_code, 500)
        body = r.json()
        self.assertEqual(body["code"], "HTTP_ERROR")
        self.assertEqual(body["message"], "服务器内部错误")
        self.assertEqual(body["request_id"], "http-500")
        self.assertNotIn("secrets", body["message"])
        self.assertIn("secrets", "\n".join(logs.output))
        self.assertIn("http-500", "\n".join(logs.output))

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

    def test_validation_error_has_source_and_field(self):
        @self.app.post("/p")
        def p(title: int):  # noqa: ANN001 - 故意用错类型触发校验
            return {"ok": title}

        r = self.client.post("/p")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["code"], "INVALID_ARGUMENT")
        first = r.json()["errors"][0]
        self.assertEqual(first["source"], "query")
        self.assertEqual(first["field"], "query.title")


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

        with self.assertLogs("src.service.errors", level="WARNING") as logs:
            _client(app).get("/m", headers={REQUEST_ID_HEADER: "w-1"})
        self.assertIn("w-1", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
