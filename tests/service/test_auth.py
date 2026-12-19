"""JWT 鉴权全链路测试：密码哈希、HS256 令牌、用户存储与 /api/auth/* HTTP 契约。"""

from __future__ import annotations

import base64
import json
import tempfile
import time
import unittest
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from src.infra.security import (
    JwtError,
    JwtExpiredError,
    decode_jwt,
    encode_jwt,
    hash_password,
    hash_token,
    resolve_jwt_secret,
    verify_password,
)
from src.main import create_app
from src.services.auth import REFRESH_COOKIE_NAME
from src.stores.runs import RunStore
from src.stores.sessions import SessionStore
from src.stores.users import UserStore

TEST_SECRET = "unit-test-jwt-secret-key-0123456789abcdef"
FINAL_STATE: dict[str, Any] = {"status": "ok", "messages": [], "trace": [], "meta": {}}


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _parse_sse(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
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


class SecurityPrimitivesTests(unittest.TestCase):
    """底层密码哈希、HS256 JWT 编解码与密钥解析单元测试。"""

    def test_password_hash_and_verify(self) -> None:
        encoded = hash_password("BankPass#2026")
        self.assertTrue(encoded.startswith("scrypt$"))
        self.assertTrue(verify_password("BankPass#2026", encoded))
        self.assertFalse(verify_password("WrongPass#2026", encoded))
        self.assertFalse(verify_password("BankPass#2026", "broken-format"))
        # 同明文每次随机盐不同
        self.assertNotEqual(encoded, hash_password("BankPass#2026"))

    def test_jwt_roundtrip_and_type_check(self) -> None:
        token = encode_jwt(
            {"sub": "u-1", "username": "alice", "typ": "access"},
            TEST_SECRET,
            ttl_seconds=60,
        )
        claims = decode_jwt(token, TEST_SECRET, expected_type="access")
        self.assertEqual(claims["sub"], "u-1")
        self.assertEqual(claims["username"], "alice")
        self.assertEqual(claims["typ"], "access")

        with self.assertRaises(JwtError):
            decode_jwt(token, TEST_SECRET, expected_type="refresh")

    def test_jwt_rejects_expired_tampered_alg_none_and_non_ascii(self) -> None:
        now = 1_700_000_000
        expired = encode_jwt({"sub": "u-1", "typ": "access"}, TEST_SECRET, ttl_seconds=10, now=now)
        with self.assertRaises(JwtExpiredError):
            decode_jwt(expired, TEST_SECRET, expected_type="access", now=now + 11)

        # 篡改载荷段
        parts = expired.split(".")
        tampered_payload = _b64url(
            json.dumps({"sub": "admin", "typ": "access", "exp": now + 9999}).encode("utf-8")
        )
        tampered = f"{parts[0]}.{tampered_payload}.{parts[2]}"
        with self.assertRaises(JwtError):
            decode_jwt(tampered, TEST_SECRET, expected_type="access", now=now)

        # alg=none 攻击必须拒绝
        none_header = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8"))
        none_token = f"{none_header}.{parts[1]}."
        with self.assertRaises(JwtError):
            decode_jwt(none_token, TEST_SECRET, expected_type="access", now=now)

        # 非 ASCII 字符段应抛 JwtError 而不是 UnicodeEncodeError
        with self.assertRaises(JwtError):
            decode_jwt("中文.载荷.签名", TEST_SECRET, expected_type="access")

    def test_resolve_jwt_secret_persists_when_env_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            secret_path = Path(tmp) / "nested" / ".jwt_secret"
            with (
                patch("src.infra.security.C.JWT_SECRET", ""),
                patch("src.infra.security.C.JWT_SECRET_FILE", secret_path),
            ):
                first = resolve_jwt_secret()
                second = resolve_jwt_secret()
            self.assertEqual(first, second)
            self.assertGreaterEqual(len(first), 32)
            self.assertEqual(secret_path.read_text(encoding="utf-8").strip(), first)

        with patch("src.infra.security.C.JWT_SECRET", "explicit-secret"):
            self.assertEqual(resolve_jwt_secret(), "explicit-secret")


class UserStoreTests(unittest.TestCase):
    """用户表与 Refresh Token 表存储语义单元测试。"""

    def setUp(self) -> None:
        self.store = UserStore(":memory:")

    def test_create_user_is_case_insensitive_unique(self) -> None:
        created = self.store.create_user("Alice_01", hash_password("secret123"))
        self.assertEqual(created.username, "Alice_01")
        with self.assertRaises(ValueError):
            self.store.create_user("alice_01", hash_password("secret123"))

        fetched = self.store.get_by_username("ALICE_01")
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched.user_id, created.user_id)
        self.assertEqual(self.store.get_by_id(created.user_id), created)

    def test_refresh_token_lifecycle_and_atomic_revocation(self) -> None:
        user = self.store.create_user("bob", hash_password("secret123"))
        digest = hash_token("raw-refresh-1")
        self.store.save_refresh_token(
            jti="jti-1",
            user_id=user.user_id,
            token_hash=digest,
            expires_at="2099-01-01T00:00:00Z",
        )
        row = self.store.get_refresh_token("jti-1")
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row.token_hash, digest)
        self.assertIsNone(row.revoked_at)

        # 原子吊销：第一次返回 True，第二次重复吊销返回 False
        self.assertTrue(self.store.revoke_refresh_token("jti-1"))
        self.assertFalse(self.store.revoke_refresh_token("jti-1"))

        # 批量吊销与过期清理
        self.store.save_refresh_token(
            jti="jti-active",
            user_id=user.user_id,
            token_hash=hash_token("raw-2"),
            expires_at="2099-01-01T00:00:00Z",
        )
        self.store.save_refresh_token(
            jti="jti-expired",
            user_id=user.user_id,
            token_hash=hash_token("raw-3"),
            expires_at="2020-01-01T00:00:00Z",
        )
        self.assertEqual(self.store.revoke_all_for_user(user.user_id), 2)
        self.assertGreaterEqual(self.store.purge_expired_tokens(now_iso="2026-01-01T00:00:00Z"), 1)
        self.assertIsNone(self.store.get_refresh_token("jti-expired"))


class JwtAuthApiTests(unittest.TestCase):
    """端到端 HTTP JWT 鉴权测试（AUTH_ENABLED=True 默认开启）。"""

    def setUp(self) -> None:
        self._stack = ExitStack()
        self._stack.enter_context(patch("src.main.preflight", new=AsyncMock(return_value=[])))
        self._stack.enter_context(
            patch("src.main.build_checkpointer", new=AsyncMock(return_value=InMemorySaver()))
        )
        self._stack.enter_context(
            patch("src.main.build_session_store", return_value=SessionStore(":memory:"))
        )
        self._stack.enter_context(
            patch("src.main.build_run_store", return_value=RunStore(":memory:"))
        )
        self._stack.enter_context(
            patch("src.main.build_user_store", return_value=UserStore(":memory:"))
        )
        self._stack.enter_context(patch("src.main.resolve_jwt_secret", return_value=TEST_SECRET))
        self._stack.enter_context(patch("src.main.C.AUTH_ENABLED", True))
        self._stack.enter_context(patch("src.main.C.JWT_COOKIE_SECURE", False))
        self.app = create_app()
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self._stack.close()

    def _register(self, username: str, password: str = "Pass123456") -> tuple[str, str]:
        """注册并返回 (access_token, refresh_cookie_value)。"""
        r = self.client.post(
            "/api/auth/register",
            json={"username": username, "password": password},
        )
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        refresh_cookie = r.cookies.get(REFRESH_COOKIE_NAME)
        self.assertTrue(refresh_cookie)
        assert refresh_cookie is not None
        return body["access_token"], refresh_cookie

    def test_public_vs_protected_routes_when_auth_enabled(self) -> None:
        # 公开接口无需令牌
        self.assertEqual(self.client.get("/api/models").status_code, 200)
        with patch("src.api.routes.preflight", new=AsyncMock(return_value=[])):
            self.assertEqual(self.client.get("/api/health").status_code, 200)

        # 受保护接口无令牌一律 401 + WWW-Authenticate: Bearer
        sid = str(uuid.uuid4())
        protected_calls = [
            ("GET", "/api/sessions", None),
            ("POST", "/api/sessions", {"session_id": sid}),
            ("POST", f"/api/sessions/{sid}/messages", {"question": "测试"}),
            ("POST", "/api/runs/run-1/cancel", None),
            ("GET", "/api/auth/me", None),
        ]
        for method, path, payload in protected_calls:
            with self.subTest(method=method, path=path):
                r = self.client.request(
                    method,
                    path,
                    json=payload,
                    headers={"X-User-Id": "forged-owner"},
                )
                self.assertEqual(r.status_code, 401, r.text)
                self.assertEqual(r.json()["code"], "UNAUTHORIZED")
                self.assertEqual(r.headers.get("www-authenticate"), "Bearer")

    def test_register_validation_and_duplicate_conflict(self) -> None:
        bad_user = self.client.post(
            "/api/auth/register",
            json={"username": "a", "password": "Password123"},
        )
        self.assertEqual(bad_user.status_code, 400)
        self.assertEqual(bad_user.json()["code"], "INVALID_REQUEST")

        short_pwd = self.client.post(
            "/api/auth/register",
            json={"username": "valid_user", "password": "123"},
        )
        self.assertEqual(short_pwd.status_code, 400)
        self.assertEqual(short_pwd.json()["code"], "INVALID_REQUEST")

        first = self.client.post(
            "/api/auth/register",
            json={"username": "Alice", "password": "Password123"},
        )
        self.assertEqual(first.status_code, 201)
        body = first.json()
        self.assertEqual(body["token_type"], "Bearer")
        self.assertEqual(body["user"]["username"], "Alice")
        self.assertNotIn("password_hash", first.text)
        set_cookie = first.headers.get("set-cookie", "")
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("Path=/api/auth", set_cookie)

        # 忽略大小写判重
        dup = self.client.post(
            "/api/auth/register",
            json={"username": "alice", "password": "Password123"},
        )
        self.assertEqual(dup.status_code, 409)
        self.assertEqual(dup.json()["code"], "CONFLICT")

    def test_login_and_me_and_token_misuse_rejected(self) -> None:
        _, refresh_cookie = self._register("bob_user", "StrongPass1")

        # 错密码与不存在用户返回一致的中性 401 文案（不枚举账号）
        wrong_pwd = self.client.post(
            "/api/auth/login",
            json={"username": "bob_user", "password": "WrongPassword"},
        )
        missing_user = self.client.post(
            "/api/auth/login",
            json={"username": "nobody_here", "password": "StrongPassword"},
        )
        self.assertEqual(wrong_pwd.status_code, 401)
        self.assertEqual(missing_user.status_code, 401)
        self.assertEqual(wrong_pwd.json()["message"], missing_user.json()["message"])

        # 正常登录
        ok = self.client.post(
            "/api/auth/login",
            json={"username": "bob_user", "password": "StrongPass1"},
        )
        self.assertEqual(ok.status_code, 200)
        token = ok.json()["access_token"]

        me = self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me.status_code, 200)
        self.assertTrue(me.json()["auth_enabled"])
        self.assertEqual(me.json()["user"]["username"], "bob_user")

        # Refresh Token 不能冒充 Access Token
        as_bearer = self.client.get(
            "/api/sessions",
            headers={"Authorization": f"Bearer {refresh_cookie}"},
        )
        self.assertEqual(as_bearer.status_code, 401)

        # 过期 Access Token 被拒
        expired = encode_jwt(
            {"sub": ok.json()["user"]["user_id"], "username": "bob_user", "typ": "access"},
            TEST_SECRET,
            ttl_seconds=1,
            now=int(time.time()) - 100,
        )
        exp_resp = self.client.get(
            "/api/sessions",
            headers={"Authorization": f"Bearer {expired}"},
        )
        self.assertEqual(exp_resp.status_code, 401)

    def test_authenticated_chat_and_cross_user_isolation(self) -> None:
        token_a, _ = self._register("alice_iso", "Pass123456")
        token_b, _ = self._register("bob_iso", "Pass123456")
        headers_a = {"Authorization": f"Bearer {token_a}"}
        # 即便 B 伪造 X-User-Id 也不能越权
        headers_b = {"Authorization": f"Bearer {token_b}", "X-User-Id": "alice_iso"}

        sid = str(uuid.uuid4())
        created = self.client.post(
            "/api/sessions",
            json={"session_id": sid, "title": "A 的私密会话"},
            headers=headers_a,
        )
        self.assertEqual(created.status_code, 201, created.text)

        async def fake_stream(question: str, **kw: Any):
            yield "token", "你好"
            yield "done", FINAL_STATE

        with patch("src.services.chat.astream", fake_stream):
            chat = self.client.post(
                f"/api/sessions/{sid}/messages",
                json={"question": "基本户开户需要什么资料"},
                headers=headers_a,
            )
        self.assertEqual(chat.status_code, 200, chat.text)
        events = _parse_sse(chat.text)
        self.assertEqual([e["event"] for e in events], ["start", "delta", "done"])

        # B 看不到 A 的会话
        self.assertEqual(self.client.get("/api/sessions", headers=headers_b).json()["sessions"], [])
        self.assertEqual(
            self.client.get(f"/api/sessions/{sid}", headers=headers_b).status_code, 404
        )
        self.assertEqual(
            self.client.post(
                f"/api/sessions/{sid}/messages",
                json={"question": "越权发问"},
                headers=headers_b,
            ).status_code,
            404,
        )

    def test_refresh_rotation_and_reuse_attack_revokes_family(self) -> None:
        _, refresh_1 = self._register("rot_user", "Pass123456")

        # 第一次刷新成功，拿到新 access token 与轮换后的 refresh_2
        self.client.cookies.set(REFRESH_COOKIE_NAME, refresh_1)
        r1 = self.client.post("/api/auth/refresh")
        self.assertEqual(r1.status_code, 200, r1.text)
        refresh_2 = r1.cookies.get(REFRESH_COOKIE_NAME)
        self.assertTrue(refresh_2)
        assert refresh_2 is not None
        self.assertNotEqual(refresh_1, refresh_2)
        access_2 = r1.json()["access_token"]
        self.assertEqual(
            self.client.get(
                "/api/auth/me", headers={"Authorization": f"Bearer {access_2}"}
            ).status_code,
            200,
        )

        # 重放旧 refresh_1：返回 401，并触发全量吊销（连同 refresh_2 一并作废）
        self.client.cookies.set(REFRESH_COOKIE_NAME, refresh_1)
        replay = self.client.post("/api/auth/refresh")
        self.assertEqual(replay.status_code, 401)

        self.client.cookies.set(REFRESH_COOKIE_NAME, refresh_2)
        after_revoke = self.client.post("/api/auth/refresh")
        self.assertEqual(after_revoke.status_code, 401)

    def test_logout_revokes_refresh_token_and_is_idempotent(self) -> None:
        _, refresh_cookie = self._register("logout_user", "Pass123456")

        self.client.cookies.set(REFRESH_COOKIE_NAME, refresh_cookie)
        out = self.client.post("/api/auth/logout")
        self.assertEqual(out.status_code, 204)

        # 退出后用原 Refresh Cookie 刷新必须失败
        self.client.cookies.set(REFRESH_COOKIE_NAME, refresh_cookie)
        self.assertEqual(self.client.post("/api/auth/refresh").status_code, 401)

        # 无 Cookie 再次退出仍幂等返回 204
        self.client.cookies.clear()
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 204)

    def test_login_rejects_oversized_password_before_scrypt(self) -> None:
        self._register("dos_guard_user", "Pass123456")
        with patch("src.services.auth.verify_password") as mock_verify:
            resp = self.client.post(
                "/api/auth/login",
                json={"username": "dos_guard_user", "password": "A" * 129},
            )
        self.assertEqual(resp.status_code, 401)
        mock_verify.assert_not_called()


class AuthDisabledCompatTests(unittest.TestCase):
    """AUTH_ENABLED=False 调试兼容模式：允许匿名访问与 X-User-Id 回退。"""

    def test_me_and_sessions_work_without_token_when_disabled(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("src.main.preflight", new=AsyncMock(return_value=[])))
            stack.enter_context(
                patch("src.main.build_checkpointer", new=AsyncMock(return_value=InMemorySaver()))
            )
            stack.enter_context(
                patch("src.main.build_session_store", return_value=SessionStore(":memory:"))
            )
            stack.enter_context(
                patch("src.main.build_run_store", return_value=RunStore(":memory:"))
            )
            stack.enter_context(
                patch("src.main.build_user_store", return_value=UserStore(":memory:"))
            )
            stack.enter_context(patch("src.main.resolve_jwt_secret", return_value=TEST_SECRET))
            stack.enter_context(patch("src.main.C.AUTH_ENABLED", False))
            with TestClient(create_app()) as client:
                me = client.get("/api/auth/me")
                self.assertEqual(me.status_code, 200)
                self.assertEqual(me.json(), {"user": None, "auth_enabled": False})

                sessions = client.get("/api/sessions", headers={"X-User-Id": "dev-1"})
                self.assertEqual(sessions.status_code, 200)

    def test_weak_jwt_secret_logs_warning(self) -> None:
        from src.infra.security import resolve_jwt_secret

        with patch("src.infra.security.C.JWT_SECRET", "short-secret"):
            with self.assertLogs("src.infra.security", level="WARNING") as cm:
                secret = resolve_jwt_secret()
        self.assertEqual(secret, "short-secret")
        self.assertTrue(any("长度不足 32" in msg for msg in cm.output))

    def test_concurrent_first_registrations_grant_single_admin(self) -> None:
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp) / "race.db")
            with ThreadPoolExecutor(max_workers=4) as pool:
                users = list(
                    pool.map(
                        lambda i: store.create_user(f"user_{i}", "scrypt$hash"),
                        range(4),
                    )
                )
            admins = [u for u in users if u.role == "admin"]
            self.assertEqual(len(admins), 1)


if __name__ == "__main__":
    unittest.main()
