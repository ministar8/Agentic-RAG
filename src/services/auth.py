"""认证用例服务：注册、登录、双 Token 轮换刷新、登出吊销与 Access Token 校验。

密码哈希（`scrypt`）与同步 SQLite 读写全部经 `run_db` 卸载到线程池，避免阻塞事件循环。
"""

from __future__ import annotations

import hmac
import logging
import re
import time
import uuid
from collections.abc import Collection
from datetime import UTC, datetime

from src.infra import settings as C
from src.infra.security import (
    JwtError,
    JwtExpiredError,
    decode_jwt,
    encode_jwt,
    hash_password,
    hash_token,
    verify_password,
)
from src.services.dto import AuthTokenResponse, UserPublicResponse
from src.services.errors import BadRequest, Conflict, Unauthorized
from src.services.threads import run_db
from src.stores.users import DuplicateUsernameError, UserRecord, UserRole, UserStore

logger = logging.getLogger(__name__)

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
_PASSWORD_MIN = 8
_PASSWORD_MAX = 128
# 用户不存在时用于消耗同等 scrypt 计算时间，降低账号枚举时序差异。
_DUMMY_PASSWORD_HASH = hash_password("dummy-timing-guard-password")

REFRESH_COOKIE_NAME = "rag_refresh_token"
REFRESH_COOKIE_PATH = "/api/auth"


def _validate_username(username: str) -> str:
    clean = (username or "").strip()
    if not _USERNAME_RE.fullmatch(clean):
        raise BadRequest("用户名需为 3–32 位字母、数字或 . _ -")
    return clean


def _validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < _PASSWORD_MIN or not password.strip():
        raise BadRequest(f"密码长度不能少于 {_PASSWORD_MIN} 位")
    if len(password) > _PASSWORD_MAX:
        raise BadRequest(f"密码长度不能超过 {_PASSWORD_MAX} 位")
    return password


def _iso_from_ts(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="milliseconds")


class AuthService:
    """JWT 双 Token 认证用例编排。"""

    def __init__(
        self,
        *,
        users: UserStore,
        secret: str,
        access_ttl_seconds: int = 1800,
        refresh_ttl_seconds: int = 7 * 86400,
        admin_usernames: Collection[str] | None = None,
    ) -> None:
        """注入用户仓储、签名密钥、双 Token 有效期与管理员用户名白名单。"""
        if not secret:
            raise ValueError("JWT 密钥不能为空")
        self.users = users
        self.secret = secret
        self.access_ttl_seconds = access_ttl_seconds
        self.refresh_ttl_seconds = refresh_ttl_seconds
        raw_admins = C.AUTH_ADMIN_USERNAMES if admin_usernames is None else admin_usernames
        self.admin_usernames = frozenset(
            name.strip().lower() for name in raw_admins if name.strip()
        )

    async def _issue_pair(self, user: UserRecord) -> tuple[AuthTokenResponse, str]:
        """签发短效 Access Token（含角色声明）与持久化长效 Refresh Token。"""
        now = int(time.time())
        access_token = encode_jwt(
            {"sub": user.user_id, "username": user.username, "role": user.role},
            self.secret,
            ttl_seconds=self.access_ttl_seconds,
            token_type="access",
            now=now,
        )
        refresh_jti = uuid.uuid4().hex
        refresh_token = encode_jwt(
            {"sub": user.user_id, "jti": refresh_jti},
            self.secret,
            ttl_seconds=self.refresh_ttl_seconds,
            token_type="refresh",
            now=now,
        )
        await run_db(
            self.users.save_refresh_token,
            jti=refresh_jti,
            user_id=user.user_id,
            token_hash=hash_token(refresh_token),
            expires_at=_iso_from_ts(now + self.refresh_ttl_seconds),
        )
        payload: AuthTokenResponse = {
            "access_token": access_token,
            "token_type": "Bearer",
            "expires_in": self.access_ttl_seconds,
            "user": user.as_public(),
        }
        return payload, refresh_token

    async def register(self, username: str, password: str) -> tuple[AuthTokenResponse, str]:
        """注册新账号并直接签发双 Token（命中管理员白名单或首个账号自动获得 `admin`）。"""
        clean_name = _validate_username(username)
        clean_pwd = _validate_password(password)
        pwd_hash = await run_db(hash_password, clean_pwd)
        forced_role: UserRole | None = (
            "admin" if clean_name.lower() in self.admin_usernames else None
        )
        try:
            user = await run_db(self.users.create_user, clean_name, pwd_hash, role=forced_role)
        except DuplicateUsernameError as exc:
            raise Conflict("用户名已存在") from exc
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        return await self._issue_pair(user)

    async def login(self, username: str, password: str) -> tuple[AuthTokenResponse, str]:
        """校验用户名与密码并签发双 Token；失败统一返回中性 401 文案。"""
        clean_name = (username or "").strip()
        if not clean_name or len(clean_name) > 64 or not password or len(password) > _PASSWORD_MAX:
            raise Unauthorized("用户名或密码错误")
        user = await run_db(self.users.get_by_username, clean_name)
        stored_hash = user.password_hash if user is not None else _DUMMY_PASSWORD_HASH
        matched = await run_db(verify_password, password, stored_hash)
        if user is None or not matched:
            raise Unauthorized("用户名或密码错误")
        return await self._issue_pair(user)

    async def refresh(self, raw_refresh_token: str | None) -> tuple[AuthTokenResponse, str]:
        """轮换 Refresh Token 并签发新 Access Token；检测到旧令牌重放时吊销该用户全量令牌。"""
        if not raw_refresh_token:
            raise Unauthorized("登录已失效，请重新登录")
        try:
            claims = decode_jwt(raw_refresh_token, self.secret, expected_type="refresh")
        except JwtExpiredError as exc:
            raise Unauthorized("登录已过期，请重新登录") from exc
        except JwtError as exc:
            raise Unauthorized("刷新凭证无效，请重新登录") from exc

        jti = claims.get("jti")
        user_id = claims.get("sub")
        if not isinstance(jti, str) or not jti or not isinstance(user_id, str) or not user_id:
            raise Unauthorized("刷新凭证声明缺失")

        record = await run_db(self.users.get_refresh_token, jti)
        if (
            record is None
            or record.user_id != user_id
            or not hmac.compare_digest(record.token_hash, hash_token(raw_refresh_token))
        ):
            raise Unauthorized("刷新凭证无效，请重新登录")

        revoked_now = await run_db(self.users.revoke_refresh_token, jti)
        if not revoked_now:
            # 该 Refresh Token 此前已被使用或吊销，按重放风险吊销该用户所有活跃刷新令牌
            count = await run_db(self.users.revoke_all_for_user, user_id)
            logger.warning(
                "检测到已失效 Refresh Token 重放，已吊销用户全部活跃令牌 user_id=%s count=%d",
                user_id,
                count,
            )
            raise Unauthorized("登录凭证已失效，请重新登录")

        user = await run_db(self.users.get_by_id, user_id)
        if user is None:
            raise Unauthorized("用户不存在或已注销")
        return await self._issue_pair(user)

    async def logout(self, raw_refresh_token: str | None) -> None:
        """幂等吊销当前 Refresh Token（缺失、损坏或已过期均静默成功）。"""
        if not raw_refresh_token:
            return
        try:
            claims = decode_jwt(raw_refresh_token, self.secret, expected_type="refresh")
        except JwtError:
            return
        jti = claims.get("jti")
        if isinstance(jti, str) and jti:
            await run_db(self.users.revoke_refresh_token, jti)

    def verify_access_claims(self, access_token: str) -> tuple[str, UserRole]:
        """无状态校验 Access Token 并返回 `(user_id, role)`；旧令牌缺 `role` 时按 `user` 处理。"""
        try:
            claims = decode_jwt(access_token, self.secret, expected_type="access")
        except JwtExpiredError as exc:
            raise Unauthorized("登录已过期，请重新登录") from exc
        except JwtError as exc:
            raise Unauthorized("认证凭证无效") from exc
        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise Unauthorized("认证凭证缺少用户标识")
        raw_role = claims.get("role")
        role: UserRole = "admin" if raw_role == "admin" else "user"
        return sub.strip(), role

    def verify_access_token(self, access_token: str) -> str:
        """无状态校验 Access Token 并返回 `user_id`（`sub`），供请求级归属裁决使用。"""
        user_id, _ = self.verify_access_claims(access_token)
        return user_id

    async def current_user(self, access_token: str) -> UserPublicResponse:
        """校验 Access Token 并读取最新用户公开信息。"""
        user_id = self.verify_access_token(access_token)
        user = await run_db(self.users.get_by_id, user_id)
        if user is None:
            raise Unauthorized("用户不存在或已注销")
        return user.as_public()
