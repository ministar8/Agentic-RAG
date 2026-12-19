"""安全原语：密码哈希（scrypt）、HS256 JWT 签发验签与 Refresh Token 摘要。

完全基于 Python 标准库实现（`hashlib.scrypt`、`hmac`、`secrets`），零新增第三方依赖。
本模块位于 `src/infra/`，严禁依赖上层业务包。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.infra import settings as C

logger = logging.getLogger(__name__)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_SALT_BYTES = 16
_JWT_HEADER = {"alg": "HS256", "typ": "JWT"}


class JwtError(ValueError):
    """JWT 格式非法、签名错误或声明不符合预期。"""


class JwtExpiredError(JwtError):
    """JWT 已超过 `exp` 有效期。"""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not segment or not segment.isascii():
        raise JwtError("JWT 分段编码非法")
    pad = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(segment + pad)
    except ValueError as exc:
        raise JwtError("JWT Base64URL 解码失败") from exc


def hash_password(password: str) -> str:
    """使用随机盐与 `scrypt` 计算密码存储哈希。"""
    salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64url_encode(salt)}${_b64url_encode(dk)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """常量时间校验明文密码与存储的 `scrypt` 哈希是否匹配。"""
    parts = (stored_hash or "").split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = _b64url_decode(parts[4])
        expected = _b64url_decode(parts[5])
    except (ValueError, JwtError):
        return False
    if n <= 1 or r < 1 or p < 1 or not expected:
        return False
    try:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
    except ValueError:
        return False
    return hmac.compare_digest(derived, expected)


def hash_token(token: str) -> str:
    """计算 Refresh Token 的 SHA-256 十六进制摘要（数据库只存摘要不存明文）。"""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def encode_jwt(
    claims: Mapping[str, object],
    secret: str,
    *,
    ttl_seconds: int,
    token_type: str = "access",
    now: int | None = None,
) -> str:
    """签发 HS256 JWT，自动写入 `iat`、`exp`、`typ` 及缺省 `jti`。

    Args:
        claims: 业务声明（如 `sub`、`username`）。
        secret: 非空 HMAC-SHA256 密钥。
        ttl_seconds: 有效时长（秒），必须为正整数。
        token_type: 令牌用途标记（如 `"access"` 或 `"refresh"`）。
        now: 可选当前 Unix 秒级时间戳，供单元测试固定时钟。

    Returns:
        紧凑三段式 JWT 字符串。
    """
    if not secret:
        raise ValueError("JWT 密钥不能为空")
    if isinstance(ttl_seconds, bool) or ttl_seconds < 1:
        raise ValueError("ttl_seconds 必须为正整数")
    issued_at = int(time.time()) if now is None else int(now)
    payload: dict[str, object] = {
        **claims,
        "typ": token_type,
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
    }
    if not payload.get("jti"):
        payload["jti"] = uuid.uuid4().hex
    header_b64 = _b64url_encode(
        json.dumps(_JWT_HEADER, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode(
            "utf-8"
        )
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_jwt(
    token: str,
    secret: str,
    *,
    expected_type: str | None = "access",
    now: int | None = None,
) -> dict[str, Any]:
    """校验 HS256 JWT 签名、算法、有效期与用途声明，返回载荷字典。

    Raises:
        JwtExpiredError: 令牌已过期。
        JwtError: 格式错误、算法非 HS256、签名无效或 `typ` 不匹配。
    """
    if not secret:
        raise JwtError("JWT 密钥未配置")
    parts = (token or "").strip().split(".")
    if len(parts) != 3:
        raise JwtError("JWT 格式非法")
    header_b64, payload_b64, sig_b64 = parts
    if not header_b64.isascii() or not payload_b64.isascii():
        raise JwtError("JWT 分段编码非法")
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise JwtError("JWT 签名无效")

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JwtError("JWT JSON 解析失败") from exc
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise JwtError("不支持的 JWT 算法")
    if not isinstance(payload, dict):
        raise JwtError("JWT 载荷必须是对象")

    current = int(time.time()) if now is None else int(now)
    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise JwtError("JWT 缺少合法 exp 声明")
    if current >= exp:
        raise JwtExpiredError("JWT 已过期")

    nbf = payload.get("nbf")
    if nbf is not None:
        if isinstance(nbf, bool) or not isinstance(nbf, (int, float)):
            raise JwtError("JWT nbf 声明非法")
        if current < nbf:
            raise JwtError("JWT 尚未生效")

    if expected_type is not None and payload.get("typ") != expected_type:
        raise JwtError("JWT 用途类型不匹配")

    return payload


_MIN_JWT_SECRET_LEN = 32


def _warn_if_weak_secret(secret: str) -> str:
    if len(secret) < _MIN_JWT_SECRET_LEN:
        logger.warning(
            "JWT_SECRET 长度不足 %d 字符（当前 %d），生产环境建议使用至少 32 字节随机密钥",
            _MIN_JWT_SECRET_LEN,
            len(secret),
        )
    return secret


def resolve_jwt_secret(secret_file: Path | None = None) -> str:
    """获取 JWT 签名密钥：优先环境变量 `JWT_SECRET`，未配置时持久化到本机密钥文件。"""
    if C.JWT_SECRET:
        return _warn_if_weak_secret(C.JWT_SECRET)
    path = secret_file if secret_file is not None else C.JWT_SECRET_FILE
    if path.is_file():
        saved = path.read_text(encoding="utf-8").strip()
        if saved:
            return _warn_if_weak_secret(saved)
    generated = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generated, encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)
    logger.warning("未配置 JWT_SECRET，已自动生成本机签名密钥：%s", path)
    return generated
