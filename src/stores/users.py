"""用户与 Refresh Token 存储：基于 SQLite 持久化账号凭证与令牌吊销状态。

与 `SessionStore`、`RunStore` 共用 `data/sessions.db`，不占用库级 `PRAGMA user_version`；
数据库仅保存密码 `scrypt` 哈希与 Refresh Token SHA-256 摘要，不存任何明文凭证。
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict

from src.infra import settings as C
from src.stores.sessions import SqliteStoreBase, retry_readonly

UserRole = Literal["user", "admin"]
VALID_ROLES: frozenset[str] = frozenset({"user", "admin"})


class DuplicateUsernameError(ValueError):
    """用户名已被占用（继承 `ValueError` 以兼容底层通用校验捕获）。"""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS refresh_tokens (
    jti        TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user
    ON refresh_tokens(user_id, revoked_at);
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_expires
    ON refresh_tokens(expires_at);
"""


def _now() -> str:
    """生成 UTC ISO 毫秒级时间戳。"""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class UserPublicResponse(TypedDict):
    """对外安全的用户公开信息（不含密码哈希）。"""

    user_id: str
    username: str
    role: UserRole
    created_at: str


@dataclass(frozen=True)
class UserRecord:
    """用户表完整行记录。"""

    user_id: str
    username: str
    password_hash: str
    created_at: str
    updated_at: str
    role: UserRole = "user"

    def as_public(self) -> UserPublicResponse:
        """投影为对外公开字典，剔除 `password_hash`。"""
        return {
            "user_id": self.user_id,
            "username": self.username,
            "role": self.role,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RefreshTokenRecord:
    """Refresh Token 持久化记录（仅存摘要与吊销时间戳）。"""

    jti: str
    user_id: str
    token_hash: str
    expires_at: str
    revoked_at: str | None
    created_at: str


class UserStore(SqliteStoreBase):
    """SQLite 用户与刷新令牌仓储；全部方法同步，由服务层经 `run_db` 卸载调用。"""

    def __init__(self, path: str | Path) -> None:
        """初始化连接并幂等建表；传 `:memory:` 可使用纯内存库。"""
        super().__init__(path)
        self._setup()

    @retry_readonly
    def _setup(self) -> None:
        """幂等建表与索引；旧版库缺少 `role` 列时自动平滑迁移。"""
        with self._conn() as conn:
            if self._mem is None:
                conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "role" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")

    @staticmethod
    def _normalize_role(raw: object) -> UserRole:
        return "admin" if str(raw or "").strip().lower() == "admin" else "user"

    @classmethod
    def _user_row(cls, row: sqlite3.Row | None) -> UserRecord | None:
        if row is None:
            return None
        role_val = row["role"] if "role" in row.keys() else "user"
        return UserRecord(
            user_id=row["user_id"],
            username=row["username"],
            password_hash=row["password_hash"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            role=cls._normalize_role(role_val),
        )

    @staticmethod
    def _token_row(row: sqlite3.Row | None) -> RefreshTokenRecord | None:
        if row is None:
            return None
        return RefreshTokenRecord(
            jti=row["jti"],
            user_id=row["user_id"],
            token_hash=row["token_hash"],
            expires_at=row["expires_at"],
            revoked_at=row["revoked_at"],
            created_at=row["created_at"],
        )

    @retry_readonly
    def create_user(
        self,
        username: str,
        password_hash: str,
        *,
        user_id: str | None = None,
        role: UserRole | None = None,
    ) -> UserRecord:
        """插入新用户；未指定角色时首个注册用户自动设为 `admin`，其余为 `user`。"""
        clean_name = (username or "").strip()
        if not clean_name:
            raise ValueError("用户名不能为空")
        if not password_hash:
            raise ValueError("密码哈希不能为空")
        uid = (user_id or str(uuid.uuid4())).strip()
        if not uid:
            raise ValueError("user_id 不能为空")
        if role is not None and role not in VALID_ROLES:
            raise ValueError(f"非法角色：{role!r}")
        ts = _now()
        try:
            with self._conn() as conn:
                assigned_role: UserRole
                if role is not None:
                    assigned_role = role
                else:
                    # 显式抢占写锁，避免空库瞬间并发注册同时读到 0 而双双获得 admin。
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
                    assigned_role = (
                        "admin" if (row is not None and int(row["cnt"]) == 0) else "user"
                    )
                conn.execute(
                    "INSERT INTO users"
                    "(user_id, username, password_hash, role, created_at, updated_at)"
                    " VALUES(?, ?, ?, ?, ?, ?)",
                    (uid, clean_name, password_hash, assigned_role, ts, ts),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUsernameError("用户名已存在") from exc
        return UserRecord(uid, clean_name, password_hash, ts, ts, role=assigned_role)

    @retry_readonly
    def set_role(self, user_id: str, role: UserRole) -> bool:
        """修改指定用户的角色；用户不存在时返回 `False`。"""
        if role not in VALID_ROLES:
            raise ValueError(f"非法角色：{role!r}")
        uid = (user_id or "").strip()
        if not uid:
            return False
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE users SET role = ?, updated_at = ? WHERE user_id = ?",
                (role, _now(), uid),
            )
            return cur.rowcount == 1

    def get_by_username(self, username: str) -> UserRecord | None:
        """按用户名（忽略大小写）查询用户。"""
        clean_name = (username or "").strip()
        if not clean_name:
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
                (clean_name,),
            ).fetchone()
        return self._user_row(row)

    def get_by_id(self, user_id: str) -> UserRecord | None:
        """按 `user_id` 查询用户。"""
        uid = (user_id or "").strip()
        if not uid:
            return None
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return self._user_row(row)

    @retry_readonly
    def save_refresh_token(
        self, *, jti: str, user_id: str, token_hash: str, expires_at: str
    ) -> None:
        """登记新签发的 Refresh Token 摘要。"""
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO refresh_tokens(jti, user_id, token_hash, expires_at, revoked_at,"
                " created_at) VALUES(?, ?, ?, ?, NULL, ?)",
                (jti, user_id, token_hash, expires_at, _now()),
            )

    def get_refresh_token(self, jti: str) -> RefreshTokenRecord | None:
        """按 `jti` 查询 Refresh Token 记录。"""
        if not jti:
            return None
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM refresh_tokens WHERE jti = ?", (jti,)).fetchone()
        return self._token_row(row)

    @retry_readonly
    def revoke_refresh_token(self, jti: str, revoked_at: str | None = None) -> bool:
        """原子吊销单条 Refresh Token；仅当此前未吊销时返回 `True`（防重放竞态）。"""
        ts = revoked_at or _now()
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE refresh_tokens SET revoked_at = ? WHERE jti = ? AND revoked_at IS NULL",
                (ts, jti),
            )
            return cur.rowcount == 1

    @retry_readonly
    def revoke_all_for_user(self, user_id: str, revoked_at: str | None = None) -> int:
        """吊销指定用户的全部未失效 Refresh Token（用于重放攻击处置或全端下线）。"""
        ts = revoked_at or _now()
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE refresh_tokens SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                (ts, user_id),
            )
            return cur.rowcount

    @retry_readonly
    def purge_expired_tokens(self, now_iso: str | None = None) -> int:
        """清理已过期的 Refresh Token 记录。"""
        cutoff = now_iso or _now()
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM refresh_tokens WHERE expires_at <= ?", (cutoff,))
            return cur.rowcount


def build_user_store() -> UserStore:
    """构造默认用户与令牌存储（与 `sessions` / `runs` 共用 `C.SESSION_DB`）。"""
    return UserStore(C.SESSION_DB)
