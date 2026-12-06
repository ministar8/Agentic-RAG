"""会话元数据存储：基于 SQLite 持久化标题、归属与创建/活跃时间。

会话正文、证据与 trace 以 checkpoint 为唯一真源，本模块仅维护标题层元数据。
使用表级 `schema_migrations(scope, version)` 登记迁移版本，不占用与 checkpoint
saver 共享的库级 `PRAGMA user_version` 槽位。
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import TypedDict

from src.infra import settings as C


class SessionMetaResponse(TypedDict):
    """会话元数据对外平铺字典；由 `SessionMeta.as_dict()` 返回，供 API 契约复用。"""

    session_id: str
    title: str
    created_at: str
    updated_at: str


DEFAULT_OWNER = "local"
DEFAULT_TITLE = "新会话"
TITLE_MAX = 200
_TITLE_FROM_QUESTION = 24  # 首问自动生成标题的截断长度

# 当前表级 schema 版本（scope='sessions'）：v1 使用 thread_id，v2 改名为 session_id。
_SCHEMA_VERSION = 2

_VERSIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    scope   TEXT PRIMARY KEY,
    version INTEGER NOT NULL
);
"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    owner      TEXT NOT NULL,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_owner_activity
    ON sessions(owner, updated_at DESC, created_at DESC);
"""


def _now() -> str:
    """生成 UTC ISO 毫秒级时间戳，字典序与时间序一致，可与 checkpoint 时间戳直接比较。"""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def title_from_question(question: str) -> str:
    """将首问折叠空白并截断为会话标题；空白输入回退为默认标题。"""
    text = " ".join((question or "").split())
    if not text:
        return DEFAULT_TITLE
    if len(text) <= _TITLE_FROM_QUESTION:
        return text
    return text[:_TITLE_FROM_QUESTION] + "…"


def clean_title(title: str | None) -> str:
    """去除首尾空白并校验用户自定义标题。

    Raises:
        ValueError: 标题为空或超过 `TITLE_MAX` 字符上限。
    """
    text = (title or "").strip()
    if not text:
        raise ValueError("标题不能为空")
    if len(text) > TITLE_MAX:
        raise ValueError(f"标题超长（上限 {TITLE_MAX} 字符）")
    return text


@dataclass(frozen=True)
class SessionMeta:
    """单条会话元数据（不含消息正文）。"""

    session_id: str
    owner: str
    title: str
    created_at: str
    updated_at: str

    def as_dict(self) -> SessionMetaResponse:
        """转换为对外接口使用的平铺字典。"""
        return {
            "session_id": self.session_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """查询指定表的列名集合，用于幂等迁移探测。"""
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """将旧版 `sessions.thread_id` 列改名为 `session_id`，保留原行数据。"""
    if "thread_id" in _columns(conn, "sessions"):
        conn.execute("ALTER TABLE sessions RENAME COLUMN thread_id TO session_id")


def _read_schema_version(conn: sqlite3.Connection, scope: str) -> int:
    """读取表级迁移版本；尚未登记时返回 0。"""
    row = conn.execute("SELECT version FROM schema_migrations WHERE scope=?", (scope,)).fetchone()
    return int(row["version"]) if row else 0


def _write_schema_version(conn: sqlite3.Connection, scope: str, version: int) -> None:
    """幂等登记或更新表级迁移版本。"""
    conn.execute(
        "INSERT INTO schema_migrations(scope, version) VALUES(?, ?)"
        " ON CONFLICT(scope) DO UPDATE SET version=excluded.version",
        (scope, version),
    )


_READONLY_MESSAGE = "attempt to write a readonly database"
_WRITE_RETRY_ATTEMPTS = 2
_WRITE_RETRY_DELAY_S = 0.02


def retry_readonly[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """对 SQLite WAL 短连接瞬时只读错误重放一次，其余错误原样抛出。

    文件库短连接关闭触发 WAL checkpoint 删除 `-wal` 时，并发写连接在 Windows 上
    偶发 `attempt to write a readonly database`。仅装饰幂等写方法，其他确定性
    `OperationalError` 不重试。
    """

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        for attempt in range(_WRITE_RETRY_ATTEMPTS):
            try:
                return fn(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                retryable = _READONLY_MESSAGE in str(exc).lower()
                if not retryable or attempt + 1 >= _WRITE_RETRY_ATTEMPTS:
                    raise
                time.sleep(_WRITE_RETRY_DELAY_S)
        raise AssertionError("retry_readonly：循环必然 return 或 raise")

    return wrapper


class SqliteStoreBase:
    """SQLite 存储底座：文件模式按次短连接，`:memory:` 模式共享长连接并加锁串行化。"""

    path: str
    _mem: sqlite3.Connection | None
    _mem_lock: threading.Lock

    def __init__(self, path: str | Path) -> None:
        """记录数据库路径并初始化内存连接；建表由子类 `_setup()` 完成。"""
        self.path = str(path)
        self._mem_lock = threading.Lock()
        self._mem: sqlite3.Connection | None = None
        if self.path == ":memory:":
            self._mem = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem.row_factory = sqlite3.Row

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """提供事务上下文：正常提交，任何异常（含 `BaseException`）均回滚。"""
        if self._mem is not None:
            with self._mem_lock:
                try:
                    yield self._mem
                    self._mem.commit()
                except BaseException:
                    self._mem.rollback()
                    raise
            return
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()


class SessionStore(SqliteStoreBase):
    """SQLite 会话元数据表；全部方法为同步单行/轻量查询，异步服务层经 `run_db` 调用。"""

    def __init__(self, path: str | Path) -> None:
        """初始化连接并幂等建表；传 `:memory:` 可使用纯内存库。"""
        super().__init__(path)
        self._setup()

    @retry_readonly
    def _setup(self) -> None:
        """幂等初始化并按表级版本迁移 `sessions` 表，不触碰库级 `PRAGMA user_version`。"""
        with self._conn() as conn:
            if self._mem is None:
                # WAL 为库级持久属性，仅在初始化时设置一次，避免读路径争抢写锁
                conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_VERSIONS_SCHEMA)
            version = _read_schema_version(conn, "sessions")
            _migrate_v1_to_v2(conn)
            conn.executescript(_SCHEMA)
            if version < _SCHEMA_VERSION:
                conn.execute("DROP INDEX IF EXISTS idx_sessions_owner_updated")
                _write_schema_version(conn, "sessions", _SCHEMA_VERSION)

    @staticmethod
    def _row(row: sqlite3.Row | None) -> SessionMeta | None:
        if row is None:
            return None
        return SessionMeta(
            session_id=row["session_id"],
            owner=row["owner"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create(
        self,
        owner: str = DEFAULT_OWNER,
        title: str | None = None,
        session_id: str | None = None,
    ) -> SessionMeta:
        """新建或幂等返回已有会话元数据；需区分是否新建时请调用 `create_or_get()`。"""
        return self.create_or_get(owner, title, session_id)[0]

    @retry_readonly
    def create_or_get(
        self,
        owner: str = DEFAULT_OWNER,
        title: str | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionMeta, bool]:
        """幂等创建会话并返回 `(meta, created)`，供上层区分 201 新建与 200 命中。

        Args:
            owner: 会话归属用户标识。
            title: 可选标题；为 `None` 时使用默认标题。
            session_id: 可选会话 ID；为 `None` 时自动生成 UUID。

        Returns:
            `(SessionMeta, created)` 二元组；同 `owner` 命中已有 ID 时不覆盖原标题。

        Raises:
            ValueError: `owner` 为空、显式 `session_id` 为空、标题非法，或该
                `session_id` 已被其他用户占用。
        """
        owner_id = (owner or "").strip()
        if not owner_id:
            raise ValueError("owner 不能为空")
        if session_id is None:
            tid = str(uuid.uuid4())
        else:
            tid = session_id.strip()
            if not tid:
                raise ValueError("session_id 不能为空")
        ts = _now()
        title_text = clean_title(title) if title is not None else DEFAULT_TITLE
        meta = SessionMeta(tid, owner_id, title_text, ts, ts)
        with self._conn() as conn:
            cursor = conn.execute(
                "INSERT INTO sessions(session_id, owner, title, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING",
                (meta.session_id, meta.owner, meta.title, meta.created_at, meta.updated_at),
            )
            created = cursor.rowcount == 1
            # 同一事务内读回，避免跨事务并发读到不一致状态
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (tid,)).fetchone()
        stored = self._row(row)
        if stored is None:
            raise ValueError(f"会话创建失败：{tid}（并发删除？）")
        if stored.owner != owner_id:
            raise ValueError("该 session_id 已被其他用户占用")
        return stored, created

    def get(self, owner: str, session_id: str) -> SessionMeta | None:
        """按 `(owner, session_id)` 读取会话元数据；不存在或不归属时返回 `None`。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id=? AND owner=?", (session_id, owner)
            ).fetchone()
        return self._row(row)

    def owner_of(self, session_id: str) -> str | None:
        """反查 `session_id` 的归属用户（不带 `owner` 过滤），供访问控制裁决使用。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT owner FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        return row["owner"] if row else None

    def owners(self) -> dict[str, str]:
        """返回全表 `session_id -> owner` 映射，供列表合并 checkpoint 会话时过滤归属。"""
        with self._conn() as conn:
            rows = conn.execute("SELECT session_id, owner FROM sessions").fetchall()
        return {row["session_id"]: row["owner"] for row in rows}

    def list(self, owner: str) -> list[SessionMeta]:
        """返回指定 `owner` 的全部会话，按最近活跃时间倒序（同毫秒按 `rowid DESC` 兜底）。"""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE owner=?"
                " ORDER BY updated_at DESC, created_at DESC, rowid DESC",
                (owner,),
            ).fetchall()
        return [m for m in (self._row(r) for r in rows) if m is not None]

    @retry_readonly
    def rename(self, owner: str, session_id: str, title: str) -> SessionMeta | None:
        """修改会话标题但不刷新 `updated_at`；不存在或不归属时返回 `None`。"""
        clean = clean_title(title)
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE sessions SET title=? WHERE session_id=? AND owner=?",
                (clean, session_id, owner),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id=? AND owner=?", (session_id, owner)
            ).fetchone()
        return self._row(row)

    @retry_readonly
    def delete(self, owner: str, session_id: str) -> bool:
        """删除指定归属的会话元数据，返回是否命中并删除了记录。"""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id=? AND owner=?", (session_id, owner)
            )
            return cur.rowcount > 0

    @retry_readonly
    def touch(self, owner: str, session_id: str, question: str = "") -> SessionMeta:
        """对话入口 upsert：不存在则建行并取首问命名，已存在则刷新活跃时间。

        对新建后尚未提问的默认标题空会话（`title == DEFAULT_TITLE` 且
        `updated_at == created_at`），首次提问会自动补写标题；若该 `session_id`
        属于其他用户，保持原行不动并返回给调用方做归属裁决。

        Raises:
            ValueError: `owner` 或 `session_id` 为空。
            RuntimeError: 写入后未能读回对应元数据行。
        """
        owner_id = (owner or "").strip()
        tid = (session_id or "").strip()
        if not owner_id:
            raise ValueError("owner 不能为空")
        if not tid:
            raise ValueError("session_id 不能为空")
        ts = _now()
        asked = title_from_question(question)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, owner, title, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING",
                (tid, owner_id, asked, ts, ts),
            )
            conn.execute(
                "UPDATE sessions SET"
                " title=CASE WHEN title=? AND updated_at=created_at THEN ? ELSE title END,"
                " updated_at=?"
                " WHERE session_id=? AND owner=?",
                (DEFAULT_TITLE, asked, ts, tid, owner_id),
            )
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (tid,)).fetchone()
        meta = self._row(row)
        if meta is None:
            raise RuntimeError(f"touch 后未读到会话元数据：{tid}")
        return meta


def build_session_store() -> SessionStore:
    """构造默认文件存储实例（指向 `C.SESSION_DB`，与 SQLite checkpointer 同库）。"""
    return SessionStore(C.SESSION_DB)
