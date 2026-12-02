"""会话元数据存储：标题、归属、创建/最近活跃时间。

**为什么需要它**：会话内容（消息、证据、trace）只有一份真源——checkpoint；但
checkpoint 里没有「这轮会话叫什么」，也不能给用户重命名。所以这里只存**标题层**，
不存任何消息：删掉这张表照样能按会话 id 读历史，只是没有标题。

**为什么不建 ORM**：整张表 4 个业务字段 + 2 个时间戳，一条 `INSERT ... ON CONFLICT`
就是全部写操作。为一个表引入 SQLAlchemy 及其会话/事务语义，收益不足以抵掉
「多一套生命周期要管」的成本（参照项目是在有 PostgreSQL + 事务需求时才上的 ORM）。

**并发**：每次操作开一个短连接（SQLite 打开是微秒级），写语句在 WAL 下串行化，
不存在跨线程共享连接的问题。会话数量级是「每人几十条」，不值得做连接池。
WAL 是**库级持久属性**，只在建库时设一次；如果每次连接都设，每条读请求都要抢一次
写锁。

**排序**：`updated_at` 存到毫秒，两个会话落在同一毫秒的概率已经很低；末尾再用
rowid 兜底，同一毫秒内建的会话也不会退化成「插入顺序」（那会把最老的排最前）。
rowid 不需要显式选出来也能排序。注意：末尾这个兜底键不在索引里，EXPLAIN 会显示
`USE TEMP B-TREE FOR LAST TERM OF ORDER BY`——只对「同毫秒」的少数行做内存排序，
表规模是每人几十条，不值得为它再加一列。

**归属**：`owner` 列现在就位，但本服务没有登录体系，默认 `local`——多用户是加一列
筛选的事，不是重新建表。`X-User-Id` 头存在时按它归属（见 routes）。`owner_of()`
是**不带 owner 过滤**的反查，用于把「不存在」与「不属于你」裁决成同一个 404。

**schema 迁移**：版本记在表级 `schema_migrations(scope, version)`，**不占用库级
`PRAGMA user_version`**——那个槽位整库共享，同库的 checkpoint saver 或其它组件一旦写了
更高的值，我们的「version < N 才建表」就会跳过建表，运行期才报 `no such table`。
`CREATE TABLE IF NOT EXISTS` 的语义是「表在就什么都不做」，所以**加列仍必须写带版本号的
迁移分支**，否则老库升级后运行期才报 `no such column`。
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
    """会话元数据行；`as_dict()` 的返回形状。

    定义在存取层而不是 `api/contracts`：`as_dict()` 要给它做返回类型，而 stores 不该
    为了一个类型注解反向依赖 api。api 侧直接复用这一个定义（re-export）。
    """

    session_id: str
    title: str
    created_at: str
    updated_at: str


# 未登录部署下的默认归属；也是「演示模式」的唯一用户。
DEFAULT_OWNER = "local"
DEFAULT_TITLE = "新会话"
TITLE_MAX = 200
_TITLE_FROM_QUESTION = 24  # 首问截断长度：够看清在问什么，又不至于撑爆侧栏

# 当前 schema 版本（表级，scope='sessions'）；加列/改索引时 +1，并在 `_setup` 里补分支。
#   v1：sessions(thread_id, owner, title, created_at, updated_at)
#   v2：thread_id 改名 session_id——业务层统一用会话语汇，框架的 thread 只留在 checkpoint 边界
_SCHEMA_VERSION = 2

# 表级版本登记。库级的 `PRAGMA user_version` 让给同库的其它组件（checkpoint saver 等）：
# 一个整库共享的槽位不该承载单张表的迁移状态。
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
DROP INDEX IF EXISTS idx_sessions_owner_updated;
"""


def _now() -> str:
    """UTC ISO 毫秒级时间戳；等长且字典序即时间序，与 checkpoint 的 ts 可混着比。

    用毫秒而不是秒：侧栏排序靠 `updated_at`，同秒建的会话只能靠 rowid 兜底；毫秒把
    这种「并列」从常见情况压成罕见情况，排序语义才稳。
    """
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def title_from_question(question: str) -> str:
    """首问 → 标题：去空白、截断、加省略号；空问题退化成默认标题。"""
    text = " ".join((question or "").split())
    if not text:
        return DEFAULT_TITLE
    if len(text) <= _TITLE_FROM_QUESTION:
        return text
    return text[:_TITLE_FROM_QUESTION] + "…"


def clean_title(title: str | None) -> str:
    """校验用户给的标题：去首尾空白、拒绝空串、限长。

    Raises:
        ValueError: 标题为空或超长时抛出，由路由转成 400。
    """
    text = (title or "").strip()
    if not text:
        raise ValueError("标题不能为空")
    if len(text) > TITLE_MAX:
        raise ValueError(f"标题超长（上限 {TITLE_MAX} 字符）")
    return text


@dataclass(frozen=True)
class SessionMeta:
    """一条会话的元数据（不含消息）。"""

    session_id: str
    owner: str
    title: str
    created_at: str
    updated_at: str

    def as_dict(self) -> SessionMetaResponse:
        """给路由用的平铺字典，键名与前端侧栏一致。"""
        return {
            "session_id": self.session_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """取表的列名集合；迁移前用它判断「老列还在不在」，而不是只信版本号。"""
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """`sessions.thread_id` 改名 `session_id`；SQLite 3.25+ 支持 RENAME COLUMN，原行数据保留。"""
    if "thread_id" in _columns(conn, "sessions"):
        conn.execute("ALTER TABLE sessions RENAME COLUMN thread_id TO session_id")


def _read_schema_version(conn: sqlite3.Connection, scope: str) -> int:
    """读某张表登记的版本；没有登记视为 0（新库或表级版本表刚启用）。"""
    row = conn.execute("SELECT version FROM schema_migrations WHERE scope=?", (scope,)).fetchone()
    return int(row["version"]) if row else 0


def _write_schema_version(conn: sqlite3.Connection, scope: str, version: int) -> None:
    """登记/更新某张表的目标版本；幂等。"""
    conn.execute(
        "INSERT INTO schema_migrations(scope, version) VALUES(?, ?)"
        " ON CONFLICT(scope) DO UPDATE SET version=excluded.version",
        (scope, version),
    )


_READONLY_MESSAGE = "attempt to write a readonly database"
_WRITE_RETRY_ATTEMPTS = 2
_WRITE_RETRY_DELAY_S = 0.02


def retry_readonly[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """只对「瞬时只读」的 SQLite 写错误整段重放一次，其余错误原样抛出。

    **为什么会有这个错误**：`_conn()` 每次操作都新开连接、用完即关；最后一个关闭的连接
    会 checkpoint 并删掉 `-wal`，此刻另一条连接正在写，就会拿到
    `attempt to write a readonly database`（Windows 上尤其明显）。
    压力实测（16 线程 × 48 次 × 60 轮）约 4.6 万次操作出现 1 次。

    **为什么可以整段重放**：这个错误要么发生在 `_conn()` 的 `yield` 内、要么发生在其
    commit 时，两条路径都会先 rollback，写入没有落盘；被装饰的方法又都是幂等的
    upsert / 单条 UPDATE，重放不会产生重复行。

    **为什么只认这一条消息**：`OperationalError` 还覆盖约束冲突、列名写错这类确定性错误，
    重放它们只是把同一个异常再抛一次，顺手把日志刷成两遍。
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
    """SQLite 存储的公共底座：内存库长连接、文件库短连接，建表交给子类。

    `:memory:` 的库随连接消失，所以内存模式必须持有一条长连接并用锁串行化；
    文件模式每次操作开一个短连接（SQLite 打开是微秒级），写语句在 WAL 下串行化，
    不存在跨线程共享连接的问题。会话数量级是「每人几十条」，不值得做连接池。
    WAL 是**库级持久属性**，只在建库时设一次；如果每次连接都设，每条读请求都要
    抢一次写锁。
    """

    path: str
    _mem: sqlite3.Connection | None
    _mem_lock: threading.Lock

    def __init__(self, path: str | Path) -> None:
        """记录路径并准备好内存连接；不建表，建表是子类 `_setup` 的职责。"""
        self.path = str(path)
        self._mem_lock = threading.Lock()
        self._mem: sqlite3.Connection | None = None
        if self.path == ":memory:":
            self._mem = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem.row_factory = sqlite3.Row

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """文件模式：短连接 + 自动提交；内存模式：长连接 + 互斥锁。"""
        if self._mem is not None:
            with self._mem_lock:
                try:
                    yield self._mem
                    self._mem.commit()
                except Exception:
                    self._mem.rollback()
                    raise
            return
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


class SessionStore(SqliteStoreBase):
    """SQLite 上的会话元数据表；所有方法同步（单行读写，调用方在路由里直接调）。

    方法分三组：写（`create` / `rename` / `touch` / `delete`）、读（`get` / `list`）、
    归属裁决（`owner_of`，路由用它区分「不存在」与「不属于你」）。
    """

    def __init__(self, path: str | Path) -> None:
        """建表（幂等）；路径可传 `:memory:` 供测试用纯内存库。"""
        super().__init__(path)
        self._setup()

    def _setup(self) -> None:
        """按表级版本迁移 schema；库级 `user_version` 不参与，留给同库的其它组件。

        三步都是幂等的，可以在任何残局上重跑：

        1. 建版本表并读版本（没有行视为 0）；
        2. 老列改名（`thread_id` → `session_id`，按列探测而非版本判断）；
        3. 无条件建表/索引（全是 `IF NOT EXISTS`）——版本行丢了、表被人工删了也能自愈。

        老列必须先改名再建索引：`_SCHEMA` 的索引引用 `session_id`，v1 表上直接建会失败。
        """
        with self._conn() as conn:
            if self._mem is None:
                # 库级持久属性：设一次，之后所有连接都还是 WAL
                conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_VERSIONS_SCHEMA)
            version = _read_schema_version(conn, "sessions")
            _migrate_v1_to_v2(conn)
            conn.executescript(_SCHEMA)
            if version < _SCHEMA_VERSION:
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
        """只关心「这一行长什么样」的旧调用；是否真的插入请看 `create_or_get`。

        保留这个签名是因为大量调用点（测试、rename 补建）只想要行本身；HTTP 层需要
        区分「首次创建」与「幂等命中」，走下面那个返回二元组的方法。
        """
        return self.create_or_get(owner, title, session_id)[0]

    @retry_readonly
    def create_or_get(
        self,
        owner: str = DEFAULT_OWNER,
        title: str | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionMeta, bool]:
        """新建会话；返回 `(行, 本次是否真的插入)`，供路由区分 201 与 200。

        幂等：同一 owner 重复传同一个 `session_id` 时返回**已存在那一行**，标题不被
        覆盖——前端重复点「新建」不该产生第二条，也不该改掉用户起的名字。

        Raises:
            ValueError: 标题为空/超长，或该 `session_id` 已被别的 owner 占用。
                路由把 ValueError 统一转成 400；后者不给「建成功却查不到」的幽灵行。
        """
        tid = session_id or str(uuid.uuid4())
        ts = _now()
        title_text = clean_title(title) if title is not None else DEFAULT_TITLE
        meta = SessionMeta(tid, owner, title_text, ts, ts)
        with self._conn() as conn:
            cursor = conn.execute(
                "INSERT INTO sessions(session_id, owner, title, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING",
                (meta.session_id, meta.owner, meta.title, meta.created_at, meta.updated_at),
            )
            # rowcount 是「这次真的插了几行」：DO NOTHING 命中时是 0，幂等命中据此判 200。
            # 不能用「插入前先查一次」代替：两次操作之间的窗口里别人可能刚插进去。
            created = cursor.rowcount == 1
            # 同一事务内读回：跨事务读会读到「以为插进去了、其实被别人的行挡住」的状态
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (tid,)).fetchone()
        stored = self._row(row)
        if stored is None:
            raise ValueError(f"会话创建失败：{tid}（并发删除？）")
        if stored.owner != owner:
            raise ValueError("该 session_id 已被其他用户占用")
        return stored, created

    def get(self, owner: str, session_id: str) -> SessionMeta | None:
        """按 (owner, session_id) 取元数据；不属于该 owner 视为不存在。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id=? AND owner=?", (session_id, owner)
            ).fetchone()
        return self._row(row)

    def owner_of(self, session_id: str) -> str | None:
        """该 session_id 的归属（不带 owner 过滤）；不存在返回 None。

        只给归属裁决用：路由先 `get(owner, tid)`，为空再问一句「有没有人占着」——
        占着就一律按不存在处理，否则 checkpoint 里没有 owner 的记录会被越权读/删。
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT owner FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        return row["owner"] if row else None

    def owners(self) -> dict[str, str]:
        """全部会话的 `session_id → owner` 映射（只给列表裁决用）。

        列表要把 checkpoint 里的会话并进来，但投影里没有归属；少了这份映射，
        别人的会话会被当成「无主的老会话」混进我的列表（标题与最后问题都看得见）。
        表规模是「每人几十条」，一次全量取映射比按会话逐个查便宜得多。
        """
        with self._conn() as conn:
            rows = conn.execute("SELECT session_id, owner FROM sessions").fetchall()
        return {row["session_id"]: row["owner"] for row in rows}

    def list(self, owner: str) -> list[SessionMeta]:
        """该 owner 的全部会话，最近活跃在前。

        末尾的 `rowid DESC` 是兜底排序键：`updated_at` 到毫秒，极少数同毫秒会话靠它
        才不会退化成「插入顺序」（那会把最老的排最前）。
        """
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE owner=?"
                " ORDER BY updated_at DESC, created_at DESC, rowid DESC",
                (owner,),
            ).fetchall()
        return [m for m in (self._row(r) for r in rows) if m is not None]

    @retry_readonly
    def rename(self, owner: str, session_id: str, title: str) -> SessionMeta | None:
        """改标题；只动 title，**不刷新 `updated_at`**（改名不是一次「活跃」）。

        Returns:
            SessionMeta | None：更新后的元数据，或 None（不存在/不属于该 owner）。
        """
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
        """删元数据，返回是否删到了行（用于区分 404 与 204）。"""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id=? AND owner=?", (session_id, owner)
            )
            return cur.rowcount > 0

    @retry_readonly
    def touch(self, owner: str, session_id: str, question: str = "") -> SessionMeta:
        """对话入口调用：没有就建（标题取首问），有就只刷新活跃时间。

        **为什么在对话里 upsert**：前端可以先发消息、后建会话（旧流程就是客户端
        自己生成 UUID 直接发 `/api/chat`）。没有这一步，侧栏会永远空着。

        **例外：从没活跃过的空会话，第一问给它起名**。`POST /api/sessions` 建出来的是
        `新会话`，若严格「不覆盖标题」，点「新建会话」再提问的用户会永远看到「新会话」。
        判据是 `updated_at == created_at`（建完没有任何活动），所以已有对话的会话、
        被手动改过名的会话都不受影响。

        实现是「INSERT DO NOTHING + 条件 UPDATE + 同事务读回」：先 SELECT 再 INSERT
        的话，`POST /api/sessions` 与同一会话的首问并发时会双双读空、后写的那条
        撞 UNIQUE 约束。别人的会话一行都不动，原样返回给路由去做 404 裁决。
        """
        ts = _now()
        asked = title_from_question(question)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, owner, title, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING",
                (session_id, owner, asked, ts, ts),
            )
            conn.execute(
                "UPDATE sessions SET"
                " title=CASE WHEN title=? AND updated_at=created_at THEN ? ELSE title END,"
                " updated_at=?"
                " WHERE session_id=? AND owner=?",
                (DEFAULT_TITLE, asked, ts, session_id, owner),
            )
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        meta = self._row(row)
        if meta is None:
            raise RuntimeError(f"touch 后未读到会话元数据：{session_id}")
        return meta


def build_session_store() -> SessionStore:
    """服务层默认存储：`data/sessions.db`（与 sqlite checkpointer 同一个运行时文件）。

    工厂函数独立出来，测试才能把它换成临时路径/内存库，而不必污染仓库里的 data/。
    """
    return SessionStore(C.SESSION_DB)
