"""SQLite 存取底座：连接事务管理、WAL 瞬时只读重试、表列探测与 UTC 时间戳。"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path

_READONLY_MESSAGE = "attempt to write a readonly database"
_WRITE_RETRY_ATTEMPTS = 2
_WRITE_RETRY_DELAY_S = 0.02


def utc_now() -> str:
    """生成 UTC ISO 毫秒级时间戳，字典序与时间序一致，可与 checkpoint 时间戳直接比较。"""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """查询指定表的列名集合，用于幂等迁移探测。"""
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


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
