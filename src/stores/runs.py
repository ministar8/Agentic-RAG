"""运行记录存储：按问答轮次记录状态、耗时、工具调用数与 trace 摘要。

每轮执行分两阶段写入同一 `run_id`：
1. 发送 `start` 帧前插入 `status="running"` 占位行（`trace_json="{}"`）；
2. 终态或异常/取消/断连时通过 upsert 原地更新为最终状态（`trace_json` 落 JSON 数组）。

与 `SessionStore` 及 SQLite checkpointer 共用 `data/sessions.db`，不触碰库级
`PRAGMA user_version`；`input_tokens` / `output_tokens` 为预留列，当前恒为 `None`。
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from src.agents.schemas import AgentState, Status
from src.infra import settings as C
from src.stores.sessions import SqliteStoreBase, _columns, retry_readonly
from src.tools.contracts import POLICY_TOOL_NAMES, ToolTrace

logger = logging.getLogger(__name__)

# 在 Agent 终态 `Status` 基础上补充运行期与中断态，不污染 `AgentState.status` 契约。
RunStatus = Status | Literal["running", "cancelled", "interrupted"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    turn          INTEGER NOT NULL,
    status        TEXT NOT NULL,
    route         TEXT NOT NULL,
    model         TEXT,
    channel_id    TEXT,
    prompt_sha    TEXT,
    latency_ms    INTEGER NOT NULL,
    tool_calls    INTEGER NOT NULL,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    error         TEXT,
    trace_json    TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_session
    ON runs(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_status
    ON runs(status, created_at);
"""


def _now() -> str:
    """生成 UTC ISO 毫秒级时间戳，与 `sessions.updated_at` 口径一致。"""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class RunRecord:
    """单轮问答的运行摘要；`trace` 为该轮完整观测记录。"""

    run_id: str
    session_id: str
    turn: int
    status: RunStatus
    route: str
    model: str | None
    channel_id: str | None
    prompt_sha: str | None
    latency_ms: int
    tool_calls: int
    trace: list[ToolTrace]
    created_at: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


def _state_error(status: Status, trace: list[ToolTrace]) -> str | None:
    """按终态派生错误类型，与 `src.agents.response._response_errors` 保持同口径。"""
    if status == "citation_invalid":
        return "CitationOutOfRange"
    if status == "generate_error":
        return "EmptyAnswer"
    if status == "retrieval_error":
        return next(
            (
                str(item.get("error") or "ToolError")
                for item in trace
                if item.get("node") in POLICY_TOOL_NAMES and item.get("ok") is False
            ),
            "RetrievalError",
        )
    return None


def record_from_state(
    state: AgentState, *, run_id: str, session_id: str, latency_ms: int
) -> RunRecord:
    """从 `AgentState` 终态投影运行记录；`tool_calls` 统计本轮全部政策工具调用。"""
    trace = list(state.get("trace") or [])
    meta = dict(state.get("meta") or {})
    status: Status = state.get("status") or "generate_error"
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        turn=int(state.get("turn") or 0),
        status=status,
        route=str(state.get("route") or ""),
        model=(str(meta["model"]) if meta.get("model") else None),
        channel_id=(str(meta["channel_id"]) if meta.get("channel_id") else None),
        prompt_sha=(str(meta["prompt_sha"]) if meta.get("prompt_sha") else None),
        latency_ms=latency_ms,
        tool_calls=sum(1 for item in trace if item.get("node") in POLICY_TOOL_NAMES),
        trace=trace,
        created_at=_now(),
        error=_state_error(status, trace),
    )


def record_started(
    *, run_id: str, session_id: str, model: str | None, channel_id: str | None
) -> RunRecord:
    """构造 `start` 帧发出前的 `running` 占位记录（待终态 upsert 覆盖）。"""
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        turn=0,
        status="running",
        route="",
        model=model,
        channel_id=channel_id,
        prompt_sha=None,
        latency_ms=0,
        tool_calls=0,
        trace=[],
        created_at=_now(),
    )


def record_from_failure(
    *,
    run_id: str,
    session_id: str,
    latency_ms: int,
    error: str,
    model: str | None = None,
    channel_id: str | None = None,
) -> RunRecord:
    """构造图执行抛异常且无终态时的运行记录（终态记为 `generate_error`）。"""
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        turn=0,
        status="generate_error",
        route="",
        model=model,
        channel_id=channel_id,
        prompt_sha=None,
        latency_ms=latency_ms,
        tool_calls=0,
        trace=[],
        created_at=_now(),
        error=error,
    )


def record_cancelled(
    *,
    run_id: str,
    session_id: str,
    latency_ms: int,
    model: str | None = None,
    channel_id: str | None = None,
) -> RunRecord:
    """构造用户主动取消的运行记录（独立记 `cancelled`，不计入模型失败率）。"""
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        turn=0,
        status="cancelled",
        route="",
        model=model,
        channel_id=channel_id,
        prompt_sha=None,
        latency_ms=latency_ms,
        tool_calls=0,
        trace=[],
        created_at=_now(),
        error="Cancelled",
    )


def record_interrupted(
    *,
    run_id: str,
    session_id: str,
    latency_ms: int,
    model: str | None = None,
    channel_id: str | None = None,
) -> RunRecord:
    """构造客户端断连导致的运行中断记录（记 `interrupted` / `ClientDisconnected`）。"""
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        turn=0,
        status="interrupted",
        route="",
        model=model,
        channel_id=channel_id,
        prompt_sha=None,
        latency_ms=latency_ms,
        tool_calls=0,
        trace=[],
        created_at=_now(),
        error="ClientDisconnected",
    )


def _trace_payload(record: RunRecord) -> str:
    """序列化落库 `trace_json`：`running` 占位行记 `{}` 以区分无工具调用的 `[]`。"""
    if record.status == "running":
        return "{}"
    return json.dumps(record.trace, ensure_ascii=False)


class RunStore(SqliteStoreBase):
    """SQLite `runs` 表存储；方法全部同步，异步服务层经 `run_db` 调用。"""

    def __init__(self, path: str | Path) -> None:
        """初始化连接并幂等建表；传 `:memory:` 可使用纯内存库。"""
        super().__init__(path)
        self._setup()

    @retry_readonly
    def _setup(self) -> None:
        """幂等建表与索引；迁移旧列 `thread_id` 并清理遗留重复索引 `idx_runs_thread`。"""
        with self._conn() as conn:
            if self._mem is None:
                conn.execute("PRAGMA journal_mode=WAL")
            if "thread_id" in _columns(conn, "runs"):
                conn.execute("ALTER TABLE runs RENAME COLUMN thread_id TO session_id")
            conn.execute("DROP INDEX IF EXISTS idx_runs_thread")
            conn.executescript(_SCHEMA)

    @staticmethod
    def _row(row: sqlite3.Row) -> RunRecord | None:
        """将数据库行还原为 `RunRecord`；`trace_json` 损坏或类型异常时记录告警并跳过。"""
        try:
            raw = json.loads(row["trace_json"])
        except (json.JSONDecodeError, TypeError):
            logger.warning("runs.trace_json 损坏，已跳过 run_id=%s", row["run_id"])
            return None
        if raw == {}:
            trace: list[ToolTrace] = []
        elif isinstance(raw, list):
            trace = cast("list[ToolTrace]", raw)
        else:
            logger.warning(
                "runs.trace_json 类型异常（期望 [] 或 {}），已跳过 run_id=%s", row["run_id"]
            )
            return None
        return RunRecord(
            run_id=row["run_id"],
            session_id=row["session_id"],
            turn=row["turn"],
            status=cast(RunStatus, row["status"]),
            route=row["route"],
            model=row["model"],
            channel_id=row["channel_id"],
            prompt_sha=row["prompt_sha"],
            latency_ms=row["latency_ms"],
            tool_calls=row["tool_calls"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            error=row["error"],
            trace=trace,
            created_at=row["created_at"],
        )

    @retry_readonly
    def add(self, record: RunRecord) -> None:
        """按 `run_id` 幂等插入或覆盖运行记录。

        终态覆盖时若 `model` / `channel_id` 为 `None`，通过 `COALESCE` 保留占位行中
        已记录的值，避免 `StubChat` 或空查询覆盖掉请求级模型信息。
        """
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO runs(run_id, session_id, turn, status, route, model, channel_id,"
                " prompt_sha, latency_ms, tool_calls, input_tokens, output_tokens, error,"
                " trace_json, created_at)"
                " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(run_id) DO UPDATE SET"
                " session_id=excluded.session_id, turn=excluded.turn, status=excluded.status,"
                " route=excluded.route,"
                " model=COALESCE(excluded.model, runs.model),"
                " channel_id=COALESCE(excluded.channel_id, runs.channel_id),"
                " prompt_sha=excluded.prompt_sha, latency_ms=excluded.latency_ms,"
                " tool_calls=excluded.tool_calls, input_tokens=excluded.input_tokens,"
                " output_tokens=excluded.output_tokens, error=excluded.error,"
                " trace_json=excluded.trace_json",
                (
                    record.run_id,
                    record.session_id,
                    record.turn,
                    record.status,
                    record.route,
                    record.model,
                    record.channel_id,
                    record.prompt_sha,
                    record.latency_ms,
                    record.tool_calls,
                    record.input_tokens,
                    record.output_tokens,
                    record.error,
                    _trace_payload(record),
                    record.created_at,
                ),
            )

    @retry_readonly
    def mark_stale_running(self) -> int:
        """单进程启动时将残留的 `running` 行收敛为 `interrupted` / `ProcessKilled`。"""
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE runs SET status='interrupted', error='ProcessKilled' WHERE status='running'"
            )
            return cur.rowcount

    def list_by_session(self, session_id: str, limit: int | None = None) -> list[RunRecord]:
        """按时间倒序查询指定会话的运行记录。

        Raises:
            ValueError: `limit` 非正整数（含 `bool`）。
        """
        sql = "SELECT * FROM runs WHERE session_id=? ORDER BY created_at DESC, rowid DESC"
        params: tuple[object, ...] = (session_id,)
        if limit is not None:
            if isinstance(limit, bool) or limit < 1:
                raise ValueError("limit 必须大于 0，或显式传 None")
            sql += " LIMIT ?"
            params = (session_id, limit)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [record for record in (self._row(r) for r in rows) if record is not None]

    def count_by_status(self) -> dict[str, int]:
        """按运行状态分组聚合计数。"""
        with self._conn() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM runs GROUP BY status").fetchall()
        return {row["status"]: int(row["n"]) for row in rows}

    @retry_readonly
    def delete_session(self, session_id: str) -> int:
        """删除指定会话的全部运行记录，返回删除行数。"""
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM runs WHERE session_id=?", (session_id,))
            return cur.rowcount


def build_run_store() -> RunStore:
    """构造默认文件存储实例（指向 `C.SESSION_DB`，与 `sessions` 表同库）。"""
    return RunStore(C.SESSION_DB)
