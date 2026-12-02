"""运行记录存储：每次问答一行，先插入、再原地更新成终态。

**为什么要分两次写**：`start` 帧把 `run_id` 交给了客户端，客户端随时可以拿它来查。
如果行要等到 `done` 才插入，那么整段流式期间（本项目单轮约十几秒）按 `run_id` 查
必然查不到，契约名存实亡；进程中途被杀更会连一行都没有。所以 `ChatService` 在发
`start` **之前**插入一行 `status="running"` 的占位记录，终态时用 upsert 覆盖它。
占位行只写「谁、哪轮、哪个模型」，不写还没发生的东西（route / trace / 延迟）。

**为什么不从 checkpoint 派生**：会话内容（消息、证据、trace）的真源是 checkpoint，
但 checkpoint 是按超步保存的状态快照，要回答「哪些问题是 citation_invalid」「平均延迟
多少」必须把全部快照反序列化一遍；而且 `AgentState.trace` 是按轮覆盖的，历史轮次
只能翻旧快照。这里只存**每轮一行的摘要**并把 trace 整体落成 JSON，让跨会话统计
一条 SQL 就能完成，而不触碰 checkpoint 的单一真源地位。

**为什么不记 schema 版本**：本表只有 `CREATE TABLE IF NOT EXISTS`，没有迁移需求。
库级 `PRAGMA user_version` 不属于本项目（`sessions` 用表级 `schema_migrations`，那个
槽位留给同库的 checkpoint saver 等组件）。将来本表要加列时，在同一张版本表里登记
`scope='runs'` 即可。

**连接策略与 `SessionStore` 相同**：同一张 SQLite 文件（`data/sessions.db`），文件模式
每次操作开一个短连接，内存模式持一条长连接供测试使用。

**token 两列暂为预留**：当前不采集模型 usage，`input_tokens` / `output_tokens` 恒为
NULL；接统计时由 `record_from_state` 从 `state.meta` 读取填入，不需要改表。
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
from src.tools.contracts import ToolTrace

logger = logging.getLogger(__name__)

# 库里的 status 比 `Status` 多三个瞬态/旁路值：`running`（已发 start、还没收尾）、
# `cancelled`（用户点了停止）与 `interrupted`（连接断了，不是用户主动停）。都不往
# `Status` 里塞，是因为 `Status` 同时约束 ChatResponse 与 finalize 的分支，加上去会让
# 「终态」这个语义失效；统计时也不该把「用户不看了」和「连接异常」混成同一个比例。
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
    """UTC ISO 毫秒级时间戳；与 `sessions.updated_at` 同口径，可直接比较。"""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class RunRecord:
    """一次问答的运行摘要；`trace` 是本轮完整观测记录。"""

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
    # 预留：当前不采集模型 usage，两列恒为 None；接统计时由 record_from_state 填入，
    # 不需要改表。
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


def record_from_state(
    state: AgentState, *, run_id: str, session_id: str, latency_ms: int
) -> RunRecord:
    """从终态投影一行运行记录。

    `tool_calls` 按 trace 中 `rag_search` 的条数统计（成功与失败都算），而不是读
    `tool_call_budget`——后者是轮级临时配置，不进 state。
    """
    trace = list(state.get("trace") or [])
    meta = dict(state.get("meta") or {})
    error = next(
        (
            str(item.get("error"))
            for item in trace
            if item.get("node") == "rag_search" and item.get("ok") is False
        ),
        None,
    )
    return RunRecord(
        run_id=run_id,
        session_id=session_id,
        turn=int(state.get("turn") or 0),
        status=state.get("status") or "generate_error",
        route=str(state.get("route") or ""),
        model=(str(meta["model"]) if meta.get("model") else None),
        channel_id=(str(meta["channel_id"]) if meta.get("channel_id") else None),
        prompt_sha=(str(meta["prompt_sha"]) if meta.get("prompt_sha") else None),
        latency_ms=latency_ms,
        tool_calls=sum(1 for item in trace if item.get("node") == "rag_search"),
        trace=trace,
        created_at=_now(),
        error=error,
    )


def record_started(
    *, run_id: str, session_id: str, model: str | None, channel_id: str | None
) -> RunRecord:
    """`start` 帧发出前的占位行：只写已经确定的事实。

    `turn` / `route` / `trace` / 延迟此刻都不存在，一律给空值，宁可是零也不猜——
    这些字段由终态的 upsert 覆盖。`trace` 落库时写成 `{}`（而不是 `[]`），读回时
    再统一成空列表，这样「还没产生」与「跑过但没调工具」在库里可区分。
    `model` 用 `start` 帧里那个标签，两处同源，
    出问题时能直接对比「客户端看到的模型」与「记录里的模型」。
    """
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
    """图执行中途抛异常、没有终态时的运行记录。

    终态取 `generate_error`：与 `finalize` 对「没有产出答案」的判定一致，这样统计
    「失败率」时不必再合并两种口径。`turn` / `route` 此刻不可知，置空而不猜；
    `model` / `channel_id` 由调用方带上——占位行里已经有值，这里传 None 会把它们抹掉。

    `run_id` 必填、不给默认值：这条记录要能和客户端在 `start` 帧里看到的 `run_id`
    对上，若调用方漏传而这里悄悄生成一个新的，数据库里就多出一条谁也没见过的运行，
    「按 run_id 反查」直接失效。宁可让调用点报错，也不要在库里留孤行。
    """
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
    """用户取消的运行记录：状态单独记 `cancelled`，不并进 `generate_error`。

    并进去会把「系统失败」和「用户不看了」算成同一个失败率，而后者恰恰说明系统是好的
    （能及时停下）。`error` 留 `Cancelled` 便于按原因过滤；已产出的 token 不进记录——
    半截答案不是这一轮的结论，真要看内容去 checkpoint。
    """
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
    """连接中断的运行记录：单记 `interrupted`，与用户主动停止分开。

    两者都「没有终态」，但含义不同：`cancelled` 说明系统按用户意愿及时停下（是好事），
    `interrupted` 说明连接层先断了——关页面、代理超时或网络抖动，可能掩盖真实故障。
    混成一个值，失败率和「用户主动停止率」都会失真。
    """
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
    """落库用的 trace 文本。

    占位行（`running`）写 `{}` 而不是 `[]`：`[]` 表示「跑过了但没有工具调用」，
    `{}` 表示「这轮还没产生 trace」。两者在观测上含义不同，读回时统一成空列表。
    """
    if record.status == "running":
        return "{}"
    return json.dumps(record.trace, ensure_ascii=False)


class RunStore(SqliteStoreBase):
    """SQLite 上的 `runs` 表；方法全部同步（单行读写，调用方在服务层直接调）。"""

    def __init__(self, path: str | Path) -> None:
        """建表（幂等）；路径可传 `:memory:` 供测试用纯内存库。"""
        super().__init__(path)
        self._setup()

    def _setup(self) -> None:
        """建表与索引；幂等，不碰任何版本槽位（原因见模块说明）。

        开发期曾有库用 `thread_id` 建过 `runs` 表：若老列还在就改名，和 `sessions` 的
        v2 迁移保持同一套列名。
        """
        with self._conn() as conn:
            if self._mem is None:
                # WAL 是库级持久属性，重复设置无害；这里设一次是为了首次单独建库的场景
                conn.execute("PRAGMA journal_mode=WAL")
            # 先改名再建索引：_SCHEMA 里的索引引用 session_id，老列还在时建索引会失败
            if "thread_id" in _columns(conn, "runs"):
                conn.execute("ALTER TABLE runs RENAME COLUMN thread_id TO session_id")
            conn.executescript(_SCHEMA)

    @staticmethod
    def _row(row: sqlite3.Row) -> RunRecord | None:
        """行 → 记录；`trace_json` 损坏的行记日志后跳过。

        运行记录是观测数据，一行坏 JSON（手工改库、写入中途断电）不该让整个会话的
        历史查询抛 `JSONDecodeError`——那会连带把同一页里完好的行也一起废掉。跳过时
        必须留下 `run_id`，否则「少了一条」无从追查。

        `{}` 是占位行（`running`）的标记，读回成空列表；数组才是真实 trace。
        """
        try:
            raw = json.loads(row["trace_json"])
        except json.JSONDecodeError:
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
        """写入或覆盖一行（`run_id` 唯一）。

        upsert 而不是「重复即忽略」：占位行先占了主键，终态必须能改写它。
        INSERT OR IGNORE 会让终态写不进去，库里永远留着 `running`。
        """
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO runs(run_id, session_id, turn, status, route, model, channel_id,"
                " prompt_sha, latency_ms, tool_calls, input_tokens, output_tokens, error,"
                " trace_json, created_at)"
                " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(run_id) DO UPDATE SET"
                " session_id=excluded.session_id, turn=excluded.turn, status=excluded.status,"
                " route=excluded.route, model=excluded.model, channel_id=excluded.channel_id,"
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
        """把残留的 `running` 行标成 `interrupted`，返回处理行数。

        只有进程被杀、机器重启这类「没有机会收尾」的情况会留下 `running`。启动时调用
        一次即可，前提是**单进程部署**：多 worker 时某个 worker 启动会把别的 worker
        正在跑的行一起标死。真要多进程就得改成按进程记心跳，而不是这里一刀切。

        不用 `generate_error`：那是「模型/图没产出答案」的语义，把「进程没了」混进去
        会让失败率虚高。也不是 `cancelled`——没有用户参与。`error` 记 `ProcessKilled`，
        与连接断开的 `ClientDisconnected` 区分开。不改 `created_at`：它标记的是这轮
        开始的时间，改动会让按时间排序失真。
        """
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE runs SET status='interrupted', error='ProcessKilled' WHERE status='running'"
            )
            return cur.rowcount

    def list_by_session(self, session_id: str, limit: int | None = None) -> list[RunRecord]:
        """某会话的运行记录，最近在前；`limit` 只截断返回。"""
        sql = "SELECT * FROM runs WHERE session_id=? ORDER BY created_at DESC, rowid DESC"
        params: tuple[object, ...] = (session_id,)
        if limit is not None:
            if limit < 1:
                raise ValueError("limit 必须大于 0，或显式传 None")
            sql += " LIMIT ?"
            params = (session_id, limit)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [record for record in (self._row(r) for r in rows) if record is not None]

    def count_by_status(self) -> dict[str, int]:
        """按终态计数；给健康面板与「失败率」统计用，一条聚合 SQL 完成。"""
        with self._conn() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM runs GROUP BY status").fetchall()
        return {row["status"]: int(row["n"]) for row in rows}

    @retry_readonly
    def delete_session(self, session_id: str) -> int:
        """删除某会话的全部运行记录，返回删掉的行数。"""
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM runs WHERE session_id=?", (session_id,))
            return cur.rowcount


def build_run_store() -> RunStore:
    """服务层默认存储：与 `sessions` 表、checkpoint 共用 `data/sessions.db`。"""
    return RunStore(C.SESSION_DB)
