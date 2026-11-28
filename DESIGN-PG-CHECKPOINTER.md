# 短期记忆迁移 PostgreSQL · 设计方案

> 状态：**设计稿，未实施**。基于 `langgraph-checkpoint-postgres 3.2.1` 的 migration 原文核实，
> 非记忆转述。实施前请先读本文第二节的「不能手建表」理由。
>
> 关联：`ARCHITECTURE-AGENT.md` §11（同步 IO 残留）、`src/infra/checkpointer.py`、
> `src/memory/sessions.py`、`src/service/store.py`。

---

## 1. 结论与边界

三件事先定死：

1. **表结构不能自己设计**。LangGraph 的 saver 是固定契约：`checkpoints` / `checkpoint_blobs` /
   `checkpoint_writes` / `checkpoint_migrations` 四张表，字段名、主键、JSONB 布局都被 `SELECT_SQL`
   硬编码。任何"精简成一张会话表"的想法都会让 saver 直接跑不起来。
2. **`sessions` 表是本项目自己的**，与 saver 无关，可以自由设计。它与 checkpoint 是两层真源，
   同库只是省运维，**不等于能共享事务**（见 §6.2）。
3. **必须调 `setup()`**，不要手写 DDL。migration 有 10 条，手建必然漏列（见 §4）。

迁移后得到的能力：会话状态在进程外，多 worker 可用；异步图不再为每一步落盘占线程；
删会话有 `adelete_thread`；可用 `aprune` 做按 thread 的历史裁剪。

代价：`messages` 仍然只累积不裁剪，PG 只是把「存哪里」换了，**没有解决上下文膨胀**（见 §5）。

---

## 2. 官方四表（原文核实）

来源：`langgraph/checkpoint/postgres/base.py` 的 `MIGRATIONS` 列表，版本 3.2.1。

### 2.1 `checkpoint_migrations`

```sql
CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v INTEGER PRIMARY KEY
);
```

只存已执行的 migration 版本号，一行一个版本（当前 0–9）。**这是不能绕过 `setup()` 的直接原因**：
手建表不会写这张表，下次 `setup()` 会认为版本是 -1，从头再跑一遍带 `CONCURRENTLY` 的建索引语句。

### 2.2 `checkpoints`

```sql
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id            TEXT NOT NULL,
    checkpoint_ns        TEXT NOT NULL DEFAULT '',
    checkpoint_id        TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type                 TEXT,
    checkpoint           JSONB NOT NULL,
    metadata             JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
```

| 列 | 含义 | 本项目的实际取值 |
|---|---|---|
| `thread_id` | 会话 id | 前端 UUID（`_check_uuid` 归一成小写） |
| `checkpoint_ns` | 命名空间，子图隔离用 | `''` 是外层图；`create_agent` 子图的 step 落在 `tools:<id>` 之类的非空 ns |
| `checkpoint_id` | 单步快照 id，uuid6 时间有序 | 每完成一个 super-step 一条 |
| `parent_checkpoint_id` | 上一步 | 形成链，可回溯 |
| `type` | 序列化格式 | msgpack |
| `checkpoint` | **元数据**，不是消息本体 | 含 `channel_versions` / `versions_seen` / `ts` |
| `metadata` | 步级信息 | `source`（loop/input）、`step`、`writes` |

**最容易被误解的一点**：`checkpoint` 这个 JSONB 里**没有 messages 内容**，只有「哪个 channel
在哪个 version」的指针。消息本体在 `checkpoint_blobs`。

### 2.3 `checkpoint_blobs`

```sql
CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id     TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel       TEXT NOT NULL,
    version       TEXT NOT NULL,
    type          TEXT NOT NULL,
    blob          BYTEA,          -- migration v5 起可为 NULL
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);
```

这是**真正的数据表**。本项目 `AgentState` 的每个字段就是一个 channel：

| channel | 内容 | 增长特征 |
|---|---|---|
| `messages` | 全部轮次的消息序列（Human/AI/Tool） | **线性累积，最大的一块** |
| `question` / `turn` / `route` / `route_reason` | 本轮标量 | 覆盖写，每步新 version |
| `answer` / `status` / `last_pack` / `trace` / `meta` / `history` | 本轮产物 | 覆盖写 |
| `__start__` / `branch:to:*` | 框架内部 channel | 少量 |

主键是 `(thread_id, checkpoint_ns, channel, version)`，**同一个值变了就写一个新 version 行**，
不覆盖旧行。所以 10 轮会话里 `messages` 会有 10+ 个 version，每个都比上一个大一圈。

### 2.4 `checkpoint_writes`

```sql
CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id     TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    idx           INTEGER NOT NULL,
    channel       TEXT NOT NULL,
    type          TEXT,
    blob          BYTEA NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
```

记录「某一步里某个 task 往某个 channel 写了什么」，用于断点恢复与并行分支的冲突解决。
`task_id` 是节点执行实例 id，`idx` 是同 task 内多次写的有序号。

### 2.5 索引

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoints_thread_id_idx        ON checkpoints(thread_id);
CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_blobs_thread_id_idx   ON checkpoint_blobs(thread_id);
CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_writes_thread_id_idx  ON checkpoint_writes(thread_id);
```

`CONCURRENTLY` 不能在事务块内执行，这就是官方要求连接必须 `autocommit=True` 的原因之一。
如果池的连接没开 autocommit，`setup()` 会在建索引那一步报
`CREATE INDEX CONCURRENTLY cannot run inside a transaction block`。

> 观察：三张表的主键都以 `thread_id` 开头，单列索引在 PG 里基本是冗余的（主键前缀已可服务
> `thread_id` 查询）。但**不要手删**——官方 `SELECT_SQL` 的查询计划可能依赖它做 index-only scan，
> 且删了下次 migration 不会补回。保留，把它当契约的一部分。

---

## 3. 写入模型：一次问答到底落多少行

这是设计表结构时必须先算清的账，否则容量和索引都是拍脑袋。

以本项目当前拓扑为例（`route → policy_qa(create_agent) → finalize`），一次带一轮工具调用的问答：

| super-step | 节点 | checkpoints | checkpoint_writes |
|---|---|---|---|
| 1 | `route` | +1 | +2~3 |
| 2 | `policy_qa` 内 agent 决策 | +1 | +1~2 |
| 3 | 工具执行 | +1 | +1 |
| 4 | agent 出答案 | +1 | +1~2 |
| 5 | `finalize` | +1 | +3~5 |

**粗估：单轮 5 条 checkpoint、10~15 条 write、`messages`/`trace` 等 blob 15~20 行。**
3 轮会话约 15 条 checkpoint、40 条 write、60 条 blob。数字随每轮工具调用次数（最多 2 次）浮动。

存储量的大头不是行数，是 blob 的**重复**：

```
第 1 轮 messages ≈ 4 条消息（问题 + tool_call + 工具结果 + 答案）
第 2 轮 messages ≈ 第 1 轮 + 4 条，序列化后再存一份
第 n 轮 messages ≈ n × 单轮大小
```

单轮按「工具结果 JSON 3KB + 答案 1KB + 开销」≈ 5KB 计，10 轮会话的 `messages` blob 累计约
`5KB × (1+2+…+10) ≈ 275KB`，再乘上每步写的新 version，同一会话落库 1–2MB 是正常量级。
20 轮以上会进入 5–10MB，且每次读 checkpoint 都要把最新 `messages` 整个反序列化进内存。

这不是 PG 的问题，是 §5 要说的那个既有缺陷被 PG 放大了可见度。

---

## 4. 为什么不能手建表（三条硬理由）

| 理由 | 后果 |
|---|---|
| `checkpoint_migrations` 不写 | 下次 `setup()` 从 v=-1 重跑全部 migration，`CONCURRENTLY` 建索引语句在已存在索引时仍会重复执行 |
| `checkpoint_writes.task_path` 是 v9 才加的列 | 手建按「印象」写的表缺这一列，`aput_writes` 运行期即报 `column "task_path" does not exist` |
| `checkpoint_blobs.blob` 在 v5 从 `NOT NULL` 改为可空 | 手建写成 `NOT NULL`，某些 channel 的空值写入直接失败 |

正确做法只有一句：**`await saver.setup()`**。它是幂等的，每次启动调一次即可。

---

## 5. 与现有实现的差异（迁移会暴露的三件事）

### 5.1 `messages` 无裁剪，被 PG 放大

当前 `InMemorySaver` / `SqliteSaver` 也是全量累积，只是没人去看库有多大。换 PG 后
`messages` 的 version 链会真实可见，长会话的读放大也会变成可测量的延迟。

设计上给两个可选阀门，**都不在本期实施**：

- `aprune(strategy="keep_latest", keep=2)`：官方 3.2.1 提供，按 thread 只留最近 N 个 checkpoint。
  但它删的是 checkpoint 链，会话「回退到上一轮」的能力一并消失。
- 在 `route` 节点做 `RemoveMessage` 滑窗：只保留最近 K 轮消息。这会改变模型看到的上下文，
  属于行为变更，必须重跑生成侧评测才能说「没变差」。

本期结论：**只换存储，不改语义**。先让口径可比，再谈裁剪。

### 5.2 子图的 checkpoint 会进同一张表

`create_agent` 是子图，`checkpoint_ns` 非空的行都来自它。删除会话时必须按 `thread_id`
**不分 ns** 全删，否则父图删了、子图残留，下次同 id 复用会读到脏状态。

官方 `adelete_thread` 内部按 thread_id 删三表，不加 ns 过滤，这条是对的——不要自己写带
`checkpoint_ns = ''` 的删除语句。

### 5.3 会话列表的读法要改

现在 `memory/sessions.py` 用 `cp.list(None)` 扫全表再在内存里归并，SQLite 下几万行无所谓，
PG 上这是全表扫描。改成两段式：

```sql
-- 每会话最新一步：一条 SQL 拿到所有 head，再逐个取元数据。
-- PostgreSQL 没有 CREATE VIEW IF NOT EXISTS，重复执行必须用 OR REPLACE。
CREATE OR REPLACE VIEW session_heads AS
SELECT DISTINCT ON (thread_id)
       thread_id, checkpoint_ns, checkpoint_id
FROM checkpoints
WHERE checkpoint_ns = ''
ORDER BY thread_id, checkpoint_id DESC;
```

两处改动的原因：

- **排序键用 `checkpoint_id` 而不是 `checkpoint ->> 'ts'`**。LangGraph 自己的 `alist` 与
  `aget_tuple` 就是 `ORDER BY checkpoint_id DESC`（`aio.py:147`、`aio.py:208`），说明 id 的
  字典序即时间序；而 `checkpoint ->> 'ts'` 是 JSONB 提取，用不上索引，`checkpoint_id` 是主键
  第三列，配合 `DISTINCT ON` 能吃主键索引做 index scan。
- 视图是只读的，不影响 saver 写入。

**但这一步没有省掉反序列化，必须写明**：`aget_tuple` 走的是 `SELECT_SQL`，它会把
`checkpoint_blobs` 里该 checkpoint 的**全部 channel** join 回来（`channel_values` 子查询），
所以哪怕只想要 `question`，`messages` 也会被整个 msgpack 解出来。视图省的是「扫全表找 head」
的 IO，不是「解 blobs」的 CPU 与内存。

真正做到列表不碰 checkpoint，要等阶段 4：给 `sessions` 表加 `last_question` 列，`touch()`
时顺手写入，列表查询只读 `sessions` 一张表。边界也要说清：这条只对**有 store 行**的会话成立；
升级前的老会话（只有 checkpoint、没有 store 行）没有列可读，仍要兜底读 checkpoint，或者
接受标题/最后问题为空。二选一必须显式定，不能靠 `setdefault` 默认成空串——那会让老会话在
侧栏显示成一条没有内容的白条。

---

## 6. `sessions` 表（本项目自己的表）

### 6.1 DDL

SQLite 版 5 列原样迁，只改类型与自增：

```sql
CREATE TABLE IF NOT EXISTS sessions (
    thread_id  TEXT PRIMARY KEY,
    owner      TEXT NOT NULL,
    title      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_owner_activity
    ON sessions(owner, updated_at DESC, created_at DESC);
```

三个改动点：

- `created_at` / `updated_at` 用 `TIMESTAMPTZ`，不再存 ISO 字符串。SQLite 版靠「等长字符串字典序
  即时间序」凑排序，PG 有真时间类型，没必要继续模拟。副作用：与 checkpoint 的 `ts` 比较时
  要显式转换，`_session_row` 里的 `max(...)` 字符串比较要改成时间比较。
- 去掉 `PRAGMA user_version` 那一套，改用 `schema_migrations` 表或直接 `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`。
  后者 PG 支持，比版本号分支简单。
- `ON CONFLICT (thread_id) DO NOTHING` 保留原语义（`create` 幂等、拒绝别人的 thread_id）。

### 6.2 同库不等于同事务（必须写清）

现在删会话是两步：先删 checkpoint，再删 store 行。迁到同库后**仍然要两步**：

`AsyncPostgresSaver` 自己从池里 `acquire` 连接、自己提交，不暴露「把外部连接塞进它的事务」
的口子。store 若用独立连接，两者无法共享事务。要做到原子删除，只能绕开 saver 自己写
`DELETE FROM checkpoints / checkpoint_blobs / checkpoint_writes / sessions`，这等于放弃
saver 契约，不划算。

**结论**：同库换来的收益是「一套备份、一套连接配置、一套监控」，不是原子性。删除顺序仍保持
「先 checkpoint 后元数据」，理由不变。

### 6.3 迁移范围的两个选项

| | A：一起迁（推荐） | B：只迁 checkpointer |
|---|---|---|
| 改动 | 重写 `store.py` 5 个方法为 psycopg 异步 | `store.py` 一行不动 |
| 运维 | 一个库 | 两套存储并存，备份要覆盖 `data/sessions.db` |
| 会话列表 | 一次查询可 join | 仍是 Python 侧并集拼接 |
| 风险 | `tests/service/test_sessions.py` 要跟着改（`:memory:` 的测试夹具失效） | 测试基本不动 |

推荐 A，但**分两步提交**：先切 checkpointer 并跑通，再改 store。混在一个提交里，出问题分不清
是 saver 还是 store。

---

## 7. 容器与配置

### 7.1 独立容器

已有 `industry-research-agent-postgres-1`（postgres:16，Exited），不复用它——库混在一起，
备份和误删的风险都不值得省那点磁盘。

```bash
docker run -d \
  --name agentic-rag-pg \
  -e POSTGRES_PASSWORD=<密码放 .env.local，不进仓库> \
  -e POSTGRES_DB=agentic_rag \
  -p 127.0.0.1:5433:5432 \
  -v agentic_rag_pgdata:/var/lib/postgresql/data \
  postgres:16
```

选 5433 而不是 5432：现有容器虽未映射端口，但一旦原项目改了映射就会撞。只绑 `127.0.0.1`，
不暴露到局域网。

### 7.2 配置项

`settings.py` 新增：

```python
# 短期记忆的存储后端；postgres 分支的 saver 是异步的，装配入口见 §8。
CHECKPOINTER_KIND = _str("CHECKPOINTER_KIND", "postgres")
# libpq 连接串，密码只放 .env.local。不在这里拼默认值：拼错会静默连到别的库。
POSTGRES_URI = _str("POSTGRES_URI", "")
```

`.env.example` 追加两行（值留空）：

```
CHECKPOINTER_KIND=postgres
POSTGRES_URI=
```

`__main__` 的自检打印里要把 `POSTGRES_URI` 脱敏（只留 host/db，密码段替换为 `***`），
否则 `python -m src.infra.settings` 会把密码打到终端。

### 7.3 依赖

```
langgraph-checkpoint-postgres==3.2.1
psycopg[binary]>=3.2,<4     # 包默认只装纯 Python 版，Windows 上需要 binary 才免编译
```

`orjson`、`psycopg-pool` 由 `checkpoint-postgres` 带入（实测解析到 `psycopg-pool 3.3.3`），
不必显式钉版本。

版本约束实测：`checkpoint-postgres 3.2.1` 要求 `langgraph-checkpoint >=4.3.0,<5.0.0`，本地是
**4.3.1**，满足，不会连带升级 `langgraph`。安装后应复核 `pip list` 里 `langgraph` 仍是 1.2.20。

---

## 8. 代码接线

### 8.1 checkpointer 工厂要改成 async context manager

原因是连接池的生命周期必须跟着事件循环：`AsyncConnectionPool.open()` 之后池绑定在当前 loop，
在 `lifespan` 外创建、在别的 loop 里关闭会抛 `attached to a different loop`。用一个 async
上下文管理器统一三种后端，比现在 `getattr(cp, "conn")` 的临时方案干净。

```python
@asynccontextmanager
async def open_checkpointer(kind: str | None = None) -> AsyncIterator[BaseCheckpointSaver[str]]:
    """按配置打开 checkpointer，并保证连接在退出时关闭。

    postgres 分支用池而不是单连接：SSE 下并发请求各自 acquire，单连接会互相排队。
    池必须在当前事件循环内 open，因为 psycopg 的连接池绑定创建它的 loop。
    """
    name = (kind or C.CHECKPOINTER_KIND or "memory").strip().lower()
    if name == "postgres":
        pool = AsyncConnectionPool(
            conninfo=C.POSTGRES_URI,
            min_size=2,
            max_size=10,
            open=False,
            # 默认 check=None，池不校验取出的连接是否还活着。PG 重启或 idle timeout
            # 断开后，坏连接会在第一次查询才炸；显式 ping 一批一批地筛掉。
            check=AsyncConnectionPool.check_connection,
            kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        )
        # wait=True 等 min_size 条连接就绪，连不上抛 PoolTimeout：启动即失败，
        # 与 preflight(strict=True) 的 fail-fast 同一套哲学，不留到第一个用户请求。
        await pool.open(wait=True, timeout=5.0)
        try:
            saver = AsyncPostgresSaver(pool)
            await saver.setup()   # 幂等；不调就没有四张表
            yield saver
        finally:
            await pool.close()
        return
    # memory / sqlite 分支维持同步实现，在这里包一层 yield 即可
    yield _build_sync(name)
```

`kwargs` 里三个参数缺一不可：`autocommit` 是为了 `CREATE INDEX CONCURRENTLY`，
`row_factory=dict_row` 是因为 saver 用 `row["列名"]` 取值，默认的 tuple_row 会 `TypeError`，
`prepare_threshold=0` 是官方示例的配置（避免 pgbouncer 类中间件下的 prepared statement 问题）。

`check` 与 `open(wait=True)` 是两件不同的事，都不该省：

- 池的 `check` **默认为 `None`，即不检查**。取出来的连接可能是 PG 侧已断开的死连接
  （重启、`idle_in_transaction_session_timeout`、云厂商的闲置回收），不检查就要在第一次查询时
  才报错。传 `AsyncConnectionPool.check_connection` 会在取连接前 ping 一次。
  代价是每次 acquire 多一个 round trip，本地库可以忽略。
- `open(wait=True, timeout=5.0)` 让启动等 `min_size` 条连接就绪，失败抛 `PoolTimeout`。
  这是把「PG 不可达」提前到启动期，而不是变成第一个用户的 500。

阶段 4 把 `store.py` 也迁到 PG 时，**复用同一个 pool**：`AsyncPostgresSaver` 每次操作
acquire / release，不长期持有连接，所以 store 用 `async with pool.connection() as conn`
共享是安全的。但注意这与 §6.2 不矛盾——共享池只是共享连接来源，不是共享事务。

### 8.2 `app.py` 的 lifespan

```python
async with open_checkpointer() as cp:
    app.state.checkpointer = cp
    app.state.sessions = store
    try:
        yield
    finally:
        close_store(store)   # store 迁 PG 后是 await store.close()
```

顺序不变：`validate_prompts()` → `preflight(strict=True)` → 建 checkpointer。自检失败时不该
先建出一个库来。

### 8.3 异步化波及清单

用 `AsyncPostgresSaver` 后，所有读 checkpoint 的地方都变成 await：

| 位置 | 现在 | 改后 |
|---|---|---|
| `memory/sessions.py::list_sessions` | `cp.list(None)` | `cp.alist(None)`，函数改 `async` |
| `memory/sessions.py::session_history` | `cp.get_tuple(...)` | `cp.aget_tuple(...)` |
| `routes.py::_thread_exists` | `cp.get_tuple` | `await cp.aget_tuple`，被 `rename` / `delete` 调用，两个端点都要 `async def` |
| `routes.py::_delete_thread_state` | `getattr(cp, "delete_thread")` | `getattr(cp, "adelete_thread")`，改 `async` |
| `routes.py` GET 列表 / GET 详情 / PATCH / DELETE | 同步 `def` | `async def`（FastAPI 原生支持，测试用 `TestClient` 无需 asyncio 插件） |
| `routes.py::session_list` | 同步函数 | `async`，内部 await 投影 |

注意 `_thread_exists` 现在既被 `rename_session` 调、也被 `delete_session` 调，两个端点都得转
async——这是本次改动里唯一会"传染"的地方，先改它，再改端点。

### 8.4 删除逻辑的探测写法

保留「按能力探测」的思路，只是换成异步方法名：

```python
async def _delete_thread_state(cp: BaseCheckpointSaver[str], thread_id: str) -> bool:
    """删掉该 thread 的全部 checkpoint；返回是否确实存在过。

    AsyncPostgresSaver 只有 adelete_thread，没有同步版，所以按能力探测而不是写死方法名。
    探测不到就记 warning——不能让「删了会话但正文还在」悄悄发生。
    """
    existed = await cp.aget_tuple({"configurable": {"thread_id": thread_id}}) is not None
    deleter = getattr(cp, "adelete_thread", None)
    ...
```

### 8.5 测试要动的地方（两处，不止一处）

**第一处是硬伤，不改必然红灯**：`tests/infra/test_checkpointer.py::test_unknown_kind_raises`
现在断言的是

```python
with self.assertRaises(ValueError):
    build_checkpointer("postgres")
```

一旦加了 postgres 分支，这条断言就反过来了。改成用一个确实不存在的 kind（如 `"mysql"`）来测
未知分支，而不是拿 `postgres` 当反例。

**第二处是取舍：SQLite 分支保留，不砍。** 实测依赖面：

- `tests/infra/test_checkpointer.py` 有 5 个用例直接用 `build_checkpointer("sqlite")`：
  类型与文件创建、跨连接持久化、thread 隔离、未知 thread 返回 None；
- `tests/memory/test_sessions.py` 的 `sqlite` fixture 也走这条分支。

砍掉分支要同时删改这 6–7 个用例，而且会失去「本机没有 Docker / PG 时唯一的持久化后端」——
答辩机器不一定会起容器。折中做法是：**生产默认 postgres，单测默认 memory，sqlite 保留为
离线持久化选项**，只把 `CHECKPOINTER_KIND` 的默认值改掉，不动分支本身。

---

## 9. 实施顺序与验收

分四次提交，每步可独立回滚：

1. **依赖与配置**：装包、加 `POSTGRES_URI`、加 `.env.example` 两行、自检脱敏。
   - 验收：`python -m src.infra.settings` 显示 `postgres` 且密码为 `***`，`pip list` 里 `langgraph` 未变。
2. **容器与建表**：起容器，写一个一次性脚本 `scripts/pg_setup.py`（`await saver.setup()` + 建
   `session_heads` 视图）。
   - 验收：`\dt` 看到四张表 + `sessions`；`SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1` 返回 9。
3. **checkpointer 切换**：`open_checkpointer()` + `app.py` lifespan。
   - 验收：起服务跑 3 轮问答，`SELECT thread_id, count(*) FROM checkpoints GROUP BY 1` 有非零行；
     第二轮能正确指代第一轮（说明 messages 回读成功）；重启服务后会话仍在。
4. **sessions 表迁移（可独立延后）**：重写 `store.py`。
   - 验收：`tests/service/test_sessions.py` 全过，会话列表/改名/删除端点在 PG 上走一遍。

全套回归：`python -m unittest discover -s tests -t tests` 应仍为 406 项、`check_deps.py` exit 0。
新增测试至少要覆盖三条：`setup()` 幂等、`adelete_thread` 删净三表、断连后池能正常关闭。

---

## 10. 风险清单

| 风险 | 影响 | 处置 |
|---|---|---|
| `autocommit=True` 漏配 | `setup()` 建索引直接失败，启动即挂 | 池的 `kwargs` 里写死，不给调用方覆盖 |
| 池在错误 loop 创建 | 回收时 `attached to a different loop` | 只在 lifespan 内 open/close |
| 池不校验死连接 | PG 重启或 idle 回收后，第一个查询才报错 | 显式传 `check=AsyncConnectionPool.check_connection` |
| 启动不等池就绪 | PG 不可达被推迟到第一个用户请求 | `open(wait=True, timeout=5.0)`，失败即启动失败 |
| `messages` 无裁剪 | 长会话 blob 膨胀、读放大 | 本期只换存储；裁剪另行评测 |
| 子图残留 | 同 thread 复用读到脏状态 | 只用 `adelete_thread`，不自己写带 ns 过滤的 SQL |
| 两库并存期数据不一致 | 老 `data/sessions.db` 的会话在 PG 里看不到 | 迁移脚本可选；毕设演示数据量小，建议直接弃旧库并记录 |
| `psycopg` 无 binary | Windows 上装包尝试本地编译，失败 | 显式写 `psycopg[binary]` |
| 密码进仓库 | 泄露 | 只放 `.env.local`，自检打印脱敏 |

---

## 11. 一句话回答「核心表结构该怎么设计」

**不设计，直接 `setup()`。** LangGraph 的四张表是 saver 的公开契约，`checkpoints` 存指针、
`checkpoint_blobs` 存数据、`checkpoint_writes` 存任务级写入、`checkpoint_migrations` 存版本。
本项目真正需要自己设计的只有 `sessions` 一张 5 列的表，以及一个只读的 `session_heads` 视图。
把精力花在「`messages` 要不要裁剪」上，比重新发明 checkpoint 表有价值得多。

---

## 12. 评审记录（2026-11-28）

五条外部建议的处理结论，逐条附核实依据，便于日后回溯为什么这么定。

| 建议 | 结论 | 核实依据 |
|---|---|---|
| 视图改 `CREATE OR REPLACE VIEW` | **采纳** | PostgreSQL 没有 `CREATE VIEW IF NOT EXISTS`，原稿的 SQL 在 PG 上直接语法错误 |
| 排序键改 `thread_id, checkpoint_id DESC` | **采纳** | LangGraph 自己的 `alist` / `aget_tuple` 就是 `ORDER BY checkpoint_id DESC`（`aio.py:147`、`208`），id 字典序即时间序；`ts` 是 JSONB 提取，用不上索引 |
| 标注 `aget_tuple` 仍反序列化全部 blobs | **采纳** | `SELECT_SQL` 的 `channel_values` 子查询会 join 全部 blob，取 question 也会把 messages 解出来 |
| 池加 `check` + `open(wait=True, timeout)` | **采纳** | `AsyncConnectionPool.__init__` 有 `check` 参数且默认 `None`（不检查）；`open(wait=False, timeout=30.0)` 签名实测存在 |
| 阶段 4 复用同一连接池 | **采纳（附限制）** | saver 每次 acquire/release、不长期持有，共享安全；但共享池不等于共享事务 |
| 砍掉 sqlite 分支 | **不采纳** | 前提不成立：`test_checkpointer.py` 5 个用例 + `test_sessions.py` 的 fixture 直接依赖该分支；且它是无 PG 环境下的唯一持久化后路 |
| （补充）`test_unknown_kind_raises` | **必须改** | 该用例现在断言 `build_checkpointer("postgres")` 抛 `ValueError`，加分支后必然失败 |
