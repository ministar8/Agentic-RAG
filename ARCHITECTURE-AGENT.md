# 编排层：模型驱动（2026-11-28 切换）

> 本文描述**当前生效且唯一在线的编排**。历史五节点 `src/workflow/` 已于 2026-11-28
> 连同 `tests/workflow/` **删除**（含 `check_deps.py` 原来的「两套编排互斥」规则）；
> 判据与生成节点的评测逻辑迁到 `evals/_legacy.py`，只用于复现已否证路线。

## 1. 换了什么

| | 旧（workflow/，已删除） | 新（agents/） |
|---|---|---|
| 谁决定检索 | `assess` 判据写 `decision` | 模型自主 tool-calling |
| 谁决定重试 | `max_attempts` 业务级上限 | 模型 + `recursion_limit` 框架级上限 |
| 工具调用权 | 归图（`retrieve` 节点显式 invoke） | 归模型（`create_agent`） |
| 失败形态 | `degraded` / `citation_invalid` 等 6 态 | `no_retrieval` / `no_evidence` / `out_of_scope` 等 7 态 |
| 归因 | 事前判据 + `attempts` 计数 | 事后工具调用记录（`trace`） |

**没有换的**：`retrieval/` 六步链、`ingestion/` 离线链、`prompts/answer.md` 的证据
约束、FastAPI 路由与 SSE 帧、会话投影（`memory/sessions.py`）。

## 2. 拓扑

```
START → route ─┬─ policy_qa ──(create_agent: model ⇄ tools 循环)──→ finalize → END
               ├─ chitchat（固定回复）───────────────────────────→ finalize → END
               └─ out_of_scope（固定拒答）───────────────────────→ finalize → END
```

`route` 只做三分类（规则寒暄短路 + 模型 JSON 判定），失败方向**升格到
`policy_qa`**：路由出错最多答不好，落到拒答则用户看到一次无法解释的失败。

## 3. 文件

| 文件 | 职责 |
|---|---|
| `src/agents/schemas.py` | 状态契约：`messages` 累积，`history` 走 3 轮窗口，本轮产物覆盖 |
| `src/agents/router.py` | 规则寒暄 + 模型 JSON 意图判定 + 兜底 |
| `src/agents/prompt.py` | `answer.md` system 段 + 工具使用规则（4 条硬约束保留） |
| `src/agents/graph.py` | 外层图 + `create_agent` 子图 + `RECURSION_LIMIT=25` |
| `src/agents/nodes.py` | `route` / `chitchat` / `out_of_scope` / `finalize` |
| `src/agents/response.py` | 出口投影，键集与旧版**逐键对齐** |
| `src/agents/run.py` | 执行入口，`stream()` / `astream()` 产出 token / done |
| `src/tools/agent_tools.py` | 唯一暴露给模型的工具：`rag_search(query)`（Python 函数名 `policy_search`，工具名由 `@tool("rag_search")` 决定，模型看到的是 `rag_search`） |

## 4. 五条关键契约

1. **工具签名只有 `query`**。`top_k` / `group_docs` / 分档 / 降权系数是实验条件，
   暴露给模型等于让它调参，450 题立即不可比。
2. **观测走 `config.configurable["trace_recorder"]`**，不进 state。观测对象不该被
   checkpointer 固化，也不该对下一轮可见。
3. **`done` 帧交原始终态**，投影只在 `service/routes.py` 与 `agents.run.run()` 各做一次。
   在 `stream()` 里先投影会让服务层二次投影、`last_pack` 丢失（实测证据 0 条）。
4. **`nostream` 标签**：路由调用的输出是 JSON，不能混进答案流。
5. **`subgraphs=True`**：`create_agent` 是子图，不开这个开关时它的 LLM 增量到不了
   外层，表现为「SSE 一帧 token 都没有、答案最后一次性出现」。

## 5. 协议层改动（`src/infra/llm.py`）

`create_agent` 要求模型能吐 `tool_calls`，自研 `OpenAICompatibleChat` 原先不支持：

- `_payload_messages` 支持 `tool` 角色（必须带 `tool_call_id`）与 `assistant.tool_calls`；
- `_body` 增加 `tools` 字段；`bind_tools()` 用 `model_copy` 固化 schema，**拒绝
  `tool_choice`**（强制单选等于把决策收回编排层）；
- 非流式解析 `message.tool_calls`，`finish_reason="tool_calls"` 视为正常终止；
- 流式按 `delta.tool_calls` 片段透成 `tool_call_chunks`，由 LangGraph 合并；
- `StubChat` 增加离线剧本：绑了工具且还没有 `ToolMessage` 时先调一次 `rag_search`，
  拿到工具结果再出答案——**只在绑工具时生效**。

## 6. 接口不变项

- `POST /api/chat`（SSE：`delta` / `done` / `error`）、`/api/models`、`/api/health`
  的路径与帧格式不变；
- `done` 帧键集与旧版逐键一致（`answer/status/sources/evidence/query/trace/errors/meta/verdict`），
  由 `tests/agents/test_agents.py::test_response_contract_keys_are_frozen` 守住；
- 会话接口在本轮扩展成 CRUD（见 §12），旧的两个只读接口路径与返回字段保持兼容：
  `GET /api/sessions` 仍是 `{"sessions": [...]}`（每行多出 `title` / `created_at`），
  `GET /api/sessions/{id}` 仍是 `{"thread_id", "history"}`（多出 `title`）。

## 7. 验证

```bash
conda activate Agentic-RAG
python -m unittest discover -s tests -t tests   # 350 项，约 3.0 秒，不联网
ruff check . && ruff format --check .
python scripts/check_deps.py              # 架构边界；不再有「两套编排互斥」

# 离线跑一遍新编排（stub 模型 + 打桩检索）
python - <<'PY'
from unittest.mock import patch
from src.agents.run import run
PACK = {"evidence": [{"rank": 1, "doc_id": "A09", "section": "申请材料", "content": "需营业执照"}],
        "sources": ["A09"], "query_status": "ok", "stats": {}}
with patch("src.tools.agent_tools.retrieve", return_value=PACK):
    print(run("开立基本户要什么材料", channel_id="stub"))
PY
```

真实模型需要 Qdrant / TEI 在跑，并先过 `python -m src.service.health`。

## 8. 已知缺口（答辩前必须处理）

| 缺口 | 影响 |
|---|---|
| 真实模型路径**未实测**（只验过 stub） | 工具循环在真模型上的行为未知；先跑 3–5 题人工看 trace |
| 无「模型驱动 vs 判据驱动」对照评测 | 换代的收益/代价没有数字；450 题检索指标不受影响，但端到端不可比 |
| `README.md` / `PROJECT_MAP.md` / `CLAUDE.md` / `HANDOFF.md` 已同步为 agents 口径 | ✅ 2026-11-28 已改，仍可能有少量残留 |
| 前端渲染仍未实测 | 新状态标签（未检索/无证据/超出范围）未在浏览器里验过 |
| `docs/` 7 份设计稿仍是旧编排 | 本就标记不可信，勿引用 |

## 9. 与参照项目的差异（刻意不抄的部分）

| 参照项目做法 | 本项目为什么不做 |
|---|---|
| `k` 作为工具参数由模型传 | 召回量不可控，指标不可复现 |
| `create_agent(checkpointer=True)` | 本项目也这么写，但语义要写对：**`True` = 作为子图继承父图的 checkpointer**，不是自挂内存 saver（旧版备注写错，已更正）。真正不可抄的是「子图自己 new 一个 MemorySaver」 |
| 路由返回类型 `-> RouteResult` 实际返回 `str` | 类型契约失效，靠 `isinstance` 兜 |
| 硬编码模型名 | 绕过 settings，换渠道即断 |
| 闲聊轮次限额、转人工 | 客服业务逻辑，制度问答无对应需求 |

## 10. 服务层异步接线（SSE 出口）

- `run.astream()` 与 `stream()` 共用同一契约（`("token", str)` / `("done", dict)`）与同一份
  过滤规则（`_answer_piece()`：只放行 `AIMessageChunk.text`，滤掉路由噪音与工具帧）。
- `routes.py` 换成 `response_class=EventSourceResponse`，端点本身是异步生成器、逐帧
  yield `ServerSentEvent`；**删掉** worker 线程、`asyncio.Queue` 搬运、手写 `_PING` 心跳。
- 保活由 FastAPI 路由层给（`_PING_INTERVAL = 15s`）：它用一对内存流把「生成器推进」
  与「保活计时」解耦，`anyio.fail_after` 只套在 `receive()` 上，所以慢 await 只被插
  `: ping`、不会收到 `CancelledError`。`test_framework_keepalive_ping` 把间隔 patch 成
  0.05s 来钉住这条行为。
- **断连语义变了，且是刻意的**：客户端断开 → 任务组取消 → 生成器取消 → `graph.astream`
  一并取消，checkpoint 不落半轮，会话占用在 `finally` 释放。旧实现图跑在独立线程，
  断连后仍继续写盘，所以锁必须持有到 worker 结束——那套约束随线程一起消失了。
- 会话占用用「`set` + 短锁」而**不是** `asyncio.Lock`：这里从不排队（忙就回 `ThreadBusy`），
  且 `asyncio.Lock` 首次 `await` 会绑定事件循环，跨 loop 复用直接 `RuntimeError`
  （每个 `TestClient` 一个 loop，测试必踩）。
- 校验做成 `Depends(_checked)`：端点一变成生成器就开流，流开始之后写不出 400。
- 帧格式未变：`ServerSentEvent.data` 是 dict → 线上 `data: {json}`，与旧 `_sse()` 一致；
  唯一差别是 `ensure_ascii=True`（中文转 `\uXXXX`），前端 `JSON.parse` 无感。

## 11. 链路两端也异步了（工具层与模型层）

服务层只负责「把图跑在事件循环里」，图里若还有同步阻塞，异步就只是外壳。两端补完后，
**模型与检索这两处最重的等待都走原生 `await`**，不再各自占一个线程：

- **工具层**：`src/tools/agent_tools.py` 一个 `rag_search`、两个入口——`policy_search`
  走 `retrieve()`（CLI / 单测 / `run()`），`apolicy_search` 走 `aretrieve()`（SSE 路径），
  由 `StructuredTool(func=..., coroutine=...)` 挂在一起，`graph.py` 传给 `create_agent`
  的是这个工具对象。只留异步会让同步 `invoke` 直接报错；只留同步则 `ToolNode` 把检索丢进
  `run_in_executor`——检索是整条链最慢的一段（向量化 + Qdrant + 重排），一个请求白占一个
  线程。工具名仍是 `rag_search`，`args` schema 只有 `query`（`config` 是框架注入口，
  不进模型可见参数）。
- **模型层**：`OpenAICompatibleChat` 补齐 `_agenerate` 与 `_astream`（httpx 异步流），
  `_aopen` 只在**连接阶段**重试（与同步 `_open` 同判据：429/5xx/网络错重试，4xx 直接抛）。
  `_AsyncConn` 把「AsyncClient + Response」捆成一个可关闭对象，响应与连接在 `finally`
  里必然关闭；`_aopen` 每次调用新建 client，换来「不挑事件循环」（客户端连接池绑定创建它
  的 loop，跨 loop 复用会 RuntimeError）。
- **两边同构是机械保证的**：SSE 行解析抽成 `_parse_sse_line()`（返回 `_SSEStep`：
  帧 + `done` + `stop_stream` + 有无 content/tool_call），同步 `_stream` 与异步 `_astream`
  都只做「读行 → 下发 → 记状态」，`tool_call_chunks` 的拼装不可能分叉。
  测试 `test_async_and_sync_agree_on_tool_call_chunks` 逐帧比对两条路径。
- `StubChat` 也补了 `_astream`/`_agenerate`：它只是拼字符串，直接转手即可，
  不必让基类绕线程池。
- **仍有一处同步 IO**：checkpointer 是 SQLite（单文件、同步读写），异步图里由框架
  的 `run_in_executor` 承接。它在每步落盘一次，占比远小于模型与检索，但「纯零线程池」
  要等换成 PG（`AsyncPostgresSaver`）——那同时是多 worker 部署的前提。

## 12. 会话管理（CRUD）与统一异常

**两层真源，各管一段**：消息/证据/trace 只在 checkpoint（唯一真源，绝不复制）；标题、
归属、创建/活跃时间在 `sessions` 表（`src/service/store.py`，SQLite 单表 5 列）。
`GET /api/sessions` 是两者的**并集**——只读 checkpoint 没有标题，只读 store 会让
「本功能之前建的会话」凭空消失（那些 thread 只有 checkpoint，用首问兜底当标题）。

| 方法 | 路径 | 语义 |
|---|---|---|
| POST | `/api/sessions` | 建会话，可带 `title` / `thread_id`（前端已有 UUID 就复用），返回 201 |
| GET | `/api/sessions` | 列表：`title` / `last_question` / `created_at` / `updated_at`，最近活跃在前；**只含自己的会话** |
| GET | `/api/sessions/{id}` | 详情：标题 + `history`（3 轮滑窗）；不存在或不属于自己 404 |
| PATCH | `/api/sessions/{id}` | 只改标题（1–200 字，去首尾空白）；老会话（无 store 行但有 checkpoint）改名时顺手补建元数据 |
| DELETE | `/api/sessions/{id}` | 元数据 + 该 thread 全部 checkpoint 一起删，204；正在回答回 409 |

几条刻意的取舍：

- **先裁决再登记**：`/api/chat` 的顺序是 `_authorize()` → 抢占用 → `touch()`。反过来
  （先 `touch` 后判 owner）会出大问题：任何用户拿一个「只有 checkpoint、没有 store 行」
  的 thread 发消息，`touch` 都会替他建行、归属当场改判，等于把别人的会话抢过来。
- **归属裁决只有一个入口**（`_authorize`）：store 有我的行 → 放行；行属于别人 → 404，
  **不看 checkpoint**；没有行但 checkpoint 存在（升级前的老 thread，无归属信息）→ 只允许
  `local` 认领，其他 owner 一律 404。checkpoint 里没有 owner 字段，「别人删了 store 行」
  与「老会话」数据上不可区分，只能按这条规则收敛（详见 HANDOFF M4 的残留风险）。
- **删会话必须两步，而且先正文后元数据**：只删元数据，会话会以「首问兜底标题」复活；
  只删 checkpoint，会留下一条永远没消息的空标题。顺序反了（先删元数据）遇到 checkpoint
  删除失败就留下「有正文没标题」的怪物，所以先删 checkpoint，失败整体 500、store 行还在。
  删除先用 `_try_claim` **抢占**再动手：`_is_busy` 那种「判一下再删」中间有窗口，别人抢到
  会话后流一落盘就把会话写回来；抢不到直接 409，抢到就一直占着删完再 `_release`。
- **列表按归属过滤，不能只按 owner 查**：列表要并入 checkpoint 的投影（老会话没有 store 行），
  但投影里没有 `owner`。只取自己那几行 store、再把所有投影 `setdefault` 进来，别人的会话就
  会以「无主老会话」身份混进我的列表（标题、最后问题全可见，点开却 404）。所以先取
  `store.owners()` 全表映射，`owner` 不在 `(None, 我)` 的投影一律跳过。
- **改名也要走 `_authorize`**：老会话能看、能聊，却改不了名，就是因为 `rename` 只查 store 行。
  现在裁决通过后，没有行就 `create(owner, title, tid)` 补建。另外「拿一个随机 UUID 改名」必须
  先判 `_thread_exists`，否则会凭空建出一条会话。
- **对话即登记**：`/api/chat` 里 `touch(owner, thread_id, question)`。前端是「先发消息、
  后建会话」，不这么做侧栏永远空着；已有会话只刷新活跃时间，**不覆盖标题**。
  例外是从没活跃过的空会话（`updated_at == created_at` 且标题仍是默认 `新会话`）：
  第一问给它起名，否则「新建会话 → 提问」的会话会永远显示「新会话」。
- **`thread_id` 在边界处归一化**：`_check_uuid` 的返回值写回请求体。否则大写 UUID 会以原样
  进 store 与 checkpoint，小写 URL 读不到；`_busy_threads` 还会因为大小写不同给出两把锁。
- **归属头带白名单**：`X-User-Id` 限 1–64 位 `[A-Za-z0-9._:@+-]`，因为它会写进
  `sessions.owner` 并参与列表筛选。
- **鉴权留给以后**：`owner` 列默认 `local`，头不校验真实性——真正的多用户还差身份校验
  （现在能防「认领」，不能防「伪造头」）。
- **不引 ORM**：整张表一条 `INSERT ... ON CONFLICT` 就是全部写操作，为它引入
  SQLAlchemy 的会话/事务生命周期不划算（参照项目是在有 PG + 事务需求时才上的）。
- **统一异常**（`src/service/errors.py`）：业务异常只声明 `status_code/code/message`
  （`BadRequest` / `SessionNotFound` / `SessionBusy`），四类 handler 把它们、pydantic
  校验错误、框架 HTTP 异常、未预期异常统一翻成 `{"code","message","request_id"}`；
  5xx 的堆栈细节只进日志。中间件给每个请求分配 `request_id` 并回写响应头，错误信封里带同一个值。
  流内（SSE 已开流）仍只能写 `error` 帧，帧里的 `type` 用**错误码**而不是异常类名；
  帧里也带 `request_id`，且只有 `AppError` 才透传文案——内置异常回 `INTERNAL_ERROR` +
  通用文案，原文进日志。否则「换个出口」就能把 5xx 不回细节的规矩绕过去。
- **5xx 一律不回业务文案**：`AppError` 基类本身就是 500，若原样返回 `exc.message`，
  任何 `raise AppError(str(e))` 都会泄漏内部细节；所以 status ≥ 500 只回「服务器内部错误」，
  真实文案连 `exc_info` 进日志。4xx 才回业务文案——那些是用户能改对的提示。
- **`HTTPException` 的响应头要透传**：401 的 `WWW-Authenticate`、405 的 `Allow`、429 的
  `Retry-After` 都在 `exc.headers` 里，`JSONResponse` 不接就等于让客户端不知道该怎么重试。
- **500 的 `X-Request-ID` 由 handler 自带**：500 响应由最外层 `ServerErrorMiddleware` 生成，
  绕过了中间件的 send 包装；兜底 handler 必须自己补头，否则最需要排障的那条路径恰好没有 id。
- **客户端传的 id 要过白名单、写头要去重**：`X-Request-ID` 只认 `[A-Za-z0-9._:-]{1,64}`，
  不合法就重生成（它要进日志和响应头，不能靠传输层清洗）；写头前先摘掉同名头，
  避免 handler 自己带了一个时出现两个。

**`store.py` 的结构细节**（这几条是为了让表结构本身站得住，而不是加业务字段）：

- **`PRAGMA user_version` 记版本**：`CREATE TABLE IF NOT EXISTS` 的语义是「表在就什么都
  不做」，所以**加列必须带版本分支**，否则老库升级后运行期才报 `no such column`。当前
  v1（建表 + 索引），后续加列在 `_setup` 里追加分支，历史分支不改。
- **时间戳到毫秒**：`updated_at` 承担侧栏排序，秒级精度下同秒建的会话分不出先后；末尾
  再用 `rowid DESC` 兜底，同一毫秒内也不会退化成「插入顺序」（那会把最老的排最前）。
  兜底键不在索引里，EXPLAIN 有 `TEMP B-TREE FOR LAST TERM`——只对并列的少数行做内存
  排序，几十条规模不值得为它加列。
- **WAL 只在建库设一次**：它是库级持久属性，每次连接都执行 `PRAGMA journal_mode=WAL`
  等于每条读请求抢一次写锁。
- **`rename` 不刷新 `updated_at`**：改名不是一次「活跃」，否则改个名就把会话顶到列表最前。
- **`create` 拒绝别人的 `thread_id`**（抛 `ValueError` → 路由 400）：`ON CONFLICT DO
  NOTHING` 撞到他人的行时不能再退回「入参构造的 meta」，否则会返回一个 DB 里不存在的
  幽灵会话。
- **`owner_of(thread_id)`**：不带 owner 过滤的反查，路由用它把「不存在」与「不属于你」
  裁决成同一个 404（越权读/删的收口点，见 HANDOFF M4）。


