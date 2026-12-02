# CLAUDE.md

> Claude Code 的项目记忆文件。优先级：**代码 > 本文件 > README.md / PROJECT_MAP.md / HANDOFF.md**。
> README 是项目叙事，PROJECT_MAP 是答辩档案，HANDOFF 是交接快照；它们都不能替代代码事实。
> `docs/` 是本地历史草稿，已 gitignore，**不要读取、不要引用**。

## 1. 项目概览

本科毕业设计：面向银行对公账户运营制度的问答系统。在线编排只有 `src/agents/`：
意图路由 + `create_agent` 工具循环；模型自主决定是否检索、检索几次。
历史五节点 workflow 与评测复现脚本已删除，相关实验报告保留为历史证据，不在请求路径。

**数据现状**

- 语料：100 份制度 PDF（266 页，约 26 万字），`bank-rag-benchmark`，CC BY 4.0。
- 离线产物：100 份 Markdown → 491 块 → Qdrant `bank_chunks_v1`，491 点 / 1024 维 / Cosine。
- 语料高度模板化：78 组近重复、310 块（约 63%）。
- 题库：官方 460 题 + 难集 100 题。
- 最新 `retrieval_eval` 报告：tier1 **0.7642** / tier2 **0.7919** / tier3 **0.8021** /
  tier4 **0.8204**、strict **0.6844**、MRR **0.9069**、U06 降权 **0.8339**。
- 历史报告中还有 0.8336 / 0.9071 等更早跑次；引用时必须注明报告与日期，不能混为同一基线。

**技术栈**

| 层 | 选型 | 硬约束 |
|---|---|---|
| 环境 | Python 3.12.16，conda `Agentic-RAG` | PATH 上的 Python 可能不是项目环境 |
| 编排 | LangGraph 1.2.20 + langchain 1.6.2 | 模型自主 tool-calling；工具只能看到 `query` |
| 组件 | LangChain Core 1.8.6 | 自实现 `BaseChatModel`；不用 LCEL / `BaseRetriever` |
| 检索 | 零框架，`src/retrieval/` | 六步链；公开异步入口 `arun_chain` / `aretrieve` |
| 向量库 | Qdrant 1.20，`bank_chunks_v1` | 491 点 / 1024 维；HNSW `m=16`、`ef_construct=100` |
| 向量 / 重排 | TEI bge-m3 `11436` / bge-reranker-v2-m3 `11436` | 外部容器，不保证在跑；fail fast |
| 服务 | FastAPI + uvicorn | 10 个路由；`POST /api/sessions/{session_id}/messages` 走 SSE |
| 前端 | 纯 HTML / CSS / JS | 无构建、无 CDN |
| 配置 | `.env` + 标准库解析 | 不引 `python-dotenv`；密钥只放 `.env.local` |

**当前状态**

- 默认 `LLM_PROVIDER=stub`；真模型三渠道（aliyun / deepseek / xiaomi）已打通并做过 40 题端到端实测。
- 最近的类型契约整理与异步回调修复后，尚未重跑付费真模型端到端评测。
- `mypy src` 已零错误；668 项离线测试、Ruff、check_deps 均通过。
- 启发式判据与改写干预已被否证；历史结论保留，不再接回在线链。

## 2. 常用命令

PowerShell 下先设置中文输出：

```powershell
conda activate Agentic-RAG
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
```

若 `conda activate` 不可用，直接用：

```powershell
& "D:\Anaconda\envs\Agentic-RAG\python.exe" -m ...
```

**离线自检与测试**

```powershell
python scripts/check_deps.py
python -m unittest discover -s tests -t tests   # 660 项，全离线
ruff check .
ruff format --check .
mypy src                                       # 当前零错误
```

**外部服务与启动**

```powershell
$env:NO_PROXY = "localhost,127.0.0.1"
python -m src.services.health
python -m src.services.health --probe-llm       # 会发真实请求，可能计费
python -m src.main --host 127.0.0.1 --port 8000
```

**离线链（会覆盖产物；不要随手全跑）**

```powershell
python -m src.ingestion.loaders
python -m src.ingestion.chunking
python -m src.ingestion.indexer
```

**验证闸门**

```powershell
# 闸门 1：只验检索
python -m src.retrieval.chain "企业开立基本存款账户需要什么材料？" --tier 4 --measure

# 闸门 2：只验编排，stub 模型
$env:LLM_PROVIDER = "stub"
python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream
```

**评测（会覆写 `data/eval/reports/`）**

```powershell
python -m evals.retrieval_eval
python -m evals.decomposition_eval
python -m evals.e2e_probe --cases HM003,HC006 --timeout 600 --tag <run-id>  # 完整 trace/evidence，付费
python -m evals.e2e_probe --reeval                    # 重算已有报告汇总，不产生费用
```

## 3. 目录与架构

```text
Agentic-RAG/
├── CLAUDE.md                 编码手册
├── README.md                 项目叙事与研究记录
├── PROJECT_MAP.md            答辩档案
├── HANDOFF.md                交接快照
├── ARCHITECTURE-AGENT.md     当前编排架构
├── DESIGN-PG-CHECKPOINTER.md PostgreSQL 迁移设计（未实施）
├── src/
│   ├── infra/                9 文件：settings / adapters / embeddings / reranker /
│   │                         vectorstore / llm / checkpointer / logging
│   ├── ingestion/           6 文件：loaders / chunking / contract / checks / indexer
│   ├── retrieval/           13 文件：contracts / ports / context / corpus / bootstrap /
│   │                         normalize / bm25 / recall / fuse / pack / decompose / chain
│   ├── prompts/              answer.md（仅 system 段）+ _partials/；assess.md / rewrite.md 为归档
│   ├── tools/                agent_tools.py + contracts.py
│   ├── agents/              15 文件：contracts / schemas / messages / router / prompt /
│   │                         route_node / policy_node / finalize_node / nodes / graph /
│   │                         answer / response / run / metrics
│   ├── api/                  6 文件：__init__ / routes / deps / sse / contracts / errors
│   │                         HTTP 层：端点、依赖、SSE 帧、请求响应形状、状态码映射
│   ├── services/             9 文件：__init__ / chat / sessions / access / run_control /
│   │                         health / models / errors / dto —— 用例与事务，不 import HTTP
│   ├── stores/               3 文件：__init__ / sessions / runs —— 只管 SQL 与表结构
│   └── memory/               checkpoint 读投影（long_term/ 为空占位）
├── evals/                    11 个 Python 文件，2663 行
├── scripts/                  check_deps.py + 数据运维脚本
├── data/                     external / corpus / index / eval
├── static/                   纯 HTML 前端
└── tests/                    41 个 Python 文件，589 个测试方法
```

当前 `src/` 共 70 个 Python 文件；`data/eval/reports/` 有 32 份 Markdown 报告。

**依赖方向**

```text
ingestion/ ──写入──→ infra.vectorstore
retrieval/ ──→ ports + context；bootstrap 组合 infra adapters
agents/    ──→ tools.agent_tools ──→ retrieval.chain
agents/    ──→ infra.llm / checkpointer / prompts
api/       ──→ services；http 细节只在这里
services/  ──→ agents.run / memory.sessions / stores / infra
stores/    ──→ sqlite（不 import services / api）
main.py    ──→ 三层全部（唯一组合根）
evals/     ──→ infra + retrieval + ingestion（仅开发期）
```

分层铁律（改代码前先确认自己在哪一层）：

| 层 | 能做 | 不能做 |
| --- | --- | --- |
| `api/` | 解析请求、鉴权依赖、状态码、SSE 帧、信封 | 写 SQL、跑图、拼业务事务 |
| `services/` | 用例编排、事务边界、领域异常（`code` + 默认文案） | import `api`、import fastapi、知道 4xx/6xx |
| `stores/` | SQL、表结构、行 → TypedDict | import `services` / `api`、抛 `ServiceError` |

状态码只在 `api/errors.py` 的 `_STATUS_BY_ERROR` 里出现一次；服务的异常类刻意不带
`status_code`，否则同一异常被命令行、评测脚本复用时会把 HTTP 语义泄进领域层。

`check_deps.py` 检查 61 个在线链文件、13 个 retrieval 文件，强制五条边界：
在线链禁 ingestion；retrieval 零框架且禁上层；infra 禁上层；共用客户端归 infra；
retrieval 策略禁直接 import infra（bootstrap/pipeline 例外）；agents 禁 service。

离线交接使用 `ChunksMeta` / `ChunkRecord` TypedDict；`load_chunks` 在文件边界校验字段、
类型、块数、指纹与溯源行号。文本指纹统一经 universal newlines 归一，避免 Git 换行转换
造成「内容未变但索引过期」的误判。

## 4. 核心契约

### 4.1 检索

```text
归一 → 双路召回（向量 + BM26）→ RRF → 混合重排 → 条件化版本过滤 → 模板降权 + 分组打包
```

公开入口：

```python
arun_chain(query, *, tier=1, top_k=6, exact=True, measure=False, ...) -> EvidencePack
aretrieve(query, *, top_k=6, exact=True, group_docs=None, ...) -> EvidencePack
```

`chain.py` 是检索实现主体。产品入口使用 tier4 + 模板降权 + 文档分组；多意图与显式多地域分解在检索层完成。
补充通知若显式声明只补充某主规程，分组展开会额外补齐主规程，`group_docs` 仍只限制直接召回文档。
`evidence[]` 必带 `chunk_id` / `page_start`；空查询返回 `query_status="empty_query"`。

### 4.2 Tool

- 工具名 `rag_search`，模型可见参数只有 `query: str`。
- `StructuredTool` 只挂异步 `coroutine`，入口 `apolicy_search`。
- 输出 `response_format="content_and_artifact"`：模型看编号证据文本，应用层拿当前轮累计 `EvidencePack` artifact。
- 多次检索的 rank 跨调用连续；按 `chunk_id` 去重，重复块不重新编号或重复渲染；`tool_call_budget` 将同一轮检索硬限制为 2 次。
- `top_k` / `group_docs` / 档位 / 降权系数不暴露给模型。

### 4.3 AgentState 与 Graph

当前图：

```text
START → route ─┬─ policy（最近 3 轮 → create_agent）→ finalize → END
               ├─ smalltalk（固定回复）────────────────→ finalize → END
               └─ offtopic（固定拒答）────────────→ finalize → END
```

`AgentState` 只有：

- `messages`：完整对话真源，持久化到 checkpointer；
- `turn` / `route` / `status` / `trace` / `meta`：当前轮控制与观测；
- `history`：侧栏 3 轮滑窗，不喂模型。

policy 包装节点只把最近 3 个完整用户轮次传给模型；子图显式 `checkpointer=False`，只回写
检索消息与校验后的最终 AIMessage。最终答案使用 `AnswerDraft` 结构化输出：模型给出
claim 与 `evidence_ranks`，程序校验范围并渲染引用，原始结构化 JSON 不进入 messages/SSE。
问题、答案、证据不再存重复 state 字段。`status` 九态由 `finalize` 单点派生；`insufficient_evidence`
表示检索包非空、但模型明确承认证据不足；`citation_invalid` 保留为自由文本引用的防御性终态。

`ToolTrace` 分为 `RouteTrace` / `ToolSuccessTrace` / `ToolErrorTrace`。
路由使用 LangChain Structured Output（`RouteResult`），模型接收本轮问题与最近 3 轮问答上下文；
保留原始 JSON 回退与异常升格，`source` 由程序强制设置。
普通 policy 检索工具仍拒绝 `tool_choice`；RouteResult/AnswerDraft 等结构化 schema 工具允许
`tool_choice="any"`，分别用于路由和最终答案生成。
`RunnableConfig.configurable` 使用 `ToolConfigurable`，Agent 扩展 `thread_id` / `channel_id`；
轮级 `evidence_recorder` / `tool_call_budget` 不进 checkpoint。`meta.prompt_sha` 组合记录工具指南版本。
`ChatModelFactory` 是 Protocol；外层图与节点函数都有参数化类型。

### 4.4 执行入口

- `astream(...)`：产出 `("token", str)` 与末尾 `("done", AgentState)`。
- `arun(...) -> ChatResponse`：CLI / 评测出口。
- 路由调用带 `nostream` 标签；policy 模型副本同样带 `nostream`，结构化答案校验前不产 token，校验后通过 done 返回完整答案。policy 未返回 AnswerDraft 或 rank 校验失败时，仅用已有消息做一次无检索结构化修复。
- SSE 必须开 `subgraphs=True`。

### 4.6 服务与会话

10 个路由：`POST /api/sessions/{session_id}/messages`（SSE；归属校验是路由依赖，开流前 404；会话须先经 `POST /api/sessions` 登记）、`GET /api/sessions/{session_id}/messages`（历史分页）、`POST /api/runs/{run_id}/cancel`（200，幂等，回 `cancelled` 布尔）、`GET /api/models`、`GET /api/health`、
`POST/GET /api/sessions`（创建：首次 201，同一 `session_id` 幂等命中 200，靠 `create_or_get` 的 `rowcount` 判定）、`GET/PATCH/DELETE /api/sessions/{session_id}`。会话 id 在业务层与接口统一叫 `session_id`；`thread_id` 只作为 LangGraph `configurable` 的键名出现在三处映射点。

- `services/chat.ChatService`：先占用再归属裁决、登记、Agent 执行、响应投影。
- `services/sessions.SessionService`：会话 CRUD、checkpoint 投影、删除流程。
- `services/access.authorize_session` 是归属裁决唯一入口；占用锁是进程内 `set + Lock`。
- 异常分两层：`services/errors.py` 只有 `code` 与默认文案（`BadRequest` / `SessionNotFound` /
  `SessionBusy` / `Conflict` / `RunCancelled`），`api/errors.py` 的 `_STATUS_BY_ERROR` +
  `status_for()` 沿 MRO 映射成 400 / 404 / 409 / 499，未登记者按 600。加异常时只改这两处。
- SSE 帧（载荷契约在 `api/contracts.py`，`PROTOCOL_VERSION = 1`）：

  | 事件 | 次数 | data |
  |---|---|---|
  | `start` | 1（认证与占用成功后） | `protocol_version` / `request_id` / `session_id` / `run_id` / `message_id` / `model` |
  | `delta` | 0～N | `{text}` |
  | `done` | 1 | `ChatResponse`（含 `session_id`、`run_id`） |
  | `error` | 1 | `{code, message, request_id, run_id, retryable}` |
  | `: ping` | 任意 | 无 data，SSE 注释行（按行首 `:` 忽略，别用子串匹配） |

  帧序：`start` → `delta*` → 恰好一个 `done` 或 `error`，之后关流。`run_id` 在 start / done / error 与
  `runs` 表主键上取值相同；忙会话在开流前就返回 409，根本不会产生帧。`error.run_id` 允许为 null，
  只为兜住「生成器里 start 之前就抛」这一种情况。
- **占用在依赖层**（`routes._claimed_session`）：UUID → `try_claim` → 归属，全部在响应构建前完成，
  所以忙会话是**真 HTTP 409 + JSON 信封，一个 SSE 帧都不发**。顺序不能反：先占用再授权，
  否则授权通过与占用之间删会话会插进来。`ChatService.stream(claim=False)` 表示占用已由调用方
  完成，服务层既不占用也不释放（谁占用谁释放）；只有 CLI 与部分单测用默认 `claim=True`。
- **`/api/*` 兜底 404**（`routes._unknown_api`，注册在真实路由之后）：`main.create_app` 把
  `static/` 挂在 `/` 上，不兜这一层时未命中的 POST 会被 StaticFiles 答成 405「方法不允许」，
  把「没有这个接口」说成「方法写错了」。兜底走同一条 `HTTPException(404)` → 信封
  `NOT_FOUND`，文案「接口不存在」。
- **取消接口只挡长度**（`routes.MAX_RUN_ID = 64`）：形状合规但查不到的 `run_id` 一律
  200 + `cancelled=false`（幂等承诺）；只有长到不像 id 的输入回 400 `INVALID_REQUEST`，
  避免把任意长串原样回显。
- **分页在两层都挡 `limit < 1`**：`SessionService.list` / `messages` 各有一条守卫。`messages`
  这条不是多余的——`older[-limit:]` 在 `limit=0` 时退化成 `older[0:]`，会把整段历史一次给出
  且 `has_more=false`，分页静默失效。
- **错误通道分界**：依赖层（长度、模型、UUID、归属、占用）→ 400/404/409；请求体/查询连
  schema 都不合（缺必填、类型错、`limit` 越界）→ 422 `INVALID_ARGUMENT`，明细在 `data.errors`；
  生成器内部（图执行、模型调用）→ 已是 200，只能发 `error` 帧。生成器里抛出的错误永远不要再
  指望状态码。400 与 422 的分界是「值不能用」与「形状不对」，信封形状完全一致。
- **历史分页与模型窗口是两件事**：`GET /api/sessions/{id}` 只回元数据（`title` / `turn_count` /
  时间），正文走 `GET /api/sessions/{id}/messages?limit=20&before=<turn>`；模型上下文仍只读
  `state["history"]` 的最近 3 轮（`HISTORY_TURNS`）。两者数据源不同：分页读只追加的 `turns` 通道，
  窗口读被 reducer 裁剪的 `history` 通道——把它们绑在一个接口上，用户永远只能翻到 3 轮。
  游标用 `turn` 而非偏移量（单调、删轮次也不错位），页内升序方便前端整页 prepend。
- 消息 / 证据 / trace 只在 checkpoint；标题 / 归属 / 时间在 `sessions` 表。
- `runs` 表（`stores/runs.py`）每轮问答一行，**分两次写**：发 `start` 之前先插一行
  `status="running"` 的占位（`run_id`/`session_id`/`model`/`channel_id`/`created_at`），终态再按
  `run_id` upsert 覆盖成真实 `status`/`route`/`turn`/`prompt_sha`/`latency_ms`/`trace`。
  顺序不能反：`start` 一出去客户端就能按 `run_id` 查，行必须已经在库里；写失败只记日志不影响回答。
  `running` 是库内瞬态值，`cancelled` 是用户主动叫停，两者都不进 `ChatResponse.status`
  （`RunStatus = Status | Literal["running", "cancelled"]`）。
  进程被杀留下的 `running` 行由启动时的 `mark_stale_running()` 收敛为 `generate_error/Interrupted`
  （前提单进程部署；多 worker 会误伤别的 worker 正在跑的行）。它是派生数据，删会话时随 checkpoint
  一起清掉；不要往里加消息或证据正文。
- `input_tokens` / `output_tokens` 两列当前恒为 NULL：`OpenAICompatibleChat` 尚未透出 usage。
- **取消**（`POST /api/runs/{run_id}/cancel`，200）：`run_control` 维护 `run_id → RunHandle` 注册表，
  句柄里是 `anyio.CancelScope`；`ChatService.stream` 在发 `start` 之前登记，`finally` 注销。
  用 scope 而不是 `task.cancel()`：scope 只掐「包住的那段」（图执行），退出时吞掉 `CancelledError`，
  于是还能补一帧 `error(code=CANCELLED)` 让前端收尾成「已停止」。产物状态写 `cancelled`（`error="Cancelled"`），
  不并进 `generate_error`——用户不看了不是系统失败，混在一起会拉高失败率。`done` 已发出后到达的取消
  不会把 `ok` 改写（`completed` 旗标）。
  接口是**全幂等**的：掐到了回 `{"cancelled": true}`，已经结束 / 从没开始 / 属于别人回
  `{"cancelled": false}`，两种都 200——「没有可取消的任务」不是错误，前端连点停止不用写容错分支。
  归属不符走的是「当作不存在」，不触发也不暴露。真正的停止确认仍是原流那帧 `error(CANCELLED)`；
  取消本身是 `run_control.cancel(run_id, owner=...)`，返回布尔。
  限制：注册表在进程内，与多 worker 不兼容（多进程下取消会打空，表现为永远 `false`）。
- 客户端断连走 `except anyio.get_cancelled_exc_class()` 分支：写 `cancelled` 后 `raise`，不补帧（连接都没了）。
- 删除顺序：先占用再授权，再依次删 checkpoint → `runs`（**随会话删除，不保留**）→ 元数据。
  元数据最后删，它是「删没删完」的唯一判据：任一步失败元数据都在，重试从头再走一遍即可
  （checkpoint 与 runs 的删除本身幂等）。重复删除或删不存在的会话返回 404（不泄漏存在性）、
  忙会话 409、中途异常 600，都不会留下半删状态。runs 不保留的理由：它按 `session_id` 挂靠，
  会话没了就再也读不到，而 `count_by_status` 是全局聚合，孤儿行会污染失败率与总数。
- 会话列表当前仍全量扫描 checkpoint 与 store，`limit` 只截断返回；规模化优化需改存储投影。
- checkpointer 生产服务固定使用 `sqlite`，持久化到 `data/sessions.db`；`memory` 仅测试显式使用，多 worker 仍需换 PostgreSQL，见 `DESIGN-PG-CHECKPOINTER.md`。

## 6. 编码规范与反模式

**规范**

- 中文 docstring / 注释 / commit message；Google convention，以「。」结尾。
- 行宽 100；Ruff 规则 `E/F/I/D/ANN/UP`，忽略 `D416`；tests 免 `ANN` / `D`。
- 新代码完整类型注解；`mypy strict` 当前已零错误，不要引入回退。
- 模块导入用绝对路径；入口用 `python -m src.xxx`。
- 外部客户端返回结构必须校验；429 / 6xx / 网络错误才重试，4xx 与结构异常立即失败。
- 测试用 `unittest`，不引 pytest；新增测试必须离线可跑。
- 生产依赖只在 `service.main` lifespan 与 `retrieval.bootstrap` 组合。

**反模式**

| 反模式 | 原因 |
|---|---|
| 在 `retrieval/` import LangChain / LangGraph | 检索算法必须零框架、可独立评测 |
| 在线链 import `src.ingestion` | 离线数据不能进入服务进程 |
| 给工具增加 `top_k` / 档位 / 降权参数 | 模型可调参，460 题不可比 |
| 另写第二套工具循环或把检索逻辑塞进图节点 | 破坏统一工具契约与归因 |
| 把答案 / 问题 / 证据复制进 AgentState | 已有 messages / ToolMessage artifact 真源 |
| 删除 checkpoint 历史来实现模型上下文裁剪 | 会破坏会话回溯；应裁剪模型输入视图 |
| 把多意图分解挪成图节点 | 它是确定性检索策略，不是模型决策 |
| 重建失败仍写 `index_meta.json`，或用旧元数据认证失败后的新集合 | 残缺集合会被误判为健康 |
| Qdrant / TEI 不可达时静默降级 | 把检索问题伪装成配置问题 |
| 新增 `python-dotenv` | 配置由标准库解析 |

## 6. 改动纪律

| 改什么 | 必须做什么 |
|---|---|
| `retrieval/` | 先获明确批准；重跑 460 题并记录四档 recall / strict / MRR |
| `ingestion/chunking.py` | 重跑切分断言 + 460 题；改参数还要重建索引 |
| `ingestion/loaders.py` | 重跑加载断言；正文变化时继续重跑切分与索引 |
| 提示词 | 跑 `tests/prompts/test_prompts.py`；检查 `prompt_sha` |
| 图拓扑 / 节点 / Tool / State | 全量测试 + stub 完整路径 + API 键集断言 |
| 服务并发 / 锁 | 先写能复现旧缺陷的测试，再修 |
| 只改类型 | 保持运行时行为不变；全量测试 + Ruff + check_deps + mypy |

**通用规则**

- 分档验证每档只改一处；被证伪方案留记录、不删。
- 改检索链必须重跑 460 题，不能只看单题。
- `chunks.jsonl` / 报告生成时统一 UTF-8 + LF；文本指纹读取时再归一换行。
- `index_meta.json` 只在全部断言通过后落盘；破坏性重建前先失效旧元数据，向量层断言失败则不删旧集合。
- 不读 `.env` / `.env.local`；配置校验用 `python -m src.infra.settings`。
- 付费 API 调用必须先说明模型与题数并获批准。
- 不擅自提交；提交前 Ruff、format、check_deps、unittest、mypy 全过，不绕过钩子。
- 文件数 / 测试数 / check_deps 数以实测为准，不转述旧文档；改动影响这些数字时同步 §1 / §2 / §3。

## 7. 冻结与外部依赖

- `retrieval/` 的算法参数已标定；非明确指示不改。
- `DUP_GRAM_FREQ_CAP=60` 是检索参数，不是 bug。
- 产品检索走 `exact=True` 全量扫描；HNSW 只用于规模化实验。
- Qdrant `6333/6334`、TEI `11436/11436` 由本机容器提供，机器重启后不会自动起。
- 本地 TEI 客户端关闭环境代理；Qdrant 沿用客户端默认策略，本地访问配 `NO_PROXY`。公网 LLM 当前也关闭环境代理，代理出网需显式调整。
- 所有否证结论只适用于当前 100 份语料、63% 近重复块与当前评测口径。
- 当前范围是单语料、单工具、模型驱动编排；不加多智能体角色扮演或第二套 Agent 框架。
