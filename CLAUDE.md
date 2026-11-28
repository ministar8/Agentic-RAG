# CLAUDE.md

> Claude Code 的项目记忆文件（2026-11-27 起取代 `AGENTS.md`）。优先级：**代码 > 本文件 > `README.md` / `PROJECT_MAP.md` / `HANDOFF.md`**。
> `README.md` 是进展与论文叙事，`PROJECT_MAP.md` 是答辩档案，`HANDOFF.md` 是交接快照；三者都会滞后，不能替代代码事实。

> ⚠️ **2026-11-28 编排层已收敛为模型驱动**：生效的编排只有 `src/agents/`（意图路由 +
> `create_agent`），见 `ARCHITECTURE-AGENT.md`。历史五节点编排 `src/workflow/`
> **已删除**（连同 `tests/workflow/`），不再有「两套编排互斥」这条规则；本文件里
> 「工具调用权归图」「decision/attempts」「verdict 五键」等约定随代码一起作废。

## 1. 项目概览与技术栈

**一句话**：本科毕业设计，面向银行对公账户运营制度的问答系统。编排是**模型驱动**
（意图路由 + `create_agent`，模型自主决定是否检索、检索几次），检索链零框架、可独立评测。
历史编排（五节点判据驱动 workflow）**已于 2026-11-28 删除**，其评测逻辑以
`evals/_legacy.py` 的形式保留，仅供已否证路线的复现，不参与在线链。

**数据现状**

- 语料：100 份制度 PDF（265 页，约 25 万字），`bank-rag-benchmark`，CC BY 4.0。
- 离线产物：100 份 Markdown → **491 块** → Qdrant `bank_chunks_v1`，**491 点 / 1024 维 / Cosine**。
- 语料高度模板化：78 组近重复、310 块（约 63%），这是本项目失败模式与所有否证结论的土壤。
- 题库：官方 450 题 + 难集 100 题（口语化 / 省略限定 / 同音错别字 / 跨文档合并各 25）。
- 当前可信基线（491 块、扁平行表格）：tier1 **0.7644** / tier2 **0.7919** / tier3 **0.7977** / tier4 **0.8204**、strict **0.5844**、MRR **0.9071**、U05 降权 **0.8335**。
- **541 块（Markdown 表格）那一档已作废**：Batch B 表格渲染已回退，不要再拿 0.8154 当对照。

**技术栈**

| 层 | 选型 | 硬约束 |
|---|---|---|
| 语言 / 环境 | Python 3.12.16，conda 环境 `Agentic-RAG` | PATH 上的 `python` 可能是 3.14，先激活环境或使用绝对解释器 |
| 编排（生效） | LangGraph 1.2.20 + `langchain.agents.create_agent` 1.5.2 | 模型自主 tool-calling；工具只能拿到 `query` |
| 组件 | LangChain Core 1.8.5 | `ChatModel` 自实现（含 tool calling）、`ChatPromptTemplate`、`@tool`；不用 LCEL、`BaseRetriever` |
| 检索 | 零框架依赖，`src/retrieval/` | 零框架依赖；六步链；唯一对外接口 `retrieve()` |
| 向量库 | Qdrant `1.20`，集合 `bank_chunks_v1` | 491 点 / 1024 维 / Cosine；HNSW `m=16`、`ef_construct=100` |
| 向量 / 重排 | TEI：bge-m3 `11435` / bge-reranker-v2-m3 `11436` | 外部容器，不保证在跑；没有就 fail fast |
| 服务 | FastAPI `0.162` + uvicorn `0.54` | 5 个路由；`POST /api/chat` 走 SSE |
| 前端 | 纯 HTML / CSS / JS，`static/` | 无构建、无 CDN；图标内联 |
| 配置 | `.env` + 标准库解析 | `src/infra/settings.py`，**不引 `python-dotenv`**；密钥只放 `.env.local` |

**当前状态要点**

- 默认 `LLM_PROVIDER=stub`，**不要把 stub 结果说成真模型结果**。真模型三渠道（aliyun / deepseek / xiaomi）已打通，端到端 40 题实测过。
- 检索链、离线切分层已冻结；改逻辑必须按第 5 节重跑评测并记录前后数字。
- `assess` 的 LLM 判据（ISSUP）只做过 30 题试点：cov 口径通过，any 口径不通过，**留出集未复验**，默认仍是 `heuristic`。
- 改写查询作为干预已被两次独立实测否证；现在的自纠正主路线是 **判据 → 扩覆盖（expand）**。

## 2. 常用开发命令

所有命令在仓库根目录执行。PowerShell 下先设置中文输出：

```powershell
conda activate Agentic-RAG
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
```

如果 `conda activate` 报 `Run 'conda init'`，直接用：

```powershell
& "D:\Anaconda\envs\Agentic-RAG\python.exe" -m ...
```

**自检与测试（不联网、不需要外部服务）**

```powershell
python scripts/check_deps.py                 # 架构边界，必须 exit 0
python -m unittest discover -s tests -t tests         # 406 项，约 3.2 秒
ruff check .
ruff format --check .
mypy src                                     # 存量未清，不在提交闸门内
```

**外部服务与启动**

```powershell
$env:NO_PROXY = "localhost,127.0.0.1"
python -m src.service.health                 # Qdrant / 集合 / embed / rerank / llm / 预热
python -m src.service.health --probe-llm     # 会发真实请求，可能计费
python -m src.service.app --host 127.0.0.1 --port 8000
```

**离线链（会覆盖现有产物；不要随手全跑）**

```powershell
python -m src.ingestion.loaders             # 100 PDF → 100 md
python -m src.ingestion.chunking            # md → chunks.jsonl + 报告 + 预览
python -m src.ingestion.indexer             # 编码 → drop 并重建 Qdrant 集合
```

**三道验证闸门**

```powershell
# 闸门 1：只验检索，不经图、不经模型
python -m src.retrieval.pipeline "企业开立基本存款账户需要什么材料？" --tier 4 --measure

# 闸门 2：只验编排，不经服务、不经前端
$env:LLM_PROVIDER = "stub"
python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream
```

**评测（会覆写 `data/eval/reports/`）**

```powershell
python -m evals.retrieval_eval               # 450 题分档，约 8 分钟
python -m evals.decomposition_eval           # 多意图分解，免费
python -m evals.chunk_attribution            # 块级归因，免费
python -m evals.rewrite_ceiling              # 改写上界，免费
python -m evals.assess_llm_eval --channel-id X --model Y --limit 30   # 会产生 API 费用
```

## 3. 目录结构与核心架构

```text
Agentic-RAG/
├── CLAUDE.md                 编码 agent 操作手册，设计规范以此为准
├── README.md                 项目叙事与进展
├── PROJECT_MAP.md            答辩档案：定位、证据、否证台账
├── HANDOFF.md                交接快照
├── pyproject.toml            ruff + mypy
├── .pre-commit-config.yaml   ruff check --fix / ruff format / check_deps
├── .env.example              38 个配置键；复制为 .env 生效
├── src/
│   ├── infra/                底座：settings / logging / embeddings / reranker /
│   │                         vectorstore / llm / checkpointer
│   ├── ingestion/            离线：loaders / chunking / contract / indexer / checks
│   ├── retrieval/            检索：pipeline / normalize / bm25 / decompose
│   ├── tools/                rag_search.py + agent_tools.py（@tool 契约）
│   ├── agents/               graph / nodes / router / run / response / schemas / prompt / metrics
│   ├── prompts/              answer.md / assess.md / rewrite.md + _partials/
│   ├── service/              app / routes / health
│   └── memory/               sessions.py；long_term/ 目前是空占位
├── evals/                    评测与数据生成脚本，不进服务进程
├── scripts/                  check_deps.py + 数据运维脚本
├── data/
│   ├── external/             原始 PDF / 案例 xlsx，不进仓库
│   ├── corpus/bank/          documents/*.md + chunks.jsonl + 报告
│   ├── index/                Qdrant 数据 + index_meta.json
│   └── eval/                 benches/ + reports/
├── static/                   index.html / app.js / style.css
└── tests/                    镜像 src 分包：infra / ingestion / retrieval / service / prompts / memory / agents（350 项）
```

**依赖方向**

```text
ingestion/ ──写入──→ infra.vectorstore
retrieval/ ──→ infra (vectorstore / embeddings / reranker)
agents/    ──→ tools/agent_tools ──→ retrieval.retrieve()
agents/    ──→ infra.llm / infra.checkpointer / prompts / settings
service/   ──→ agents.run / memory.sessions / infra
evals/     ──→ infra + retrieval + ingestion（仅开发期）
```

由 `scripts/check_deps.py` 机械强制：

- 在线链（`infra` / `retrieval` / `tools` / `agents` / `service` / `memory`）**不得 import `ingestion/`**。
- `retrieval/` 零框架，且不得 import `tools` / `agents` / `service`，也不得 import `infra.llm` / `infra.checkpointer`。
- `infra/` 不得 import 任何上层包；`infra/__init__.py` 保持无 import。
- `embedding` / `vectorstore` 共用客户端必须留在 `infra/`。

**检索链**

```text
归一 → 双路召回（向量 + BM25）→ RRF 融合 → 混合重排 → 条件化版本过滤 → 模板降权 + 分组打包
```

对外只有一个接口：

```python
retrieve(query, *, top_k, exact, group_docs) -> EvidencePack
```

- 产品入口默认启用文档分组证据包；此时 `top_k` 是 Stage 1 候选块数，最终 evidence 条数由 `group_docs` 与 token 预算决定。
- `group_docs=0` 才回到旧口径：`top_k` 是证据条数硬上限。
- 归一后无检索价值时返回空包，`query_status="empty_query"`。
- `evidence[]` 必带 `chunk_id` 与 `page_start`；`to_response()` 必带 `query`（含线索与过滤痕迹），`meta` 必带 `retrieval_tier`。
- 所有并列排序按 `(-score, chunk_id)`，不依赖 Qdrant 返回顺序。

**编排图**

```text
START → prepare → retrieve → assess ─┬─ 充分 ─────────────→ generate → END
                                     ├─ 不足·有文档 ─────→ retrieve（expand，group_docs 2→4）
                                     ├─ 不足·无文档 ─────→ rewrite ─┬─ 成功 → retrieve
                                     └─ 不足·超限 ───────→ generate  └─ 放弃 → generate（降级）
```

决策表：

| 条件 | `decision` | 干预 |
|---|---|---|
| 证据充分 | `generate` | — |
| 已超 `max_attempts` | `generate` | 降级并标注 |
| 无文档 / 术语不匹配 | `rewrite` | 换查询入口 |
| 有文档但缺答案、未扩过 | `expand` | 同候选文档 2→4 份 |
| 已扩过仍不足 | `generate` | 降级 |
| 空查询 / 检索故障 | `generate` | 不调模型的确定性兜底 |

- 决策写在节点，`edges.py` 只做 `return state.get("decision") or "generate"`，**不允许在路由函数里写业务 if**。
- `expand` 必须联动 `pipeline._budget_for()`：预算 3000→6000，否则第 3、4 份文档只剩首块，扩覆盖会自我抵消。
- `expand` 与 `rewrite` **不可互换**：前者救“有文档但缺答案”，后者救“没有文档 / 术语不匹配”。对前者用改写是负收益（oracle 上界 −5.00pp）。
- 所有路径最终都到 `generate`，保证终态 `answer` 非空；`status` 只在 `generate` 写一次。
- `sources` / `evidence` 是 `pack` 的出口投影，**不进 state**。

**服务**

- 8 个路由：`POST /api/chat`（SSE）、`GET /api/models`、`GET /api/health`，以及会话 CRUD——`POST /api/sessions`、`GET /api/sessions`、`GET|PATCH|DELETE /api/sessions/{thread_id}`。
- 图与 HTTP 跑在**同一个事件循环**里（`run.astream()` → `graph.astream`），SSE 端点本身是异步生成器。
- SSE 出口用 FastAPI 的 `EventSourceResponse`：逐帧 yield `ServerSentEvent`，保活由路由层 `anyio.fail_after(15s)` 插 `: ping`，慢 await 不会被取消；**不要**再手写心跳或搬运线程。
- 同一 `thread_id` 用「占用集合 + 短锁」**非阻塞**串行化，抢不到返回 `ThreadBusy`；客户端断连 = 取消图运行 + 立即释放占用（没有孤儿任务，所以不需要「锁持有到 worker 结束」那套）。
- 校验必须做成依赖（`_checked`）：端点一变成生成器就开流，流开始之后写不出 400。
- **链路两端也是异步的**：工具 `rag_search` 用 `StructuredTool(func=policy_search, coroutine=apolicy_search)` 双入口（SSE 走 `aretrieve`，CLI/单测走 `retrieve`）；模型 `OpenAICompatibleChat` 自带 `_astream`/`_agenerate`（httpx 异步流），不再由基类回退到线程池。SSE 行解析在 `_parse_sse_line`，同步/异步同构有测试逐帧比对。
- 仍有一处同步 IO：checkpointer 是 SQLite，异步图里由框架 executor 承接；多 worker 部署要换 `AsyncPostgresSaver`。
- 会话状态只从 checkpoint 投影，不另建索引表；`history` 走 3 轮滑窗。
- **会话管理两层真源**：消息/trace 只在 checkpoint；标题/归属/时间在 `sessions` 表（`src/service/store.py`，SQLite 单表）。列表 = 并集（历史 thread 用首问兜底当标题）。`/api/chat` 先 `touch()` 自动登记，已有会话只刷新活跃时间、不覆盖标题——唯一例外是从没活跃过的空会话（默认标题 `新会话` 且 `updated_at == created_at`），第一问会替它起名。删会话要同时清 store 行与 `cp.delete_thread()`，否则会「复活」或留下空标题。
- **统一异常**（`src/service/errors.py`）：业务异常声明 `status_code/code/message`，四类 handler（业务 / pydantic 校验 / 框架 HTTP / 兜底）统一输出 `{"code","message","request_id"}`；request_id 由 ASGI 中间件生成并回写响应头（客户端 id 过白名单、同名头去重）；5xx 只回通用文案（含 `AppError` 的 500），细节进日志；500 响应绕过中间件，由兜底 handler 自己补 `X-Request-ID`；`HTTPException` 自带响应头透传。流内错误只能写 `error` 帧，`type` 用错误码不用类名、带 request_id、非业务异常只回通用文案。
- **归属裁决**：`routes._authorize()` 是唯一入口——store 有我的行放行；行属于别人一律 404（不看 checkpoint）；只有 checkpoint 的老 thread 只允许 `local` 认领。`/api/chat` 必须**先裁决再 `touch`**，否则拿别人的 UUID 发一条消息就把会话抢过来。删除先删 checkpoint 再删元数据，用 `_try_claim` 抢占（判一下再删有窗口），回答中的会话 409。列表并入 checkpoint 投影时必须用 `store.owners()` 过滤，否则别人的会话会当「老会话」混进我的列表；`rename` 也走 `_authorize`，老会话改名顺手补建 store 行。
- `preflight(strict=True)` 在网络自检之前；Qdrant / TEI 不可达就拒绝启动，不静默降级。

## 4. 编码规范与反模式

**规范**

- 中文 docstring / 注释 / commit message；docstring 用 Google convention，以「。」结尾。
- 行宽 100；`ruff` 规则集 `E/F/I/D/ANN/UP`，`ignore=["D415"]`；`tests/**` 免 `ANN` / `D`。
- 新代码必须带完整类型注解；`mypy strict`。存量 mypy 未清，**不要扩大存量**。
- 模块导入写绝对路径：`from src.xxx import ...`；模块入口用 `python -m src.xxx`。
- 外部客户端统一契约：返回结构必须校验到“不会静默错位”；只对 429 / 5xx / 网络错误重试，4xx 与结构异常立即失败；对外只抛本模块的 `Error` 类型。
- 测试用 `unittest.TestCase`，不引 pytest / pytest-archon；新增测试必须离线可跑，不依赖 Qdrant / TEI 是否启动。
- 改并发或资源释放路径时，**先证明新测试在旧代码下会失败**，再修。
- 测试若 patch `pipeline` 的语料缓存，必须同时 patch `_bm25_cache`，否则 BM25 会跨测试文件残留旧语料。

**当前例外**

`src/ingestion/` 的注释与 docstring 已于 2026-11-27 由用户主动清空，正由用户手写重写。看到 `ruff` 报 `D100/D101/D103/D104` 属预期，**不要自动补写通用 docstring，也不要因此改代码逻辑**。

**反模式（看到就停）**

| 反模式 | 原因 |
|---|---|
| 用 LCEL `\|` 管道 / `BaseRetriever` / `create_agent` / `ToolNode` | 本系统是显式状态机，不是线性链或模型自主工具循环；会拆掉可归因性 |
| 在 `retrieval/` import `langchain*` / `langgraph` / `llama_index` | R20：检索算法是研究对象，必须零框架依赖 |
| 在线链 import `src.ingestion` | 在线运行时只从 Qdrant 读语料；离线链不得进入服务进程 |
| 在 `edges.py` / `graph.py` 写业务判断 | 决策属于节点；边只翻译 `decision` |
| 在 `generate` 之外写 `status` | 终态单写者；过程状态用 `pack` / `verdict` / `decision` |
| 把 `sources` / `evidence` 塞进 state | 派生值由 `response.to_response()` 出口现取 |
| 把 `expand` 与 `rewrite` 对调 | 两者救的失败形态不同；对“有文档但缺答案”改写是负收益 |
| 把多意图分解挪成图节点 | 会破坏 `len(tried) ≤ attempts` 契约，并把扩覆盖与分解混进同一计数器 |
| 用难集构造词（`另外，` / `；还有，` 等）当生产触发器 | 等于用测试数据生成规则解测试题，信息泄漏 |
| 重新引入 Markdown 表格渲染 / Batch B | 450 题 tier1 −3.56pp，生成侧 A/B 数值正确率无差异；已回退 |
| 在评测 / CLI 挂 checkpointer | state 会按 `thread_id` 累积，指标失真；只有服务层注入 |
| 把同 `thread_id` 锁改成阻塞排队 | 等锁请求占满线程池，持锁请求下一帧排不上队，会死锁 |
| 重建失败仍写 `index_meta.json` | 残缺集合会被 `check_fresh` 判为新鲜且健康；必须全部断言通过才落盘 |
| Qdrant / TEI 不可达时静默降级 | 后续失败会被误判成检索质量问题；启动必须 fail fast |
| 新增 `python-dotenv` | 配置由标准库解析；不引额外依赖 |

## 5. 工作流与边界限制

### 5.1 三条链、两道闸门

| 链 | 入口 | 依赖 | 用途 |
|---|---|---|---|
| 离线 | `python -m src.ingestion.*` | Qdrant + TEI | 一次性重建语料与索引 |
| 在线检索 | `retrieval.pipeline.retrieve()` | Qdrant + TEI | **闸门 1**：不经图、不经模型，单独复现检索问题 |
| 编排 | `agents.run.run()` / `stream()` | + LLM | **闸门 2**：不经服务、不经前端，单独验证路由、工具循环与生成 |

分闸门的目的：检索错了和生成错了必须能分开定位。不要让所有验证都从 `POST /api/chat` 开始。

### 5.2 改动纪律

| 改什么 | 必须做什么 | 证据落到哪 |
|---|---|---|
| `retrieval/` | 重跑 `evals.retrieval_eval`，记录改动前后四档 recall / strict / MRR | `data/eval/reports/retrieval_eval.md` / `.json` |
| `ingestion/chunking.py` | 重跑切分 12 项断言 + 450 题；改切分参数还要重跑归因 | `chunks_report.md`、`chunk_attribution.md` |
| `ingestion/loaders.py` | 重跑加载 14 项断言；若正文变化，继续重跑切分与索引 | `load_report.md` |
| 提示词 | 跑 `tests/test_prompts.py`；启动时 `prompts.validate()` 会校验占位符契约 | `prompt_sha` 进 `meta` |
| 图拓扑 / 节点 | 跑全量测试 + stub 跑一条完整路径（`python -m src.agents.run ... --stream`） | 测试与 `trace` |
| 服务并发 / 锁 | 先写能复现旧缺陷的测试，再修；验证断连、重建失败等路径 | `tests/test_service.py` |
| 多意图分解 | 重跑 `evals.decomposition_eval`，同时看合并题、全难集、450 题零回归 | `decomposition_eval.md` |

**通用规则**

- 分档验证每档只改一处（R02）；被证伪的方案留记录，不删。
- 改检索链必须重跑 450 题，不能只跑单题“看起来对了”。
- 改 `QDRANT_COLLECTION` 或索引配置必须重建索引；`indexer` 会 drop 重建。
- `chunks.jsonl`、报告、预览统一 UTF-8 + LF。Windows `core.autocrlf=true` 且无 `.gitattributes`，批量改行尾会让 `chunks_sha256` 变、索引被判不新鲜。
- `index_meta.json` 只在全部断言通过后落盘。

### 5.3 冻结与不可动项

- `retrieval/` 已冻结：零框架依赖；非明确指示不改。
- `ingestion/chunking.py` 已冻结：`TARGET_CHARS=400`、`MAX_CHARS=600`、`HARD_MAX=630`、`MIN_CHARS=150`、`DUP_GRAM_FREQ_CAP=60` 都是 450 题标定值；改切分必须重跑并记录前后数字。
- `DUP_GRAM_FREQ_CAP=60` **不是性能优化，是检索参数，不要当 bug 删掉**。删掉会让语义上更正确的近重复判据反而降低召回。
- 产品检索实际走 `exact=True` 全量扫描；HNSW 已建立但只用于 `--ann` 规模化实验。不要声称产品走 ANN。
- `docs/` 已 gitignore、内容滞后，**不可作为事实依据**；设计真源是 `CLAUDE.md` 与代码。
- 原始 PDF 不进仓库；抽取后的 chunk 清单进仓库。`static/recap.html` 与 `.workbuddy/` 保持本地未跟踪。

### 5.4 外部依赖与声明边界

- Qdrant（`6333` REST / `6334` gRPC）、TEI（`11435` embed / `11436` rerank）由本机容器提供，**机器重启后不会自动起**。跑检索或服务前先 `python -m src.service.health`。
- 代理靠环境 `NO_PROXY=localhost,127.0.0.1`，代码不处理代理。
- 默认 `LLM_PROVIDER=stub`。引用真模型指标时必须写明渠道、模型名、题数与样本口径；不要把 30 题试点、40 题端到端、100 题生成评测混成同一个数。
- LLM 判据的 cov / any 两个口径必须一起报；只报通过的那个等于让结论可被任意摆布。
- 小样本（n<30）系统性偏乐观，不要据此下结论。
- 所有否证结论只对“100 份制度文档 + 63% 近重复 + bge-m3 / bge-reranker-v2-m3 + 450 题 doc_recall@5”成立；换语料、模型或口径必须重测。
- 项目范围是单语料、单工具、显式编排。不要加多智能体分工、Plan-and-Execute、CrewAI / AutoGen / OpenAI Agents SDK；问题不是“不会规划”，是“判据看不出失败在哪”，换范式会拆掉可归因性这一核心资产。

### 5.5 开工顺序

1. 读本文件；涉及设计取舍再看 `PROJECT_MAP.md`，不要从 `docs/` 找真源。
2. `conda activate Agentic-RAG`，设置 UTF-8 环境变量。
3. `python scripts/check_deps.py` + `python -m unittest discover -s tests -t tests`，先确认基线。
4. 需要检索 / 服务时先 `python -m src.service.health`；容器没起就不要往下猜。
5. 改最小一处，按 5.2 的闸门验证，记录数字；不要先改一堆再一起跑。
