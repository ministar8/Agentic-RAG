# CLAUDE.md

> Claude Code 的项目记忆文件。优先级：**代码 > 本文件 > README.md / PROJECT_MAP.md / HANDOFF.md**。
> README 是项目叙事，PROJECT_MAP 是答辩档案，HANDOFF 是交接快照；它们都不能替代代码事实。
> `docs/` 是本地历史草稿，已 gitignore，**不要读取、不要引用**。

## 1. 项目概览

本科毕业设计：面向银行对公账户运营制度的问答系统。在线编排只有 `src/agents/`：
意图路由 + `create_agent` 工具循环；模型自主决定是否检索、检索几次。
历史五节点 workflow 与评测复现脚本已删除，相关实验报告保留为历史证据，不在请求路径。

**数据现状**

- 语料：100 份制度 PDF（265 页，约 25 万字），`bank-rag-benchmark`，CC BY 4.0。
- 离线产物：100 份 Markdown → 491 块 → Qdrant `bank_chunks_v1`，491 点 / 1024 维 / Cosine。
- 语料高度模板化：78 组近重复、310 块（约 63%）。
- 题库：官方 450 题 + 难集 100 题。
- 最新 `retrieval_eval` 报告：tier1 **0.7642** / tier2 **0.7919** / tier3 **0.8021** /
  tier4 **0.8204**、strict **0.5844**、MRR **0.9059**、U05 降权 **0.8339**。
- 历史报告中还有 0.8335 / 0.9071 等更早跑次；引用时必须注明报告与日期，不能混为同一基线。

**技术栈**

| 层 | 选型 | 硬约束 |
|---|---|---|
| 环境 | Python 3.12.16，conda `Agentic-RAG` | PATH 上的 Python 可能不是项目环境 |
| 编排 | LangGraph 1.2.20 + langchain 1.5.2 | 模型自主 tool-calling；工具只能看到 `query` |
| 组件 | LangChain Core 1.8.5 | 自实现 `BaseChatModel`；不用 LCEL / `BaseRetriever` |
| 检索 | 零框架，`src/retrieval/` | 六步链；公开异步入口 `arun_chain` / `aretrieve` |
| 向量库 | Qdrant 1.20，`bank_chunks_v1` | 491 点 / 1024 维；HNSW `m=16`、`ef_construct=100` |
| 向量 / 重排 | TEI bge-m3 `11435` / bge-reranker-v2-m3 `11436` | 外部容器，不保证在跑；fail fast |
| 服务 | FastAPI + uvicorn | 8 个路由；`POST /api/chat` 走 SSE |
| 前端 | 纯 HTML / CSS / JS | 无构建、无 CDN |
| 配置 | `.env` + 标准库解析 | 不引 `python-dotenv`；密钥只放 `.env.local` |

**当前状态**

- 默认 `LLM_PROVIDER=stub`；真模型三渠道（aliyun / deepseek / xiaomi）已打通并做过 40 题端到端实测。
- 最近的类型契约整理与异步回调修复后，尚未重跑付费真模型端到端评测。
- `mypy src` 已零错误；515 项离线测试、Ruff、check_deps 均通过。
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
python -m unittest discover -s tests -t tests   # 515 项，全离线
ruff check .
ruff format --check .
mypy src                                       # 当前零错误
```

**外部服务与启动**

```powershell
$env:NO_PROXY = "localhost,127.0.0.1"
python -m src.service.health
python -m src.service.health --probe-llm         # 会发真实请求，可能计费
python -m src.service.main --host 127.0.0.1 --port 8000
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
│   ├── service/              main / routes / chat / session_service / session_access /
│   │                         contracts / errors / health / store
│   └── memory/               checkpoint 读投影（long_term/ 为空占位）
├── evals/                    11 个 Python 文件，2663 行
├── scripts/                  check_deps.py + 数据运维脚本
├── data/                     external / corpus / index / eval
├── static/                   纯 HTML 前端
└── tests/                    38 个 Python 文件，515 个测试方法
```

当前 `src/` 共 61 个 Python 文件、9866 行；`data/eval/reports/` 有 32 份 Markdown 报告。

**依赖方向**

```text
ingestion/ ──写入──→ infra.vectorstore
retrieval/ ──→ ports + context；bootstrap 组合 infra adapters
agents/    ──→ tools.agent_tools ──→ retrieval.chain
agents/    ──→ infra.llm / checkpointer / prompts
service/   ──→ agents.run / memory.sessions / infra
evals/     ──→ infra + retrieval + ingestion（仅开发期）
```

`check_deps.py` 检查 77 个在线链文件、13 个 retrieval 文件，强制五条边界：
在线链禁 ingestion；retrieval 零框架且禁上层；infra 禁上层；共用客户端归 infra；
retrieval 策略禁直接 import infra（bootstrap/pipeline 例外）；agents 禁 service。

离线交接使用 `ChunksMeta` / `ChunkRecord` TypedDict；`load_chunks` 在文件边界校验字段、
类型、块数、指纹与溯源行号。文本指纹统一经 universal newlines 归一，避免 Git 换行转换
造成「内容未变但索引过期」的误判。

## 4. 核心契约

### 4.1 检索

```text
归一 → 双路召回（向量 + BM25）→ RRF → 混合重排 → 条件化版本过滤 → 模板降权 + 分组打包
```

公开入口：

```python
arun_chain(query, *, tier=1, top_k=5, exact=True, measure=False, ...) -> EvidencePack
aretrieve(query, *, top_k=5, exact=True, group_docs=None, ...) -> EvidencePack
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

### 4.5 服务与会话

8 个路由：`POST /api/chat`、`GET /api/models`、`GET /api/health`、
`POST/GET /api/sessions`、`GET/PATCH/DELETE /api/sessions/{thread_id}`。

- `ChatService`：先占用再归属裁决、登记、Agent 执行、响应投影。
- `SessionService`：会话 CRUD、checkpoint 投影、删除流程。
- `session_access.authorize_session` 是归属裁决唯一入口；占用锁是进程内 `set + Lock`。
- SSE 帧：`delta:{text}`、`done:ChatResponse`、`error:{type,message,request_id}`。
- 消息 / 证据 / trace 只在 checkpoint；标题 / 归属 / 时间在 `sessions` 表。
- 删除顺序：先占用再授权，先 checkpoint 再元数据；不支持删除或忙会话时失败，不破坏元数据。
- 会话列表当前仍全量扫描 checkpoint 与 store，`limit` 只截断返回；规模化优化需改存储投影。
- checkpointer 生产服务固定使用 `sqlite`，持久化到 `data/sessions.db`；`memory` 仅测试显式使用，多 worker 仍需换 PostgreSQL，见 `DESIGN-PG-CHECKPOINTER.md`。

## 5. 编码规范与反模式

**规范**

- 中文 docstring / 注释 / commit message；Google convention，以「。」结尾。
- 行宽 100；Ruff 规则 `E/F/I/D/ANN/UP`，忽略 `D415`；tests 免 `ANN` / `D`。
- 新代码完整类型注解；`mypy strict` 当前已零错误，不要引入回退。
- 模块导入用绝对路径；入口用 `python -m src.xxx`。
- 外部客户端返回结构必须校验；429 / 5xx / 网络错误才重试，4xx 与结构异常立即失败。
- 测试用 `unittest`，不引 pytest；新增测试必须离线可跑。
- 生产依赖只在 `service.main` lifespan 与 `retrieval.bootstrap` 组合。

**反模式**

| 反模式 | 原因 |
|---|---|
| 在 `retrieval/` import LangChain / LangGraph | 检索算法必须零框架、可独立评测 |
| 在线链 import `src.ingestion` | 离线数据不能进入服务进程 |
| 给工具增加 `top_k` / 档位 / 降权参数 | 模型可调参，450 题不可比 |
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
| `retrieval/` | 先获明确批准；重跑 450 题并记录四档 recall / strict / MRR |
| `ingestion/chunking.py` | 重跑切分断言 + 450 题；改参数还要重建索引 |
| `ingestion/loaders.py` | 重跑加载断言；正文变化时继续重跑切分与索引 |
| 提示词 | 跑 `tests/prompts/test_prompts.py`；检查 `prompt_sha` |
| 图拓扑 / 节点 / Tool / State | 全量测试 + stub 完整路径 + API 键集断言 |
| 服务并发 / 锁 | 先写能复现旧缺陷的测试，再修 |
| 只改类型 | 保持运行时行为不变；全量测试 + Ruff + check_deps + mypy |

**通用规则**

- 分档验证每档只改一处；被证伪方案留记录、不删。
- 改检索链必须重跑 450 题，不能只看单题。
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
- Qdrant `6333/6334`、TEI `11435/11436` 由本机容器提供，机器重启后不会自动起。
- 本地 TEI 客户端关闭环境代理；Qdrant 沿用客户端默认策略，本地访问配 `NO_PROXY`。公网 LLM 当前也关闭环境代理，代理出网需显式调整。
- 所有否证结论只适用于当前 100 份语料、63% 近重复块与当前评测口径。
- 当前范围是单语料、单工具、模型驱动编排；不加多智能体角色扮演或第二套 Agent 框架。
