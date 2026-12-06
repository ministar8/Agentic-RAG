# Agentic RAG · 制度类知识问答系统

> ⚠️ **2026-11-28 编排层已收敛**：服务走 **模型驱动**（意图路由 + `create_agent`，
> 见 `docs/ARCHITECTURE-AGENT.md`）；历史五节点判据编排 `src/workflow/` **已删除**，
> 不再保留为对照实现。本文第 2 章「编排」与状态表中相关行已按此更新。

> 本科毕业设计。目标是用 **LangChain 组件 + LangGraph 编排 + RAG 工具**实现一个**自纠正**的检索增强生成系统。
>
> 领域：对公账户运营制度问答。数据：**bank-rag-benchmark**（100 份制度 PDF / 450 条标注案例，CC BY 4.0）。

**当前状态（2026-12-06）**：离线链、六步检索链、基础设施层、模型驱动编排层、工具封装、
提示词体系、会话记忆、双 Token JWT 鉴权、FastAPI 服务与 React 前端、单元测试**均已实现**；两套评测题库已生成。
**编排已收敛为 `src/agents/`**：意图路由 + `create_agent`，模型自主决定是否检索、检索几次；
历史五节点判据编排已删除，相关实验报告保留为历史证据，复现脚本不再保留。
**默认仍为 stub**，但**真模型路径已实测打通**：端到端 40 题（经服务与 SSE）零错误、
引用越界 1/40、平均 32.0s（TTFT 13.6s，p90 46.9s）、覆盖率 0.622，
生成侧 100 题引用合法率 100%、引用覆盖率留出集 0.600。
上述真模型结果早于最近的类型契约整理、messages 上下文裁剪、路由 Structured Output 与异步回调修复，尚未重跑。
当前工程闸门：**723 项离线测试、`mypy src scripts` 零错误、Ruff、check_deps 均通过**。

> ✅ **Batch B 已回退（2026-11-27）**：表格渲染在 450 题上 tier1 −3.56pp，生成侧 12 题 A/B
> 数值正确率无差异（见 `data/eval/reports/table_render_ab.md`），因此撤掉接线、重建回扁平行语料。
> 该次历史跑次为 491 块 / 1024 维，tier4 **0.8204**、strict 0.5844、MRR 0.9071、U05 0.8335。
> 当前 `retrieval_eval.md/.json` 的最新跑次为 tier1 **0.7642** / tier2 **0.7919** /
> tier3 **0.8021** / tier4 **0.8204**、strict **0.5844**、MRR **0.9059**、U05 **0.8339**。
> 引用指标时必须注明报告与跑次，不能把历史数字混为同一基线。
> ⚠️ **外部服务不保证在跑**：Qdrant `6333/6334`、TEI embed `11435`、rerank `11436`
> 全部由本机容器提供，机器重启后不会自动起。用前先起容器再跑 `python -m src.services.health`。
> 服务启动会被 `preflight(strict=True)` 把关——容器没起就不接流量，这是刻意设计。

| 层 | 产出 | 状态 |
|---|---|---|
| 文档加载 | 100 个 Markdown + 指纹清单 | ✅ 14 项断言全过 |
| 切分 | 491 块 + 近重复标注（78 组 / 310 块） | ✅ 12 项断言全过 |
| 索引 | 491×1024 向量 + Qdrant 集合 | ✅ 13 项断言全过 |
| 检索链 | 六步 + 证据包 + 分档评测 + 多意图分解（`src/retrieval/`，13 文件） | ✅ 最新报告 tier4 0.8204；难集另 +1.60pp |
| 基础设施 | `src/infra/`（10 文件：配置 / 日志 / 安全鉴权 / adapters / embeddings / reranker / vectorstore / llm / checkpointer） | ✅ 完成；类型零错误 |
| 编排与工具 | `src/agents/`（15 文件）+ `src/tools/`：意图路由、Structured Output、`create_agent` 工具循环、流式、出口投影 | ✅ stub 闸门通过 |
| 提示词 | `src/prompts/`：answer + 2 个共享片段（domain / history）+ `prompt_sha` 溯源；assess / rewrite 为归档 | ✅ 完成 |
| 会话记忆 | `src/memory/sessions.py`：checkpoint 读投影 + 3 轮侧栏窗口；模型上下文最近 3 轮 | ✅ 短期完成 |
| 评测数据 | `benches/bench_450.jsonl`（450）+ `benches/bench_hard.jsonl`（100，规则扰动） | ✅ 已生成，可复现 |
| 服务 / 前端 | 三层：`src/api/`（routes / deps / sse / contracts / errors）、`src/services/`（chat / sessions / auth / access / run_control / health / models / errors / dto / threads）、`src/stores/`（sessions / runs / users）+ `src/main.py` 组合根；15 个路由、JWT 双 Token 鉴权、SSE、运行取消、会话 CRUD、统一异常、健康自检 | ✅ stub 下验通 |
| 单元测试 | `tests/`：45 个 Python 文件 | ✅ **723 项全过**（约 15 秒，不联网） |
| 类型检查 | `mypy src scripts` | ✅ **81 个源文件零错误** |
| 生成（真模型） | 请求带 `channel_id` + `model`，或 `LLM_PROVIDER=openai` + `.env.local` | ✅ 三渠道可用（aliyun / deepseek / xiaomi）；默认 provider 仍 stub |
| 生成侧评测 | `evals/graph_eval.py`：引用合法率 / 无引用断言 / hedging / 答案长度 | ✅ 100 题实测（10 试点 + 20 开发 + 80 留出），引用合法率 100%、覆盖率 0.553/0.617/0.600 |
| 端到端真模型 | `evals/e2e_probe.py`：FastAPI + LangGraph + SSE 全链路；完整保存 evidence/trace/meta/query/verdict 与 SSE error，默认单请求超时 600 秒 | ✅ 40 题零错误、越界 1/40、32.0s / TTFT 13.6s（`graph_eval_end_to_end.md`） |
| 自纠正 | 历史判据（heuristic / llm）+ `expand` 回边 | ⛔ **已随 workflow 删除**；实验报告保留，复现脚本已清理 |
| 自纠正判据研究 | 检索侧历史实验 + 生成侧 `graph_eval.py` | ⛔ **启发式两条路线均被否证**；历史报告保留，一次性脚本已清理 |
| 多意图/多地域分解 | `retrieval/decompose.py` + `evals/decomposition_eval.py` | ✅ **已接线**：合并题 +6.40pp、难集 +1.60pp、450 题零回归；显式多地域按地域并发拆分 |

---

## 定位

**Agentic RAG 的 Corrective RAG（自纠正）分支**，编排是**模型驱动**的：意图路由只做三分类，是否检索、检索几次由 `create_agent` 里的模型自己决定，失败形态靠事后工具调用记录（`trace`）归因，而不是事前判据。
可复现性不靠「把决策收回编排层」，而靠两件更硬的事：**检索链参数冻结**、**工具签名只有 `query`**——模型拿不到 `top_k` / 档位 / 降权系数，没法在题与题之间调参，450 题才可比。

**三者的关系**：LangChain 提供模型、消息与 Tool 契约；LangGraph 负责外层图、状态归并与
`create_agent` 子图执行；RAG 检索链是 agent 的一个工具，`tools/agent_tools` →
`retrieval.chain.aretrieve()`，**调用权在模型**。检索链零框架，可独立评测、整体替换。

## 技术栈

环境：Anaconda `Agentic-RAG`，Python 3.12.16。依赖范围见 `requirements.txt`：

```
numpy>=2.0,<3              qdrant-client>=1.12,<2
pypdf>=5.0,<8              openpyxl>=3.1,<4
langgraph==1.2.20          langchain==1.5.2
langchain-core==1.8.5      langgraph-checkpoint-sqlite>=3.1,<4
fastapi>=0.162,<1          uvicorn>=0.54,<1
httpx>=0.28,<1
```

端点、端口、超时、模型参数从 `.env` 读取（模板 `.env.example`，38 个键），
由 `src/infra/settings.py` 用标准库解析，不引 `python-dotenv`；密钥放 `.env.local`。
本地 TEI 客户端显式关闭环境代理；Qdrant 沿用客户端默认代理策略，本地访问应设置
`NO_PROXY=localhost,127.0.0.1`。公网 LLM 客户端当前也关闭环境代理，需要代理出网的部署
必须显式调整 `trust_env` 或传入 proxy。

| 层 | 选型 | 边界 | 现状 |
|---|---|---|---|
| 组件 | LangChain Core 1.8.5 | `BaseChatModel` / Message / `StructuredTool`，不进 `retrieval/`；不用 LCEL / `BaseRetriever` |
| 控制流 | LangGraph 1.2.20 + `create_agent` | 节点、条件边、reducer、checkpointer；工具调用权归模型 |
| 检索 | 零框架 | 六步链、`retrieval/` 零框架依赖，封装成一个 `StructuredTool` |
| 模型 | 自实现 OpenAI 兼容 `BaseChatModel` | 原生 `_agenerate` / `_astream`；429/5xx/网络重试，4xx 不重试 |
| 会话状态 | LangGraph checkpointer | `sqlite`（服务默认，重启不丢）；`memory` 仅测试显式使用；模型只读最近 3 轮，checkpoint 全量保存 |
| 服务 | FastAPI + uvicorn | 15 个路由；HS256 双 Token JWT 鉴权 + SSE + 静态页；`AuthService` / `ChatService` / `SessionService` 分层 |
| 前端 | React + Ant Design（`frontend/`）+ 自动 Mock 回退 | Vite 构建到 `frontend/dist/`；有后端走 `/api`，无后端用本地 Mock；登录后使用制度问答，支持停止生成与历史条款引用；无 CDN |

## 目录

```
Agentic-RAG/
├── pyproject.toml           ruff + mypy 配置
├── .pre-commit-config.yaml  提交闸门：ruff check --fix / ruff format / check_deps
├── .env.example             配置模板（复制为 .env 生效；.env / .env.local 不进仓库）
├── docs/                    架构与项目说明（PROJECT_MAP.md · ARCHITECTURE-AGENT.md · 架构图）
├── src/
│   ├── infra/               10 文件：配置 / 日志 / security / adapters / embeddings / reranker / vectorstore / llm / checkpointer
│   ├── ingestion/           6 文件：加载 → 切分 → 校验 → 索引
│   ├── retrieval/           13 文件：contracts / ports / context / corpus / bootstrap / 六步策略
│   ├── tools/               agent_tools.py + contracts.py（唯一 `rag_search`）
│   ├── agents/              contracts / schemas / messages / router / prompt /
│   │                         route_node / policy_node / finalize_node / nodes / graph /
│   │                         response / run / metrics
│   ├── prompts/             answer.md / rewrite.md / assess.md + _partials/
│   ├── api/                 6 文件：routes / deps / sse / contracts / errors（HTTP 层）
│   ├── services/            11 文件：auth / chat / sessions / access / run_control /
│   │                         health / models / errors / dto / threads（用例与事务）
│   ├── stores/              4 文件：sessions / runs / users（只管 SQL）
│   └── memory/              sessions.py（checkpoint 读投影）+ long_term/（占位）
├── evals/                   11 个 Python 文件（评测/数据生成，不进服务进程）
├── data/eval/               benches/（题库）+ reports/（32 份报告）
├── scripts/                 check_deps.py + audit_md.py
├── frontend/                React + Ant Design 源码（Vite MPA）
│   ├── advisor/             `/advisor` 入口
│   ├── dist/                Vite 构建产物（gitignored，由 FastAPI 托管）
│   ├── public/              mock-api.js · favicon.svg
│   └── src/                 pages / features / api / shared
└── tests/                   45 个 Python 文件，723 个测试方法
```

`src/main.py` 是组合根（唯一同时 import 三层的地方）；入口 `python -m src.main`。

当前 `frontend/` 是“账户通”对公账户制度问答前端（构建产物输出到 `frontend/dist/`）：首页展示 6 个账户产品与办理详情及登录/注册入口，
`/advisor` 需登录后使用，提供制度问答、快捷提问、流式输出、停止生成和条款引用抽屉（刷新后历史消息同样支持条款原文抽屉）；只保留 `/`、`/advisor` 两个页面入口。
默认按同源方式部署：FastAPI 在 `/` 托管 `frontend/dist/`，前端请求同一来源的 `/api/*`，不需要 CORS 或代理。
`mock-api.js` 会探测 `GET /api/models`：后端可用时走真实接口；后端未启动、或页面由纯静态服务器托管时，
自动回退为浏览器内 Mock（会话与登录演示状态存 `localStorage`）。
可用 `?api=real` / `?api=mock` 强制切换，`?api=` 优先于自动探测。
产品目录没有后端接口，6 个产品的数据在 `frontend/src/data/products.ts`，两种模式共用。
前端源码在 `frontend/`，`npm run build` 输出到 `frontend/dist/`；`mock-api.js`、`favicon.svg` 位于 `frontend/public/`，
由 Vite 随构建复制，不要直接改 `frontend/dist/assets/` 下的哈希产物。

**依赖方向**（由 `scripts/check_deps.py` 静态检查，70 个在线链文件、13 个 retrieval 文件）：

```
ingestion/ ──写入──→ infra.vectorstore
retrieval/ ──→ ports + context；bootstrap/pipeline 组合 infra adapters
agents/    ──→ tools.agent_tools ──→ retrieval.chain.aretrieve()
agents/    ──→ infra.llm / infra.checkpointer / prompts
api/       ──→ services（HTTP 细节只在这一层）
services/  ──→ agents.run / memory.sessions / stores / infra
stores/    ──→ sqlite（不 import services / api）
evals/     ──→ infra + retrieval + ingestion（仅开发期）
```

硬约束：`retrieval/` 不 import 框架、上层包或 `ingestion/`；策略模块不直接 import infra，
具体实现只在 `bootstrap` / `pipeline` 组合；`infra/` 不反向依赖上层；
`services`/`stores` 不 import `api`，领域异常不带 `status_code`（映射只在 `api/errors.py`）。

## 文档

> `docs/` 是本地历史草稿，已 gitignore，内容滞后于代码，**不可作为事实依据**。
> 当前设计真源是代码、`docs/PROJECT_MAP.md` 与 `docs/ARCHITECTURE-AGENT.md`；本文不再维护历史草稿清单。

## 核心设计要点

**检索链公开异步入口**：`arun_chain(...)` 与 `aretrieve(...) -> EvidencePack`，实现位于 `retrieval/chain.py`。
上层拿不到中间候选池，链路可整体替换、独立评测。**产品入口默认启用文档分组证据包**：
此时 `top_k` 是 Stage 1 候选块数，最终 evidence 条数由 `group_docs` 与 token 预算决定；
若入选文档是明确声明只补充某主规程的补充通知，会额外补齐该主规程，`group_docs` 仍只限制直接召回文档；
归一后无检索价值时返回空包并置 `query_status="empty_query"`。

**分档验证，每档只改一处**（R02）：语义路 → +关键词路+RRF → +混合重排 → +条件化版本过滤，
产品配置再叠模板降权。最新 `retrieval_eval` 跑次为 **0.7642 → 0.7919 → 0.8021 → 0.8204 → 0.8339**。

被证伪的方案也留记录、不删：重排接管排序 **−0.4pp**、相对阈值 **−3.9pp**（出处：`src/retrieval/fuse.py` 的 `RERANK_BLEND_ALPHA` 与 `arerank_stage` 注释）；一刀切版本过滤 −3.5pp、关键词路加宽召回 −0.21pp（⚠️ 这两项目前**只记在本机 `docs/01`，已提交文件里无留痕**，待补进评测报告）。

**失败可归因**（已实现）：每个失败题落到互斥标签——`QUERY_LOST` / `RECALL_MISS` /
`WRONG_VERSION` / `FUSE_LOST` / `RERANK_LOST` / `PACK_LOST`。最新报告中档 4 为：
OK **859**、`RERANK_LOST` **168**、`RECALL_MISS` **58**、`WRONG_VERSION` **16**、`QUERY_LOST` **3**。

> 📌 **2026-11-12 重跑记录**：环境恢复后重跑 450 题，四档 recall 与 strict **全精度逐位复现**
> （0.7635 / 0.7867 / 0.7999 / 0.8204，降权后 0.8321），证明检索链的 ruff 清理未改变行为。
> MRR 有 +0.15pp 级差异（重排服务端 ~1e-3 分数抖动改变了 top-5 内部名次；recall@5 是集合度量故不受影响），按 R10 的 <1pp 噪声口径不作结论。
> **归因表已修正**：旧报告的 OK 数（档 4 为 901）与它自身的 recall 不自洽，且档 3 的 OK 低于档 2 却 recall 更高；
> 重跑后 OK 随档位单调上升（797→824→835→859），与 recall 走势一致。已验证当前评测确定且自洽
> （同批题连跑两遍结果全等，OK 数 == 逐题命中和，`pack` 集合恒等于 `top5`）。旧归因数字不可再引用。

> 🔧 **2026-11-12 评审后修复记录（C1 → H2 → H1，逐条重跑评测归因）**
>
> | 修复 | 内容 | 评测影响 |
> |---|---|---|
> | **C1** | `normalize._strip_edge_fillers` 的受保护词判定移入循环每轮重算。原实现只算一次，剥掉「请问」后继续剥领域词：「请问介绍信怎么开立」→「信怎么开立」、「麻烦解释一下解释权」→「权」 | 四档全部逐位不变。**题库 0/550 题触发**——基准对「礼貌前缀+受保护领域词」零覆盖 |
> | **H2** | `_EVENT_VERBS` 补 开立/开设/变更/修改/销户/注销/撤销/关闭，与 `ALIAS_GROUPS` 同步。原实现让「开户」判 current 而「开立」判 historical，同义问法翻转版本过滤 | recall/strict/归因不变。仅 2 题 time_mode 改变，其应命中文档全为现行有效，故方向正确但未改 top-5 |
> | **H1** | `vectorstore.search` 取回后按 `(-score, chunk_id)` 排序再赋 rank。原实现依赖 Qdrant 返回序，同分三块曾以 A79/A78/A77 降序返回，rank 进 RRF 后融合分漂移 | 档2 recall **+0.111pp**、strict **+0.222pp**；降权后档4 **0.8321 → 0.8328** |
>
> **该批基线：450 题 recall@5 = 0.8328**（档1–4：0.7635 / 0.7878 / 0.7999 / 0.8204，产品配置再叠 U05 降权）。
> 后续 H4 修复 + 重建索引后为 **0.8335**，见下方记录。
> H1 的归因依据：**档2 `use_rerank=False` 不调重排服务**，无服务端抖动，其变化可完全归因于该修复。
> **按 R10（<1pp 不作结论），以上增益均在噪声区，不声称显著提升**；H1 的价值是确定性——rank 成为 `(score, chunk_id)` 的纯函数。
> 该批新增 25 项回归测试（`test_normalize.py` 18 项 + `test_vectorstore.py` 7 项）。
>
> ✅ **H4 已修 + 索引已重建**（2026-11-12）：`read_md` 改为逐行记录绝对行号（与 `body`/`pages` 平行的数组），
> `make_chunks` 用 `line_nums[s]` / `line_nums[e-1]`，不再用「首行行号 + 下标」推算——页标记行被剔除后该推算会错位。
> 重跑切分 12/12 断言全过，**491 块数与块文本 0 变化**，只有 `line_start`(391 块) 与 `line_end`(491 块) 修正；
> 重建索引 13/13 断言全过（491 点 / 1024 维 / HNSW 491/491）。该批新增 4 项测试并验证区分度。
>
> **重建后基线：recall@5 = 0.8335**（档1–4：0.7653 / 0.7911 / 0.8003 / 0.8197）。
> 行号不在 `PAYLOAD_FIELDS` 里，已逐字段核对**全部 13 个 payload 字段与重建前逐字相同**，
> 故检索输入未变；观测到的 <1pp 差异来自重编码数值抖动与重排服务端 ~1e-3 抖动，按 R10 不作结论。
>
> 📌 **更正**：先前「chunks.jsonl 标签与当前算法不同源」的说法**有误**，是临时探针的 bug
> （分组用了 `parent[i]` 而非 `find(i)`，路径压缩后非根节点被错分）。用生产函数复核：
> `dup_group` 非空性、`is_template`、同组关系全部 0 不一致，分组数 78 双方相同——**产物本来就同源，无漂移**。
> C2 扫描结论不受影响（只依赖 `dup_group` 非空性，且报告由生产函数独立复现）。
>
> ✅ **M1 / M2 已修**（评审 Medium 级）：
> **M1** `StubChat.calls` 是只写不读的累积列表，而 `get_chat_model` 带 `@cache`、
> 实例跨请求跨线程复用，stub 又是默认 provider → 长跑服务必然内存泄漏。
> 该字段全仓库无消费方，直接删除，StubChat 变为无状态（同时消除共享可变状态）。
> **M2** `prompts.validate()` 的 docstring 声称「service lifespan 调用」，实际只有测试调，
> 启动期提示词契约闸门形同不存在。已接进 lifespan，放在网络自检之前（本地校验先失败）。
> 两项各补测试并验证区分度，该批新增 6 项。
>
> ✅ **M5 / M6 已修**（infra 客户端契约）：
> **M5** `reranker` 回填分数时未校验 `index` 是 `0..n-1` 的排列——负数走 Python 负索引写错槽、
> 重复/缺失留默认 0.0、浮点被 `int()` 截断、NaN 照收，**全部静默污染排序**。
> 现按「不越界 + 不重复 + 有限值」校验（条数已相等，故等价于完整排列）。
> **M6** `embeddings` 重试不分类：HTTP 400 也重试 3 次（与 `llm.py` 的「4xx 不重试」相反），
> 读阶段超时抛裸 `TimeoutError` 绕过错误契约，非 JSON/行长不齐抛裸 `JSONDecodeError`/`ValueError`。
> 现沿用 `llm.py` 的 `_Transient` 惯例：429/5xx/网络与读超时可重试，4xx 与结构异常立即失败，
> 对外一律 `EmbeddingError`。两项各补测试并验证区分度，新增 20 项。
>
> ✅ **链路一致性整理（答辩前审查）**：修正「六步」名实不符（原列的「增强」是链内死路径，
> 已移除；实际执行的「降权」补进六步）、`rag_search` 声称「由图的配置固定」
> 但无该配置路径、`decision` 的死值 `end`、`meta.retrieval_tier` 声明未写、
> 10 处指向不可信 `docs/` 的设计真源引用，以及若干陈旧文字与两处冗余代码。
>
> ✅ **溯源与过滤可见性已补齐**：evidence 现在恒定带 `chunk_id` 与 `page_start`
> （原先只有评测模式才有 chunk_id，产品路径的引用无法定位到块），
> 出口新增 `query`（含 `clues` / `filters_applied`），`meta.retrieval_tier` 已接线。
> **可溯源由此从文档级升到段落级，条件化版本过滤在产品面可直接观察**：
> 现行类查询显示「仅 现行有效」，历史类显示「未施加（问历史时点）」。
> 该批新增 8 项测试。⚠️ 前端渲染未实测（浏览器工具不可用）。
>
> ✅ **多意图与多地域分解已接线**：查询含子句边界的多意图标记
> （`另外/还有/以及/同时/顺带`）时拆成子查询分别检索；查询显式包含至少两个地域词时，
> 按地域拆分。多个子查询并发检索后**轮转合并**，总预算仍为 `top_k`，不增加模型工具调用次数。
> 放在 `retrieval/` 而非新增图节点：它是确定性检索策略，不是模型决策；放检索层才能
> 独立评测、保持工具签名只有一个 `query`，也不会把多意图拆分混进模型工具循环。
>
> **实测**（`reports/decomposition_eval.md`，免费、无 API）：
> 合并题 recall **0.6080 → 0.6720（+6.40pp）**，全难集 **0.7753 → 0.7913（+1.60pp）**；
> 触发器误触发 0、漏触发 0；**官方 450 题零回归**（触发 0 题，四档 recall/strict 逐位相同）。
> **轮转 > 配额 > RRF**：RRF 按两列表共现加分，而模板块在两个子查询里都出现反被强化；
> 轮转强制覆盖多样性且不依赖子查询顺序。
>
> ⚠️ **必须声明的局限**：① 触发器不用题库构造常量（那等于用测试数据的生成规则解
> 测试数据，是信息泄漏），但无标记的「那…呢」「还想问」仍可能漏；多地域拆分只覆盖显式地名。
> ② 官方 450 题不含合并题，收益约为 0，增益是**难集特定**的。
> ③ A 层 oracle 不是严格上界（切分片段与母题有末尾标点差异）。
>
> 🔬 **C2 已评估，刻意保留原实现**（不是待修 bug）：`mark_duplicates` 的 gram 频次上限
> 确实让 86 对真实 ≥90% 相似块未被判为近重复，但**删掉上限会让召回变差**——
> 450 题扫描：上限 40 → 0.8260、**60 → 0.8328（最优）**、80/100/150/250/无 → 0.8298（≥80 即饱和）。
> 机制：新纳入降权的 10 块所属文档出现在 72 题的应命中列表里，其中 5 题 recall 下降
> （如 VER-067 0.667→0.0）。模板化语料里正确答案本身就长得像模板，无差别降权把它们压出 top-5。
> **结论：语义正确的近重复判据 ≠ 最优降权判据。** 该上限已提为常量 `DUP_GRAM_FREQ_CAP`
> 并附标定注释；扫描可用 `python -m evals.dup_cap_scan` 重跑，报告见 `data/eval/reports/dup_cap_scan.md`。
> 按 R10，−0.30pp 落在噪声区，不断言显著退化，但可确定不是增益。
>
> ✅ **C3 已修**（`f57a99a`）：会话锁改为持有到 worker 真正结束。原实现在客户端断连时
> 提前放锁，孤儿 worker 仍在写 checkpoint，同会话新请求与之并发覆盖 → 静默丢轮次（真实 uvicorn 3/3 复现）。
> 已验证测试区分度（改回旧位置则测试失败），该批新增 3 项测试。
>
> ✅ **H3 已修**（`69b9952`）：断言未全过不再落盘 `index_meta`（报告仍写），
> `check_fresh` 与服务自检都改为核对集合**实际点数**而非只判非空——原实现下
> 重建中断留下的残缺集合（如 64/491 点）会被判为新鲜且健康。该批新增 13 项测试。
>
> ✅ **离线两批质量修复（2026-11-27，Batch B 已回退）**：
> **Batch A（加载层，保留）**：`version` 正则兼容 `2025版` / `2025-03版` / `V2.0-DRAFT`（原只认 `V` 开头，
> 21 份补充通知的版本号既不进 front matter、也随元数据块一起被删）；页眉横幅改为**整行锚定**
> （原按子串删，正文出现「安澜银行…」会被误删）；新增 `parse_front_matter` / `title_is_valid`
> 纯函数；加载断言 10 → 13 项。Batch A 只补元数据、不改可检索文本（100 份 md 正文哈希与 491 块文本 0 变化），
> 但 450 题里有 **194 题**的金文档属于这 21 份，版本字段直接参与 tier4 的版本过滤。
> **Batch B（表格渲染，已回退）**：曾新增 `src/ingestion/tables.py`，用 pypdf `layout` 模式保留列位置
> 把 145 条压平的表行重建成 Markdown 表格（字符多重集一致才替换），切分随之 491 → 541 块。
> 实测代价：450 题 tier4 0.8154（旧 0.8197）、**tier1 −3.56pp**；生成侧 12 题 × 2 组 A/B
> （同一批证据，只把表格折回扁平行）数值串召回 **0.6667 vs 0.6667**、逐题 **0 差异**
> （`reports/table_render_ab.md`）。结论：表结构没有带来答案收益，检索代价真实存在，故撤掉接线、
> `merge_short` 恢复 `MAX_CHARS`、删除 C11 与表格断言，重建回 **491 块**。
> 回退后 450 题：tier1 0.7644 / tier2 0.7919 / tier3 0.7977 / tier4 **0.8204**、strict 0.5844、
> MRR 0.9071、U05 降权 0.8335。`tables.py` 与 `test_tables.py` 已删除（2026-11-27），实验代码不留在
> 工作树；结论与数据见 `reports/batch_b_table_ablation.md`、`reports/table_render_ab.md`。

**编排**（模型驱动）：`route → policy / smalltalk / offtopic → finalize`。
`policy` 是 `create_agent` 子图，由模型自主决定是否调工具；工具输入只有 `query`，
同一轮最多检索 2 次，多次检索按 chunk_id 去重、rank 连续并返回累计证据。`route` 接收最近 3 轮问答上下文，
带 `tags=["nostream"]`，路由 JSON 不进答案流。policy 最终答案使用 `AnswerDraft` 结构化输出，
程序校验 `evidence_ranks` 并渲染引用；校验前不推 token，校验后通过 done 返回完整答案。
policy 未返回 `AnswerDraft` 或 rank 校验失败时，仅用已有消息做一次无检索结构化修复，不重新检索。
`AgentState` 只保存 `messages/turn/route/status/trace/meta/history`；答案与证据从当前轮消息派生。
`messages` 全量进入外层 checkpoint，policy 子图不重复持久化，模型只读最近 3 个完整轮次。
旧 workflow 与复现脚本已删除，相关实验报告保留为历史证据。

**服务与会话**（已实现）：15 个路由——认证 5 个（`POST /api/auth/register`、`POST /api/auth/login`、`POST /api/auth/refresh`、`POST /api/auth/logout`、`GET /api/auth/me`，采用纯标准库 HS256 双 Token JWT + `scrypt` 密码哈希 + HttpOnly Refresh Cookie 轮换与重放吊销，`AUTH_ENABLED=true` 默认强制校验，`false` 可退回本地 `X-User-Id` 调试），业务 10 个——`POST /api/sessions/{session_id}/messages`（SSE；会话须先登记，归属不符在开流前返回 404）、`GET /api/sessions/{session_id}/messages`（历史分页）、`POST /api/runs/{run_id}/cancel`（200，幂等，见下）、`GET /api/models`、`/api/health`，以及会话 CRUD：`POST /api/sessions`（建，可带标题/已有 UUID）、`GET /api/sessions`（列表，带 `title`/`last_question`/时间）、`GET|PATCH|DELETE /api/sessions/{session_id}`（元数据/重命名/删除）。SSE 走 FastAPI 的 `EventSourceResponse`：端点是异步生成器，逐帧 yield `ServerSentEvent`；帧序为 `start`（认证与占用成功后，带 `run_id`）→ `delta*` → 恰好一个 `done` 或 `error`，`error` 载荷是 `{code, message, request_id, run_id, retryable}`；保活是框架内置的 `: ping` 注释行（整行以 `:` 开头，前端解析器天然忽略），慢 await 不会被取消。同一 `session_id` 用「占用集合 + 短锁」非阻塞串行化，占用在路由依赖里完成，抢不到直接 409（JSON 信封、不开流）；客户端断连 = 取消图运行 + 立刻释放占用，没有孤儿任务。

用户主动「停止生成」走 `POST /api/runs/{run_id}/cancel`，全幂等：掐到了回
`{"run_id":..., "cancelled": true}`，已经结束、从没开始或属于别人回 `{"cancelled": false}`，
两种都是 200。真正的停止由原流补的 `error(code=CANCELLED)` 收尾，`runs` 行记 `cancelled`
（不与 `generate_error` 混算失败率）。取消靠 `anyio.CancelScope` 只掐图执行那一段，
所以还能写出收尾帧——`task.cancel()` 做不到这一点。

会话是**两层真源**：消息/证据/trace 只在 checkpoint；标题、归属、创建/活跃时间在 `sessions` 表
（`src/stores/sessions.py`，SQLite 单表），列表取并集。`/api/chat` 的顺序是
`try_claim → authorize_session → touch → astream`；已有会话只刷新活跃时间、不覆盖标题。
删除会话同样先占用再授权，先清 checkpoint 再删 store 行；checkpointer 不支持删除时整次失败并保留元数据。
**历史分页**与模型上下文是两条线：`GET /api/sessions/{id}` 只回元数据（`title` / `turn_count` / 时间），
正文走 `GET /api/sessions/{id}/messages?limit=20&before=<turn>`，`before` 为上一页最小 `turn`，
页内按 `turn` 升序（前端整页 prepend）。checkpoint 里因此有两个通道：`history` 被 reducer 裁到最近
3 轮（喂模型、喂改写提示词），`turns` 只追加不裁剪（喂分页）。把两者绑在一个接口上，用户永远只能翻到 3 轮。
模型选择（`channel_id` + `model`）走类型化 `RunnableConfig.configurable`，
不随会话固化，下一轮可换模型。

**错误契约统一**：`src/services/errors.py` 只定义领域异常（`code` + 默认文案，不含状态码）：`BadRequest` / `SessionNotFound` / `SessionBusy` / `Conflict` / `RunCancelled`。`src/api/errors.py` 的 `_STATUS_BY_ERROR` + `status_for()` 按 MRO 映射成 400/404/409/499，未登记者按 500——**全仓只有这一处出现状态码**，服务的异常类才能在命令行与评测脚本里复用而不带 HTTP 语义。四类 handler（业务 / pydantic 校验 / 框架 HTTP / 兜底）一律输出 `{"code","message","data","request_id"}`——字段集合恒定，`data` 无内容时为 `null`，校验明细放 `data.errors`。状态码分两档：依赖层「值不能用」（UUID 格式、超长、模型不在白名单、归属头非法）→ 400 `INVALID_REQUEST`，**请求体/查询连 schema 都不合**（缺必填、类型错、`limit` 越界）→ 422 `INVALID_ARGUMENT`；两者信封完全一致，前端只看 `response.ok`。`request_id` 由 ASGI 中间件生成并回写 `X-Request-ID`，5xx 只回通用文案、细节进日志。**只有错误走信封**：成功响应是类型化载荷（`{"session": …}`、`{"sessions": […]}`、`{"run_id","cancelled"}`、`{"messages","has_more","next_cursor","turn_count"}`），创建首次 201、同一 `session_id` 幂等命中 200（不产生第二条、不改标题）、删除 204，前端看 `response.ok` 分流即可。已开流的 SSE 只能写 `error` 帧，其载荷同样是 `code` 起头的扁平结构（另带 `run_id`/`retryable`）。

**历史研究结论（不在当前在线链）**：启发式判据（分数阈值、正则 hedging）已被两条独立路线否证，
且「改写查询」干预本身也被否证——文档级新口径下 oracle 改写仍是 −5.00pp
（`rewrite_ceiling.md`）。当时的替代路线是「判据 → 扩大证据覆盖」，上界 cov 口径
+24.48pp（any 口径 +7.00pp）；该闭环已随 workflow 删除，只保留报告与复现脚本。

**判据已跑 30 题试点**（`mimo-v2.6-flash`，`assess_llm.md`）：cov 口径精确率 **0.739**、
召回率 **0.773**，按预注册标准（均 ≥0.5）通过。**但在 `any` 口径下同一批数据是
0.391 / 1.000（不通过）**——84% 的题是多文档，「至少命中一份」会把「三份只给一份」
判成够用。两个口径必须一起报，只报一个等于任意摆布结论。

仍待补的两点：① 标签是**文档级代理**，不是「答案可答」；② `render_evidence` 每条只喂
正文前 240 字，关键条款在块尾时判据看不到（HE003 即此类），会压低精确率。
下一步是留出集复验 + 改进证据渲染。

## 数据

外部数据集不进仓库，放在 `data/external/bank-rag-benchmark/`：

```
documents/                                 100 份制度 PDF，265 页，25 万字
bank-rag-benchmark-test-cases.xlsx         450 条案例（问题 / 类型 / 难度 / 预期答案 / 应命中文档）
```

来源 `https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark`（CC BY 4.0）。
下载后跑 `python -m evals.convert_cases` 重新转换并校验题库。
**抽取后的 chunk 清单要进仓库**，原始 PDF 不入库。评测目录的分工见 `data/eval/README.md`。

## 快速开始

```bash
conda activate Agentic-RAG
pip install -r requirements.txt
pre-commit install            # 提交闸门：ruff check --fix / ruff format / check_deps

cp .env.example .env          # 本机端点/端口；默认值与代码默认值一致，可先不改
python -m src.infra.settings  # 打印生效值与来源（shell / env 文件 / 代码默认），密钥只显示末 4 位
python -m src.services.health  # 启动自检：Qdrant / 集合 / embed / rerank / llm / 预热
```

> Git Bash 里 `conda activate` 若报 `Run 'conda init'`，直接用
> `/d/Anaconda/envs/Agentic-RAG/python.exe`；中文输出加 `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`。

前置服务：Qdrant（`6333` REST，数据挂 `data/index/qdrant/`；传输层固定 REST，不用 `6334` 的 gRPC）、
TEI 向量化（`11435`，bge-m3）、TEI 重排（`11436`，bge-reranker-v2-m3）。
未起服务时检索链会给出可操作的报错，不会静默降级。
**本地 Qdrant 访问请在环境中配 `NO_PROXY=localhost,127.0.0.1`；TEI 与公网 LLM 客户端当前不读取环境代理。**

```bash
# 离线：加载 → 切分 → 建索引（indexer 会 drop 并重建集合）
python -m src.ingestion.loaders
python -m src.ingestion.chunking
python -m src.ingestion.indexer

# 检索链独立验证（不经图、不经模型；闸门 1）
python -m src.retrieval.chain "企业开立基本存款账户需要什么材料？" --tier 4 --measure

# 编排层（stub 假模型，闸门 2a）
LLM_PROVIDER=stub python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream

# 服务 + 前端（需 Qdrant / TEI 已起，否则 lifespan 自检会挡启动）
python -m src.main --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000

# 前端（构建产物位于 frontend/dist/）
cd frontend
npm ci
npm run build          # 输出到 frontend/dist/
npm run dev            # 本地开发服务器，默认 5173；/api 代理到 127.0.0.1:8000

# 纯静态预览（无后端，自动走 Mock）
# 用任意静态服务器托管 frontend/dist/ 即可；已知预览端口 3000/4173/8770 会直接启用 Mock

# 测试与静态检查（不联网、不需外部服务）
python -m unittest discover -s tests -t tests          # 723 项，约 15 秒
ruff check . && ruff format --check .                  # 当前全过
python scripts/check_deps.py                           # 架构边界，exit 0 通过
mypy src scripts                                       # 当前零错误（81 文件）

# 评测：450 题分档，约 8 分钟；会覆写 data/eval/reports/retrieval_eval.{json,md}
python -m evals.retrieval_eval

# 难查询集：生成 100 题（固定 seed）
python -m evals.make_hard_set

# 端到端真模型探针（会产生 API 费用）
python -m evals.e2e_probe --cases HM003,HC006 --timeout 600 --tag <run-id>
python -m evals.e2e_probe --reeval                    # 重算已有报告汇总，不产生费用
```

接真模型：在 `.env.local` 写 `LLM_PROVIDER=openai` / `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`，
或按渠道配 `ALIYUN_*` / `DEEPSEEK_*` / `XIAOMI_*`——其中 `*_MODELS` 是逗号分隔的模型白名单，
**留空即该渠道未启用**，请求里的 `model` 必须与白名单一致（前端下拉据此渲染）。
自检显示 `PASS llm` 后即可用真实流式问答；`--probe-llm` 才会发真实探针请求（可能计费）。
