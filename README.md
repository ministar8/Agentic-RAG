# Agentic RAG · 制度类知识问答系统

> ⚠️ **2026-11-28 编排层已收敛**：服务走 **模型驱动**（意图路由 + `create_agent`，
> 见 `ARCHITECTURE-AGENT.md`）；历史五节点判据编排 `src/workflow/` **已删除**，
> 不再保留为对照实现。本文第 2 章「编排」与状态表中相关行已按此更新。

> 本科毕业设计。目标是用 **LangChain 组件 + LangGraph 编排 + RAG 工具**实现一个**自纠正**的检索增强生成系统。
>
> 领域：对公账户运营制度问答。数据：**bank-rag-benchmark**（100 份制度 PDF / 450 条标注案例，CC BY 4.0）。

**当前状态（2026-11-28）**：离线链、六步检索链、基础设施层、模型驱动编排层、工具封装、
提示词体系、会话记忆、FastAPI 服务与前端、单元测试**均已实现**；两套评测题库已生成。
**编排已收敛为 `src/agents/`**：意图路由 + `create_agent`，模型自主决定是否检索、检索几次；
历史五节点判据编排已删除，其评测逻辑以 `evals/_legacy.py` 保留，只用于已否证路线的复现。
**默认仍为 stub**，但**真模型路径已实测打通**：端到端 40 题（经服务与 SSE）零错误、
引用越界 1/40、平均 32.0s（TTFT 13.6s，p90 46.9s）、覆盖率 0.622，
生成侧 100 题引用合法率 100%、引用覆盖率留出集 0.600。
自纠正的**机制已接图**（判据 → 扩覆盖）；LLM 判据 30 题试点按 **cov 口径通过**预注册
（0.739/0.773），但 **any 口径不通过**（0.391/1.000）且**留出集尚未复验**，默认仍是 heuristic；
「改写查询」作为干预已被两次独立实测否证。

> ✅ **Batch B 已回退（2026-11-27）**：表格渲染在 450 题上 tier1 −3.56pp，生成侧 12 题 A/B
> 数值正确率无差异（见 `data/eval/reports/table_render_ab.md`），因此撤掉接线、重建回扁平行语料：
> 491 块 / 1024 维 / HNSW 491/491，450 题 tier4 **0.8204**、strict 0.5844、MRR 0.9071。
> ⚠️ **外部服务不保证在跑**：Qdrant `6333/6334`、TEI embed `11435`、rerank `11436`
> 全部由本机容器提供，机器重启后不会自动起。用前先起容器再跑 `python -m src.service.health`。
> 服务启动会被 `preflight(strict=True)` 把关——容器没起就不接流量，这是刻意设计。

| 层 | 产出 | 状态 |
|---|---|---|
| 文档加载 | 100 个 Markdown + 指纹清单 | ✅ 14 项断言全过 |
| 切分 | 491 块 + 近重复标注（78 组 / 310 块） | ✅ 12 项断言全过 |
| 索引 | 491×1024 向量 + Qdrant 集合 | ✅ 13 项断言全过 |
| 检索链 | 六步 + 证据包 + 分档评测 + 多意图分解（`src/retrieval/`，5 文件） | ✅ 450 题 tier4 0.8204；难集另 +1.60pp |
| 基础设施 | `src/infra/`（8 文件：配置 / 日志 / embeddings / reranker / vectorstore / llm / checkpointer） | ✅ 完成 |
| 编排与工具 | `src/agents/`（8 文件）+ `src/tools/agent_tools.py`：意图路由、`create_agent` 工具循环、流式、出口投影 | ✅ 闸门 2a 通过（stub） |
| 提示词 | `src/prompts/`：answer / rewrite + 3 个共享片段 + `prompt_sha` 溯源 | ✅ 完成 |
| 会话记忆 | `src/memory/sessions.py`：checkpoint 读投影 + 3 轮滑窗（`long_term/` 留空占位） | ✅ 短期完成 |
| 评测数据 | `benches/bench_450.jsonl`（450）+ `benches/bench_hard.jsonl`（100，规则扰动） | ✅ 已生成，可复现 |
| 服务 / 前端 | `src/service/`（app / routes / errors / store / health）+ `static/`：8 个路由、SSE、会话 CRUD 侧栏、统一异常信封、模型选择 | ✅ 完成（stub 下验通） |
| 单元测试 | `tests/` 镜像 src 分包 | ✅ **350 项全过**（约 3 秒，不联网） |
| 生成（真模型） | 请求带 `channel_id` + `model`，或 `LLM_PROVIDER=openai` + `.env.local` | ✅ 三渠道可用（aliyun / deepseek / xiaomi）；默认 provider 仍 stub |
| 生成侧评测 | `evals/graph_eval.py`：引用合法率 / 无引用断言 / hedging / 答案长度 | ✅ 100 题实测（10 试点 + 20 开发 + 80 留出），引用合法率 100%、覆盖率 0.553/0.617/0.600 |
| 端到端真模型 | `evals/e2e_probe.py`：FastAPI + LangGraph + SSE 全链路 | ✅ 40 题零错误、越界 1/40、32.0s / TTFT 13.6s（`graph_eval_end_to_end.md`） |
| 自纠正 | 历史判据（heuristic / llm）+ `expand` 回边 | ⛔ **已随 workflow 删除**；评测逻辑移入 `evals/_legacy.py`，仅用于复现已否证路线 |
| 自纠正判据研究 | 检索侧 `assess_criterion.py` + 生成侧 `graph_eval.py` | ⛔ **启发式两条路线均被否证**（改写干预亦被否证，见下） |
| 多意图分解 | `retrieval/decompose.py` + `evals/decomposition_eval.py` | ✅ **已接线**：合并题 +6.40pp、难集 +1.60pp、450 题零回归 |

---

## 定位

**Agentic RAG 的 Corrective RAG（自纠正）分支**，编排是**模型驱动**的：意图路由只做三分类，是否检索、检索几次由 `create_agent` 里的模型自己决定，失败形态靠事后工具调用记录（`trace`）归因，而不是事前判据。
可复现性不靠「把决策收回编排层」，而靠两件更硬的事：**检索链参数冻结**、**工具签名只有 `query`**——模型拿不到 `top_k` / 档位 / 降权系数，没法在题与题之间调参，450 题才可比。

**三者的关系**：LangChain 只提供组件（模型调用 / 提示模板 / `@tool` 契约）；**它内部的 LCEL 管道不用，编排由 LangGraph `create_agent` + 外层图承担**；RAG 检索链是 agent 的一个工具，`tools/agent_tools` → `retrieval.retrieve()`，**调用权在模型**。检索链因此可独立评测、整体替换。

## 技术栈

环境：Anaconda `Agentic-RAG`，Python 3.12.16。依赖见 `requirements.txt`（本机实测版本）：

```
numpy 2.5.4   qdrant-client 1.20.0   pypdf 7.0.0   openpyxl 3.1.5
langgraph 1.2.20   langchain-core 1.7.5   langgraph-checkpoint-sqlite 3.1.3
fastapi 0.162.4   uvicorn 0.54.0   httpx 0.28.1
```

端点、端口、超时、模型参数从 `.env` 读取（模板 `.env.example`，38 个键），
由 `src/infra/settings.py` 用标准库解析，不引 `python-dotenv`；密钥放 `.env.local`。
代理由运行环境 `NO_PROXY` 处理，**项目代码不介入**。

| 层 | 选型 | 边界 | 现状 |
|---|---|---|---|
| 组件 | LangChain | `ChatModel` / `ChatPromptTemplate` / `@tool`，**不进 `retrieval/`**；不用 LCEL / `BaseRetriever` / `create_agent` | ✅ 已落地 |
| 控制流 | LangGraph `StateGraph` 1.2.20 | 节点、条件边、reducer、checkpointer、执行痕迹；工具调用权归图 | ✅ 已落地 |
| 检索 | 零框架 | 六步链、`retrieval/` 零框架依赖，封装成一个 `@tool` | ✅ 已冻结 |
| 模型 | 自实现 OpenAI 兼容 `ChatModel` | 只依赖 `langchain-core`；支持 SSE 流式；429/5xx 重试、4xx 不重试 | ✅ 已落地（stub 模式验证，真模型未接） |
| 会话状态 | LangGraph checkpointer | `memory`（默认）/ `sqlite`（持久化）；评测与 CLI 不挂 | ✅ 已落地 |
| 服务 | FastAPI 0.162 + uvicorn | 8 个路由（对话 + 会话 CRUD）+ SSE + 静态页；`EventSourceResponse` 逐帧推、保活由框架给；统一异常信封 | ✅ 已落地 |
| 前端 | 纯 HTML / CSS / JS | 无构建、无 CDN，图标内联 lucide 路径 | ✅ 已落地 |

## 目录

```
Agentic-RAG/
├── CLAUDE.md                编码 agent 操作手册（设计规范以此为准）
├── pyproject.toml           ruff + mypy 配置
├── .pre-commit-config.yaml  提交闸门：ruff check --fix / ruff format / check_deps
├── .env.example             配置模板（复制为 .env 生效；.env / .env.local 不进仓库）
├── docs/                    设计文档 6 份（本地保留，不进仓库）
├── src/
│   ├── infra/               配置 · 日志 · 外部客户端（embeddings / reranker / vectorstore / llm / checkpointer）
│   ├── ingestion/           离线：加载 → 切分 → 向量化 → 入库（6 文件）
│   ├── retrieval/           检索策略 4 文件（归一 / BM25 / 六步编排）；已冻结
│   ├── tools/               agent_tools.py（唯一暴露给模型的 `rag_search`）
│   ├── agents/              graph / nodes / router / run / response / schemas / prompt / metrics（8 文件）
│   ├── prompts/             assess.md · rewrite.md · answer.md + _partials/ + 加载与 prompt_sha
│   ├── service/             app.py（工厂 + lifespan）· routes.py（5 路由 + SSE）· health.py（自检）
│   └── memory/              sessions.py（checkpoint 读投影）；long_term/ 空占位
├── evals/                   16 个评测与数据生成脚本（不进服务进程）
├── data/eval/               benches/（题库）+ reports/（实验报告）
├── scripts/                 check_deps.py（架构闸门）+ 2 个数据运维脚本
├── static/                  index.html · app.js · style.css（纯 HTML 前端）
└── tests/                   镜像 src 分包：infra / ingestion / retrieval / service / prompts / memory / agents（350 项）
```

**依赖方向**（由 `scripts/check_deps.py` 静态检查，41 文件）：

```
ingestion/ ──写入──→ infra.vectorstore ←──读取── retrieval/ ──→ infra/
agents/    ──→ tools/agent_tools ──→ retrieval.retrieve()
agents/    ──→ infra.llm / infra.checkpointer / prompts/ / infra.settings
service/ ──→ agents.run / memory.sessions / infra（最上层）
service/health ──→ infra + retrieval.warmup（启动自检；也被 /api/health 按需调用）
evals/ ──→ infra + retrieval + ingestion（开发期，单向）
```

硬约束：`retrieval/` 不 import `infra.llm` / `infra.checkpointer`（`infra/__init__.py` 保持无 import）、
不 import 任何上层包、不依赖 `ingestion/`（运行时语料只从 Qdrant 全量扫描）；
`infra/` 不反向依赖上层。四条边界全部由 `check_deps.py` 机械强制。

## 文档

> 设计文档按约定 **`docs/` 不进仓库**，以下链接仅在本机有效。
> 旧版 13 份文档已合并精简，备份在 `data/tmp/docs_backup_20261111/`。
>
> ⚠️ **docs/ 内容滞后于代码，不可作为事实依据**。冲突时以代码与 `CLAUDE.md` 为准。
> 下表只列文件名与主题，不代表其内容已核对。

| 文档 | 主题 |
|---|---|
| [00-设计总纲](docs/00-设计总纲.md) | 项目顶层：定位、技术立场、分层、范围 |
| [01-离线阶段与数据-已实现](docs/01-离线阶段与数据-已实现.md) | 加载 / 切分 / 索引 / Qdrant / 数据分层 / 检索链 |
| [02-在线阶段-已实现与待办](docs/02-在线阶段-已实现与待办.md) | 六步链契约、归因与分档、LangGraph 编排、流式 |
| [03-服务与前端-设计](docs/03-服务与前端-设计.md) | HTTP 路由、SSE、前端 |
| [04-提示词体系-设计](docs/04-提示词体系-设计.md) | 提示词分层与共享片段 |
| [05-消息契约](docs/05-消息契约.md) | 节点间与前后端的数据契约 |

## 核心设计要点

**检索链对外只有一个接口**：`retrieve(query, *, top_k, exact, group_docs) -> EvidencePack`。上层拿不到中间候选池，链路可整体替换、独立评测。**产品入口默认启用文档分组证据包**（见 `data/eval/reports/grouped_evidence_design.md`）：此时 `top_k` 是 Stage 1 的候选块数，最终 evidence 条数由 `group_docs` 与 token 预算决定；传 `group_docs=0` 回到旧口径（`top_k` 为条数硬上限，与评测截断位置同义）。归一后无检索价值时返回空包并置 `query_status="empty_query"`。

**分档验证，每档只改一处**（R02，已实现）：语义路 → +关键词路+RRF → +混合重排 → +条件化版本过滤，产品配置再叠模板降权。450 题实测 **0.7653 → 0.7911 → 0.8003 → 0.8197 → 0.8335**，每档均为正增益（可复现值见 `data/eval/reports/retrieval_eval.md` / `.json`）。

被证伪的方案也留记录、不删：重排接管排序 **−0.4pp**、相对阈值 **−3.9pp**（出处：`src/retrieval/pipeline.py` 的 `RERANK_BLEND_ALPHA` 与 `rerank_stage` 注释）；一刀切版本过滤 −3.5pp、关键词路加宽召回 −0.21pp（⚠️ 这两项目前**只记在本机 `docs/01`，已提交文件里无留痕**，待补进评测报告）。

**失败可归因**（已实现）：每个失败题落到一个互斥标签——`QUERY_LOST` / `RECALL_MISS` / `WRONG_VERSION` / `FUSE_LOST` / `RERANK_LOST` / `PACK_LOST`。档 4 的剩余瓶颈：`RERANK_LOST` **167**、`RECALL_MISS` 60、`WRONG_VERSION` 15、`QUERY_LOST` 3（2026-11-12 重跑值）。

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
> ✅ **多意图分解已接线**（本会话唯一产生正收益的干预）：查询含子句边界的多意图标记
> （`另外/还有/以及/同时/顺带`）时拆成子查询分别检索，再**轮转合并**，总预算仍为 `top_k`。
> 放在 `retrieval/` 而非新增图节点——`attempts` 契约是「本轮检索次数」且有不变量
> `len(tried) ≤ attempts`（差值 = 扩覆盖的同查询重检次数），若分解跑两次检索，
> 记 1 还是 2 都会破坏契约、且把扩覆盖与分解混进同一计数器无法归因；放检索层则
> 「一次工具调用 = 一次 attempt」，图与 state 全不受影响。
>
> **实测**（`reports/decomposition_eval.md`，免费、无 API）：
> 合并题 recall **0.6080 → 0.6720（+6.40pp）**，全难集 **0.7753 → 0.7913（+1.60pp）**；
> 触发器误触发 0、漏触发 0；**官方 450 题零回归**（触发 0 题，四档 recall/strict 逐位相同）。
> **轮转 > 配额 > RRF**：RRF 按两列表共现加分，而模板块在两个子查询里都出现反被强化；
> 轮转强制覆盖多样性且不依赖子查询顺序。
>
> ⚠️ **三个必须声明的局限**：① 触发器特意**不用题库构造常量**（那等于用测试数据的
> 生成规则解测试数据，是信息泄漏），但通用词仍只覆盖**显式标记**的多意图；
> 真实「那…呢」「还想问」或无标记并例会漏。② 官方 450 题不含合并题，收益约为 0，
> 增益是**难集特定**的。③ A 层 oracle 不是严格上界（切分片段与母题有末尾标点差异）。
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

**编排**（模型驱动，已实现）：`route → policy_qa / chitchat / out_of_scope → finalize`。
`policy_qa` 是 `create_agent` 子图，由模型自主决定是否调工具；工具签名只有 `query`，
`top_k` / `group_docs` / 分档 / 降权系数全封在 `retrieve()` 默认值里（它们是实验条件，
暴露给模型就不可复现）。`route` 的调用带 `tags=["nostream"]`，它吐的 JSON 不进答案流。
token 过滤只放行 `AIMessageChunk.text`——`ToolMessage` 与带 `tool_call_chunks` 的帧都滤掉；
规则由 `run._answer_piece()` 一处实现，同步 `stream()` 与异步 `astream()` 共用，不会分叉。
`finalize` 单独成节点：三条分支都在那里写 `answer` / `status` / history，保证终态非空；
`sources` / `evidence` 是 `pack` 的出口投影、不进 state。
旧的四节点 workflow（`prepare → retrieve → assess` + `expand`/`rewrite` 两条补救边）
**已于 2026-11-28 连同测试一起删除**；判据与生成节点的评测逻辑迁到 `evals/_legacy.py`，
只用于复现已否证路线，不在请求路径上。

**服务与会话**（已实现）：8 个路由——`POST /api/chat`（SSE）、`GET /api/models`、`/api/health`，以及会话 CRUD：`POST /api/sessions`（建，可带标题/已有 UUID）、`GET /api/sessions`（列表，带 `title`/`last_question`/时间）、`GET|PATCH|DELETE /api/sessions/{thread_id}`（详情/重命名/删除）。SSE 走 FastAPI 的 `EventSourceResponse`：端点是异步生成器，逐帧 yield `ServerSentEvent`；保活由路由层负责（`anyio.fail_after(15s)` 只在生成器没吐帧时插 `: ping`，慢 await 不会被取消），不再手写心跳与搬运线程。同一 `thread_id` 用「占用集合 + 短锁」非阻塞串行化，抢不到回 `SESSION_BUSY`；客户端断连 = 取消图运行 + 立刻释放占用，没有孤儿任务。

会话是**两层真源**：消息/证据/trace 只在 checkpoint；标题、归属、创建/活跃时间在 `sessions` 表（`src/service/store.py`，SQLite 单表），列表取并集——升级前只有 checkpoint 的老会话用首问兜底当标题，不会消失。`/api/chat` 进来先 `touch()` 自动登记（前端是「先发消息后建会话」），已有会话只刷新活跃时间、不覆盖标题；删除会话同时清 store 行与 `cp.delete_thread()`，否则会以兜底标题「复活」或留下空标题。`history` 走 3 轮滑窗 reducer。模型选择（`channel_id` + `model`）走 `RunnableConfig` 而非 state，因此不随会话固化，下一轮可换模型。

**错误契约统一**：`src/service/errors.py` 定义业务异常（`BadRequest` / `SessionNotFound` / `SessionBusy`）与四类 handler（业务 / pydantic 校验 / 框架 HTTP / 兜底），一律输出 `{"code","message","request_id"}`；`request_id` 由 ASGI 中间件生成并回写 `X-Request-ID`，5xx 只回通用文案、细节进日志。已开流的 SSE 仍只能写 `error` 帧，帧里的 `type` 用错误码而不是异常类名。

**当前最大的研究风险**：启发式判据（分数阈值、正则 hedging）已被两条独立路线否证，且
**「改写查询」这个干预本身也被否证**——不只是块级口径，文档级新口径下 oracle 改写仍是
−5.00pp（`rewrite_ceiling.md`）。所以自纠正的形态改成「判据 → 扩大证据覆盖」，
上界 cov 口径 +24.48pp（any 口径 +7.00pp）：`assess` 的 `llm` 模式判不足时写 `decision="expand"`，检索层把
文档分组从 2 份扩到 4 份，而不是改写查询。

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
下载后跑 `python scripts/probe_dataset.py` 核对：100 份 / 265 页 / 251,317 字 / 450 条。
**抽取后的 chunk 清单要进仓库**，原始 PDF 不入库。评测目录的分工见 `data/eval/README.md`。

## 快速开始

```bash
conda activate Agentic-RAG
pip install -r requirements.txt
pre-commit install            # 提交闸门：ruff check --fix / ruff format / check_deps

cp .env.example .env          # 本机端点/端口；默认值与代码默认值一致，可先不改
python -m src.infra.settings  # 打印生效值与来源（shell / env 文件 / 代码默认），密钥只显示末 4 位
python -m src.service.health  # 启动自检：Qdrant / 集合 / embed / rerank / llm / 预热
```

> Git Bash 里 `conda activate` 若报 `Run 'conda init'`，直接用
> `/d/Anaconda/envs/Agentic-RAG/python.exe`；中文输出加 `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`。

前置服务：Qdrant（`6333` REST / `6334` gRPC，数据挂 `data/index/qdrant/`）、
TEI 向量化（`11435`，bge-m3）、TEI 重排（`11436`，bge-reranker-v2-m3）。
未起服务时检索链会给出可操作的报错，不会静默降级。
**代理请在环境中配 `NO_PROXY=localhost,127.0.0.1`，代码不处理代理。**

```bash
# 离线：加载 → 切分 → 建索引（indexer 会 drop 并重建集合）
python -m src.ingestion.loaders
python -m src.ingestion.chunking
python -m src.ingestion.indexer

# 检索链独立验证（不经图、不经模型；闸门 1）
python -m src.retrieval.pipeline "企业开立基本存款账户需要什么材料？" --tier 4 --measure

# 编排层（stub 假模型，闸门 2a）
LLM_PROVIDER=stub python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream

# 服务 + 前端（需 Qdrant / TEI 已起，否则 lifespan 自检会挡启动）
python -m src.service.app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000

# 测试与静态检查（不联网、不需外部服务）
python -m unittest discover -s tests -t tests          # 406 项，约 3.2 秒
ruff check . && ruff format --check .         # 存量已清零
python scripts/check_deps.py                  # 架构边界，exit 0 通过
mypy src                                      # 存量 128 项未清，不在提交闸门内

# 评测：450 题分档，约 8 分钟；会覆写 data/eval/reports/retrieval_eval.{json,md}
python -m evals.retrieval_eval

# 难查询集：生成 100 题（固定 seed）+ 诊断首轮退化与判据敏感度
python -m evals.make_hard_set
python -m evals.hard_set_diagnose

# 自纠正①：oracle 改写上界重测（免费，约 1 分钟）→ rewrite_ceiling.md
python -m evals.rewrite_ceiling

# 自纠正②：LLM 判据判别力试点（**会产生 API 费用**，30 题）
python -m evals.assess_llm_eval --channel-id X --model Y --limit 30
python -m evals.assess_llm_eval --label-only   # 只跑免费部分，核对 9/100 缺失
```

接真模型：在 `.env.local` 写 `LLM_PROVIDER=openai` / `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`，
或按渠道配 `ALIYUN_*` / `DEEPSEEK_*` / `XIAOMI_*`——其中 `*_MODELS` 是逗号分隔的模型白名单，
**留空即该渠道未启用**，请求里的 `model` 必须与白名单一致（前端下拉据此渲染）。
自检显示 `PASS llm` 后即可用真实流式问答；`--probe-llm` 才会发真实探针请求（可能计费）。
