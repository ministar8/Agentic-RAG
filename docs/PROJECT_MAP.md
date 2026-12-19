# PROJECT MAP · 项目档案

> ⚠️ **编排层演进说明**：2026-11-28 编排层从旧五节点 `workflow/` 收敛为模型驱动；2026-12-19 进一步做减法收敛为**单循环 `policy → finalize` + 原生 Markdown 流式输出**（去除独立 LLM 意图路由与 `AnswerDraft` JSON 壳，聚焦工具信噪比与提示词工程）。本文 §1.1、§1.2、§4、§6、§8、§10 已按最新代码核对，以 `docs/ARCHITECTURE-AGENT.md` 与 `src/agents/` 为准；§5 检索链、§9 实验体系不受影响。

> 用途：给答辩、论文写作、以及半年后的自己看。**不是进展日志**（那是 `README.md`）。
>
> 这份文件回答四个问题：这个项目是什么、凭什么成立、边界在哪、证据在哪。
> 生成于 2026-11-28，基于代码实测而非文档转述；2026-12-13 复核测试、源文件、4 工具 Agent、增量流式、在线知识库热更新、A10 版本元通告与 40 题全量 RAGAS 评测结果。

---

## 1. 定位与技术归属

**一句话**：以 Corrective RAG 为分支、以「可复现、可评测、可归因」为设计约束的
制度类问答系统。领域为对公账户运营制度，语料来自 `bank-rag-benchmark`（CC BY 4.0）。

### 1.1 三层的归属必须分清

| 层 | 由谁提供 | 本项目写了什么 | 代码证据 |
|---|---|---|---|
| 模型接口 / 提示模板 / 工具契约 | **LangChain 组件** | `OpenAICompatibleChat(BaseChatModel)` 实现原生 `_agenerate` / `_astream` 与 tool calling | `infra/llm.py` |
| 编排运行时 | **LangGraph 1.2.20** | 外层 `policy → finalize` 图、`create_agent` 子图、精简 AgentState、turns reducer | `agents/graph.py` + `schemas.py` |
| 检索算法 | **无框架** | 六步链路、端口 / 上下文注入、证据包契约 | `retrieval/` 13 文件 |

**准确表述**：以 LangGraph 为编排框架，LangChain 仅作组件库提供模型接口、提示模板与
`StructuredTool` 契约，检索算法零框架依赖；单循环内由模型自主决策寒暄、拒答与 4 工具调用。

### 1.2 两个「不用」与一个「用」

「不用」的两项均已 grep 核实为零命中，理由各不相同：

| 不用 | 它的契约 | 为什么不用 |
|---|---|---|
| **LCEL**（`.\|.` 管道） | 线性数据流组合 | `policy` 内部是「模型 ⇄ 4 工具」多步循环且需挂载持久化 checkpointer；线性管道表达不了循环与状态归并 |
| **`BaseRetriever`** | `_get_relevant_documents(query) -> list[Document]` | ① 装不下 `query_status` / `stats` / `trace`；② **会把「检索故障 / 查询无效 / 证据为空」三种失败形态压平成同一个 `[]`**，而这三者干预策略互不相同；③ 不支持 `TIER_FEATURES` 的配置化变体 |

**用了 `create_agent`**：检索决策（调不调工具、调几次、换不换问法）交给模型，因为自纠正
要观察的正是这个行为本身。可复现性不是靠把决策收回编排层，而是靠三条硬约束：

1. **工具边界清晰**——`rag_search` 仅暴露 `query`（`top_k` / 档位 / 降权系数封在 `aretrieve()` 默认值里），新增的 `list_policy_catalog` / `get_policy_document` / `compare_policy_versions` 全部基于内存 `CorpusStore` 输出标准 `EvidencePack`，共享 `tool_call_budget=2`；
2. **检索链参数冻结**——450 题的检索指标不随编排换代漂移；
3. **失败形态事后归因**——每次工具调用（查询、耗时、返回的 pack）都进 `trace`，
   不靠模型自述「我觉得证据够了」。

代价写在明处：**没有「模型驱动 vs 判据驱动」的对照评测**（旧实现与复现脚本已删除，
相关实验报告保留），换代的收益与代价缺一组可比数字。

---

## 2. 数据资产

| 资产 | 位置 | 规模 | 是否入库 |
|---|---|---|---|
| 原始语料 | `data/external/bank-rag-benchmark/` | 100 PDF / 265 页 / 251,317 字 | ❌ |
| 切分产物 | `data/corpus/bank/chunks.jsonl` | 491 块；78 组近重复 / 310 块（**63.1%**） | ✅ |
| 向量索引 | `data/index/qdrant/` | 491 × 1024 维，HNSW | ❌ |
| 官方题库 | `data/eval/benches/bench_450.jsonl` | 450 题，带 `expected_doc_ids` | ✅ |
| 难集 | `data/eval/benches/bench_hard.jsonl` | 100 题，四类扰动各 25 | ✅ |
| 实验报告 | `data/eval/reports/*.md` | 32 份 | ✅（部分除外） |

**63.1% 近重复率是全项目失败模式的根源**，也是否证研究能成立的土壤。换成干净语料，
第 5 章的所有结论一条都复现不出来。这一点在论文里必须写明。

难集四类扰动的数据设计：

| 类别 | 每题数 | 金标准事件 | 母题 recall | 难集 recall |
|---|---|---|---|---|
| 口语化 | 25 | `CG-###` | — | 0.8400 |
| 省略限定 | 25 | `OM-###` | — | 0.7700 |
| 同音错别字 | 25 | `TY-###` | — | 0.8633 |
| 跨文档合并 | 25 | `MG-###` | — | 0.6100 |

---

## 3. 三条链与两道闸门

| 链 | 入口 | 依赖 | 单次耗时 | 闸门 |
|---|---|---|---|---|
| 离线 | `python -m src.ingestion.*` | Qdrant + TEI | 一次性 | — |
| 在线检索 | `retrieval.chain.aretrieve()` | Qdrant + TEI | ~100 ms | **闸门 1**：不经图、不经模型 |
| 编排 | `agents.run.arun()` / `astream()` | + LLM | ~32 s | **闸门 2**：不经服务、不经前端 |

分闸门的意义：检索链出问题时可不经图、不经模型单独复现。**这是能做归因实验的前提**——
否则你分不清是检索错了还是生成错了。

---

## 4. 代码分层（src 76 文件 / 14,423 行）

| 层 | 文件数 | 关键模块 | 边界 |
|---|---|---|---|
| `infra/` | 11 | llm / vectorstore / embeddings / reranker / adapters / checkpointer / chunker / security / settings / logging | 禁 import 上层；`__init__.py` 无 import |
| `ingestion/` | 6 | loaders / chunking / contract / checks / indexer | 只用于离线链 |
| `retrieval/` | 13 | contracts / ports / context / corpus（含原子 `reload`） / bootstrap / chain / 策略模块 | 零框架；策略不直接 import infra |
| `tools/` | 4 | agent_tools / policy_tools / contracts | 模型 4 工具能力面（聚焦检索 / 紧凑目录 / 精读与截断提示 / 版本及跨地域对比） |
| `prompts/` | 3 | base / templates（含 `validate_all` 与 `prompt_fingerprint`） | 2 个在线提示词单一真源 + SHA 契约校验 |
| `agents/` | 12 | contracts / schemas / messages / answer / summarize / policy_node / finalize_node / nodes / graph / response / run | 单循环 `policy → finalize`；4 工具自主调度、原生 Markdown 流式输出与后置引文核验 |
| `api/` | 6 | `__init__` / routes / deps / sse / contracts / errors | 只管 HTTP：19 个端点、依赖、帧映射、状态码、信封 |
| `services/` | 12 | `__init__` / auth / chat / sessions / knowledge / access / run_control / health / models / errors / dto / threads | 用例与事务（含知识库热更新）；不 import `api`、不知道状态码 |
| `stores/` | 5 | `__init__` / base / sessions / runs / users | 只管 SQL；不 import 上层 |
| `memory/` | 2 | sessions checkpoint 投影 | 不另建消息索引表 |
| `main.py` | 1 | 组合根：选实现、装中间件、生命周期 | 唯一可同时 import 三层的位置 |

测试：40 个测试文件（48 个 Python 文件）/ **727 项**；评测脚本 13 个；`mypy src scripts evals` **92 文件零错误**；依赖由 `uv`（`pyproject.toml` + `uv.lock`）管理。
`check_deps.py` 检查 **68 个在线链文件**、**13 个 retrieval 文件**。

**分层铁律**：`api → services → stores` 单向。服务异常只带 `code` 与默认文案；
HTTP 状态码只在 `api/errors.py` 的 `_STATUS_BY_ERROR` 出现一次（按 MRO 查，未登记者 500）。
这样同一套 `ServiceError` 能被命令行、评测脚本、测试复用，而不会把 404 之类的 HTTP 语义
泄进领域层。

**四条边界中最有价值的一条**：`retrieval/` 从设计上就拿不到 `infra.llm` 和
`infra.checkpointer`，所以它不可能是「偷偷调了模型」的——这让检索指标具备独立可信度。

---

## 5. 检索链六步（`retrieval/`，已冻结）

```
归一 → 双路召回 → RRF 融合 → 混合重排 → 条件化版本过滤 → 模板降权 + 分组打包
```

| 步 | 做什么 | 关键参数 | 增益 |
|---|---|---|---|
| ① 归一 | NFKC、去口语填充、领域别名、抽线索（账户类型/地域/时间指向） | — | 基准 |
| ② 双路召回 | 语义（向量 top-20）+ 关键词（BM25 top-20） | `RECALL_K=20` | +2.58pp |
| ③ RRF 融合 | `1/(60+rank)` 跨路合并 | `RRF_K=60` | — |
| ④ 混合重排 | `0.6·重排分 + 0.4·融合分`（池内 min-max） | `RERANK_POOL=20`、`ALPHA=0.6` | +0.91pp |
| ⑤ 条件化版本过滤 | **仅** `time_mode=current` 时施加 | — | +1.94pp |
| ⑥ 模板降权 + 分组打包 + 版本通告 | `dup_group` 非空降权 70%（×0.3）；按文档分组取 M 份，每文档保底 1 块、单文档 1500 token 上限；补充通知显式引用的主规程额外补齐；`version_conflict`/`historical` 动态附带现行版本元通告（A10） | `LAM=0.7`、`GROUP_DOC_LIMIT=4`、`PER_DOC_CAP_TOKENS=1500` | +1.39pp（A10 再 +3.71pp） |

**分档消融（每档只改一处，R02 + U05 + A10）**：

| 档 | 配置 | recall@5 | strict@5 | MRR |
|---|---|---:|---:|---:|
| 1 | 归一 + 语义路 | 0.7642 | 0.5044 | 0.8444 |
| 2 | + BM25 + RRF | 0.7919 | 0.5333 | 0.8870 |
| 3 | + 混合重排 | 0.8021 | 0.5533 | 0.8893 |
| 4 | + 条件化版本过滤 | 0.8204 | 0.5844 | 0.9059 |
| 产品（U05） | + 模板降权 | 0.8339 | — | — |
| **最新（U05+A10）** | **+ 分组打包与版本元通告** | **0.8812** | **0.7222** | — |

以上取自当前 `retrieval_eval.md/.json`；历史 0.8335 / 0.9071 等属于更早跑次。

**失败归因**（当前报告，档 4）：

| 标签 | 数量 | 含义 |
|---|---|---|
| OK | 859 | 已命中 |
| **RERANK_LOST** | **168** | 正确文档在候选池，被模板挤出 top-5 |
| RECALL_MISS | 58 | 候选池里根本没有 |
| WRONG_VERSION | 16 | 版本判错 |
| QUERY_LOST | 3 | 查询归一丢失 |

**`RERANK_LOST` 是主瓶颈**，它决定了「改写查询」这条干预必然无效——改写作用于召回入口，
而问题在排序出口。第 5 章的否证研究就是从这一行推出来的。

---

## 6. 编排（`agents/`，单循环模型驱动）

```
START → policy ──(create_agent: 模型 ⇄ 4 工具循环)──→ finalize → END
```

### 6.1 单循环边界决策

不再单独串联 LLM 意图路由节点：寒暄回应、域外拒答与业务检索全部在主 Agent 单循环内完成，省去一轮串行 LLM 往返延迟，同时避免路由误分类导致的业务漏检。

### 6.2 工具循环与原生流式

- 4 工具矩阵：`rag_search(query)`（在线展开 Top 2 文档的命中块及相邻上下文 + 渐进披露提示）、`list_policy_catalog(keyword?, status?)`（紧凑目录与章节行）、`get_policy_document(doc_id, section?)`（显式章节回退与截断提示）、`compare_policy_versions(target, doc_ids?)`（支持版本族、多编号与跨地域对比）；统一输出 `content_and_artifact`，模型看高信噪比证据文本，应用层拿当前轮累计 `EvidencePack`；
- 模型自主决定调哪个工具、要不要换问法；`tool_call_budget` 将 `rag_search` 限制为 2 次、结构化工具限制为 3 次，框架级 `RECURSION_LIMIT=14` 兜底；
- 多次调用按 `chunk_id` 去重，`rank` 跨工具连续，二次空结果不会丢弃首次有效证据；
- policy 最终答案直接以原生 `AIMessageChunk` 流式输出自然 Markdown + `[n]` 内联引用，不强绑 JSON 表单工具；`policy_node` 通过 `emit_stream_event` 推送工具与思考阶段 `status` 帧，收尾阶段经 `normalize_answer_citations()` 清洗偶发反引号/全角编号并由 `finalize_node` 做零耗时 `bad_citations()` 核验；
- policy 包装节点通过 `build_policy_context_messages` 过滤历史闲聊/拒答轮、剥离历史 `ToolMessage` 检索原文，并按 Token 水位线（`MEMORY_TRIGGER_TOKENS=3000` / `MEMORY_KEEP_TOKENS=1500` / `MEMORY_MIN_RECENT_TURNS=2`）与 `summarized_turn` 只把未摘要业务问答及早期滚动摘要传给模型，checkpointer 仍保存全部原始消息供历史条款抽屉投影；
- `create_agent` 是子图，流式开启 `subgraphs=True` 与 `stream_mode=["messages", "custom", "values"]`；
- 观测走类型化 `AgentConfigurable["trace_recorder"]`，不进 state。

### 6.3 终态与归因

`finalize` 写 `status` / `trace` / `turns`，并在未摘要业务轮累计达 `MEMORY_TRIGGER_TOKENS` 时通过 `summarize.py`（`nostream` + 规则降级）批量更新 `summary` / `summarized_turn`；答案与证据从当前轮 messages / ToolMessage artifact 派生。
`status` 九态：`ok` / `empty_query` / `no_retrieval` / `retrieval_error` / `no_evidence` /
`insufficient_evidence` / `citation_invalid` / `generate_error` / `offtopic`。其中 **`no_retrieval` 是模型驱动特有的失败形态**——模型一次工具都没调；
`insufficient_evidence` 表示有证据但模型明确承认不足以回答；`citation_invalid` 表示答案引用编号超出当前证据范围。

归因不靠模型自述：trace 记录每次工具调用的查询、耗时、状态、来源与错误（`RouteTrace` 类型保留用于兼容历史 checkpoint）；`verdict.judge` 与 `errors` 分别从终态与 trace 派生。

### 6.4 与旧编排的关系

旧五节点（`prepare → retrieve → assess → rewrite/expand → generate`）**已删除**（2026-11-28，
连同 `tests/workflow/`）。判据与生成节点的复现脚本已清理，相关实验报告保留为历史证据。
**代价**：没有「模型驱动 vs 判据驱动」的对照评测，换代收益缺一组可比数字。

---

## 7. 服务与前端

19 个路由：认证 5 个（`POST /api/auth/register` · `POST /api/auth/login` · `POST /api/auth/refresh` · `POST /api/auth/logout` · `GET /api/auth/me`，纯标准库 HS256 双 Token JWT + `scrypt` 密码哈希 + HttpOnly Refresh Cookie 轮换）+ 会话/对话/运维 10 个（`POST/GET /api/sessions/{session_id}/messages` · `POST /api/runs/{run_id}/cancel` · `GET /api/models` · `/api/health` · `POST/GET /api/sessions` · `GET|PATCH|DELETE /api/sessions/{session_id}`）+ **知识库在线热更新 4 个**（`GET /api/knowledge/documents` · `POST /api/knowledge/documents` · `PATCH /api/knowledge/documents/{doc_id}/status` · `DELETE /api/knowledge/documents/{doc_id}`）。

关键实现取舍：
- 图与 HTTP 跑在**同一个事件循环**（`run.astream` → `graph.astream`），SSE 端点本身是异步生成器
- SSE 出口 = `EventSourceResponse` + 逐帧 `ServerSentEvent`：`start`（认证与占用成功后）→ `status*`（路由与工具执行阶段进度）→ `delta*`（增量流式正文）→
  恰好一个 `done` 或 `error`；`error` 是 `{code, message, request_id, run_id, retryable}`。
  保活是框架内置的 `: ping` 注释行（空实现即无帧，慢 await 不被取消）
- 同 `session_id` 用「占用集合 + 短锁」**非阻塞**串行化，占用放在路由依赖里，抢不到响应 409（不开流、无帧）；断连即取消图运行
  并立刻释放占用（没有孤儿任务，不再需要「锁持有到 worker 结束」）
- **主动取消**：`runs` 注册表（`services/run_control.py`）登记 `run_id → anyio.CancelScope`，
  `POST /api/runs/{run_id}/cancel` 200 幂等（有任务 true / 无任务 false，都不报错）→ 作用域被掐 →
  原流补一帧 `error(code=CANCELLED)`，
  记录写 `cancelled`；`done` 之后到达的取消不改写终态。注册表进程内有效，多 worker 不兼容
- **会话两层真源**：消息/trace 在 checkpoint；标题与归属在 `sessions` 表（`stores/sessions.py`），
  列表是并集；消息接口先 `touch()` 更新标题与活跃时间，删会话同时清两处
- **历史分页 ≠ 模型窗口**：checkpoint 里保留 `history`（reducer 裁到最近 3 轮，兼容旧读路径）、
  `turns`（全量按轮日志，给 `GET /api/sessions/{id}/messages` 分页与摘要数据源）及 `summary` / `summarized_turn`（同会话 Token 双水位线批量滚动摘要）；模型上下文走去冗余滑窗 + 早期摘要。详情接口只回元数据；
  分页游标是本页最小 `turn`，页内升序，前端整页 prepend 即可
- **统一异常**：`services/errors.py` 只定义领域错误（`code` + 默认文案）；`api/errors.py` 的
  `_STATUS_BY_ERROR` + `status_for()` 按 MRO 映射成 400/404/409/499，未登记者 500。四类 handler
  统一输出 `{"code","message","data","request_id"}`（`data` 空时为 null），
  request_id 由 ASGI 中间件生成并回写响应头；流内仍只能写 `error` 帧
- **知识库零停机热更新**：`KnowledgeService` 使用 event-loop 级 `asyncio.Lock` 串行化写入，支持 `.md`/`.txt` 自动切块、Qdrant 分批 upsert（`batch_size=64`）、状态切换与删除，并触发 `CorpusStore.reload()`（单飞锁局部构建 + 原子指针替换）毫秒级生效
- **工具层全异步入口**：4 个业务工具统一使用 `StructuredTool(coroutine=...)`，
  输出 `content_and_artifact`；模型 `OpenAICompatibleChat` 使用原生 `_astream` / `_agenerate`，
  异步 token 回调 `await on_llm_new_token`；SSE 行解析统一在 `_parse_sse_line`
- 校验做成依赖（`_checked`），否则开流之后写不出 400
- 会话状态从 checkpoint **单一真源**投影，不另建索引表；历史消息接口按需从 `messages` 的 `rag_search` artifact 投影条款原文
- `preflight(strict=True)`：Qdrant / TEI 不可达就拒绝启动，不静默降级

前端：`frontend/` 是 React + Ant Design 源码（Vite MPA），构建产物位于 `frontend/dist/`，由 FastAPI 同源托管在 `/`。
保留 `/`（对公账户首页，含登录/注册入口与 6 项账户产品卡片）和 `/advisor`（登录后使用的制度问答）两个入口；直连真实 `/api/*` 接口（本地无密钥调试时后端可切 `LLM_PROVIDER=stub`）。
已接入双 Token JWT 登录拦截与自动刷新、SSE 阶段进度条与增量流式、停止生成（`POST /api/runs/{run_id}/cancel`）、刷新后历史条款引用抽屉，以及在线知识库管理抽屉（`KnowledgeDrawer.tsx`）。

---

## 8. 提示词体系

在线提示词已全部收口于 `src/prompts/templates.py`（`PromptSpec` + 原生 LangChain `ChatPromptTemplate`），精简为 `POLICY_ANSWER`（制度问答单循环系统提示词，含排版示范、效力优先与工具路由规则）与 `MEMORY_SUMMARY`（超窗早期轮次滚动摘要）2 个模板。启动期通过 `validate_all()` 校验变量契约，`prompt_fingerprint()` 写入运行元数据做溯源。

**`POLICY_ANSWER` 的核心护栏**（SHA-256 锁定，受 `tests/prompts/test_prompts.py` 保护）：
1. 只使用工具返回的证据，无适用制度时明确说明缺失项，不猜测、不用常识补齐；无属地细则但适用全国通用规程时直接按全国规程作答
2. 每条结论后标 `[编号]`，禁止反引号包裹或编造未出现编号；优先依据 `现行有效` 制度作答
3. 严禁泄露内部工具名与系统术语，调用工具前不输出过渡语，按排版示范精炼输出 Markdown

**`assess.md` 曾把语料特性编码进判据**（现仅作论文里的历史设计说明，复现脚本已清理）：

> 不要因为证据措辞与问题用词相似就判充分——本知识库模板段多，通用条款常与问句字面
> 高度相似，却不含答案。

这一句直接对应 `RERANK_LOST` 与「高置信模板匹配」的机理，是判据设计的核心洞察。

---

## 9. 实验体系

### 9.1 方法论四件套（这是最值钱的部分）

| 做法 | 体现 |
|---|---|
| **预注册判读标准** | LLM 判据先定「cov 精确率与召回率均 ≥0.5」再跑实验 |
| **噪声口径 R10** | <1pp 不作结论。H1 修复仅 +0.111pp，自称「价值是确定性而非提升」 |
| **oracle 上界分离变量** | 用配对母题排除「判据不灵」，单独回答「干预上限」 |
| **留出集防过拟合** | B15 在开发集 83.3% → 留出集 47.1%，主动记录并否证自己 |

### 9.2 全部可信指标

| 维度 | 指标 | 值 | 来源 |
|---|---|---|---|
| 检索 | recall@5 / strict@5（450 题，U05+A10） | **0.8812 / 0.7222**（`版本更新` strict **0.23 → 0.69**，C3 `gold_hit` **0.7254**） | `version_meta_notice_ab.md` |
| 检索 | recall@5 / strict@5 / MRR（450 题，tier4 基线） | 0.8204 / 0.5844 / 0.9059（+U05: 0.8339） | `retrieval_eval.md` |
| 检索 | 难集 recall@5 | 0.7913（原 0.7753） | `decomposition_eval.md` |
| 检索 | 合并题 recall@5 | 0.6720（原 0.6080） | 同上 |
| 端到端 | 40 题真模型（最新 `v2_a10`） | 40/40 零失败、引文合法率 **100.0%**、零重复证据、中位数 26.5s | `graph_eval_e2e_xiaomi_mimo-v2.6-flash_v2_a10.json` |
| RAGAS | 40 题全量语义评测（独立裁判 `deepseek-flash`） | Faithfulness **0.9707** / Correctness **0.8651**（Recall 0.8229）/ Ctx Recall **0.9039** / 矛盾 3/40 | `ragas_eval_*_v2_a10_*.md` |
| 论文总表 | 全套实验一页汇总 | 检索消融 + A10 + C3 + 40 题 E2E + 40 题 RAGAS | `overview/thesis_experiment_summary.md` |
| 历史自纠正 | LLM 判据 cov 口径 | 精确率 0.739 / 召回率 0.773 | `assess_llm.md` |
| 历史自纠正 | LLM 判据 any 口径 | 0.391 / 1.000 | 同上 |
| 历史自纠正 | expand 上界 | cov +24.48pp / any +7.00pp | 同上 |

⚠️ **两个口径必须一起报**。只报通过的那个，等于让结论可被任意摆布。

### 9.3 否证台账（21 条，B1–B22，无 B18）

| 编号 | 方案 | 结果 | 机理 |
|---|---|---|---|
| B1 | 纯重排接管排序 | −0.4pp | 单独排序不如与融合分混合 |
| B2 | 重排相对阈值 | −3.9pp | 正确块被阈值砍掉 |
| B3 | 一刀切版本过滤 | −3.53pp | 含废止题 −19.37pp |
| B4 | 关键词路加宽召回 | −0.21pp | 名次靠后，进不了重排池 |
| B5 | 放大 `RECALL_K` 到 50 | −0.60~0.68pp | 压缩 min-max 区分度 |
| B6 | 组内硬去重 | −0.93pp | 模板段跨文档，误删正确块 |
| B7 | 短前缀「检索：」 | −0.28pp | 起作用的是完整指令语义 |
| B8 | 向量维度截断 | −3.66 / −3.02pp | 信息损失非平滑 |
| B9 | 按通用节降权 | 单调变差 | 首块 88/100 属通用节 |
| B10 | MMR 冗余惩罚 | 全 μ 变差 | 压掉的是正确答案 |
| B11 | 删近重复频次上限 | −0.30pp | 语义正确的判据 ≠ 最优降权判据 |
| B12 | 提高 HNSW ef | −0.19~0.22pp | 近重复并列 tie-break |
| B13 | 重排用归一文本 | −0.11pp（噪声内） | — |
| **B14** | **检索侧质量判据（15 信号）** | **全部方向相反** | 失败时重排分反高（0.6258 vs 0.4614） |
| **B15** | **生成侧判据 `hedge ∧ len>950`** | **开发 83.3% → 留出 47.1%** | 过拟合，判别力消失 |
| **B16** | **oracle 改写（块级）** | **−3.27pp** | 改写作用于召回入口，解决不了排序挤占 |
| B17 | 关键词路按过滤加宽 | −0.21pp | 同 B4 |
| B19 | 切分剥首块 H1 | 平均后移 3.2 名 | H1 是有效上下文 |
| B20 | 切分参数扫描 | 无一组优于现行 | 参数不是瓶颈 |
| B21 | 两阶段检索 | 仅多 1 题 | 跨文档合并重新引入模板优势 |
| **B22** | **oracle 改写（文档级重测）** | **−5.00pp**（救 2 / 坏 7） | B16 不是口径产物，是本语料性质 |

**适用范围限定**：所有否证结论只对「100 份制度文档 + 63% 近重复块 + bge-m3/bge-reranker-v2-m3
+ 450 题 doc_recall@5」成立。语料、模型或口径变化后须重测，**不得当普适规律引用**。

---

## 10. 当前状态

| 项 | 状态 |
|---|---|
| 离线链 / 六步检索（含 A10） / **单循环 4 工具 Agent** / 原生 Markdown 流式 + SSE `status` / 在线知识库热更新 / JWT 鉴权 / Token 双水位线滑窗+批量摘要 | **全部完成** |
| 单元测试 **727 项**、`check_deps` exit 0、Ruff / format / mypy（**92 文件**）全过 | 实测通过（`uv` 环境） |
| 真模型 40 题全量 E2E（`v2_a10`）+ 40 题独立裁判 RAGAS | **已完成**（引文 100%、Faithfulness 0.9707、Correctness 0.8651、Ctx Recall 0.9039） |
| 块级可答性指标（C3） | **已并入 `evals/`**（`bench_450` `gold_hit 0.7254`） |
| 多意图/多地域分解 | 已接线，合并题 +6.40pp、难集 +1.60pp、450 题零回归 |
| **LLM 判据（ISSUP）** | 已随 workflow 删除；报告结论保留，复现脚本已清理 |
| 改写干预 / 启发式判据 / hedging 判据 / 补充通知共现召回（B26） | 均已否证 |
| 长期记忆（跨会话） | 未实现（同会话已实现 Token 双水位线去冗余滑窗 + 过滤闲聊 + 批量滚动摘要） |
| 前端渲染与构建 | 已接入 SSE 进度条与知识库热更新抽屉（交付前在本地运行 `npm run build` 生成 `frontend/dist/`） |
| 产品化缺口 | 细粒度 RBAC、分布式限流、多 worker 锁/Postgres、OTel 可观测、计费配额未实现；单机生产化核心能力（双 Token JWT、热更新、流式取消）已落地 |

---

## 11. 毕设与工程收口清单

### 已闭环项（可写入论文与简历）
1. **可归因检索与否证体系**：63.1% 近重复语料下的 22+ 条否证台账、A10 版本元通告（版本更新 strict `0.23 → 0.69`）、C3 块级可答性评测。
2. **完整 40 题端到端与 RAGAS 评测**：独立裁判 `deepseek-flash`，严格逐块 `evidence` 口径，Faithfulness `0.9707` / Correctness `0.8651` / Context Recall `0.9039`。
3. **工程化三大亮点**：极简单循环 4 工具 Policy Agent（高信噪比检索 + 渐进披露）、原生 Markdown 流式 + 后置引文核验与 SSE `status` 进度条、在线知识库管理与原子零停机热更新。

### 剩余边界（如实交代即可，不必为毕设过度扩展）
- **单进程边界**：会话占用锁与 SQLite checkpointer 面向单进程部署；多 worker 需切换分布式锁与 PostgreSQL。
- **跨会话长期记忆**：当前仅支持同会话长记忆（滑窗 + 滚动摘要），未做跨会话用户画像。
- **前端构建验收**：部署/演示前运行 `cd frontend && npm run build`，由 `src/main.py` 同源托管在 `http://127.0.0.1:8000`。

### 明确不做

| 事项 | 原因 |
|---|---|
| 换 CrewAI / AutoGen / OpenAI Agents SDK | 范式不符（模型自主驱动），会拆掉可归因性这一唯一资产 |
| 加多智能体分工 | 单语料、单工具，多 agent 是角色扮演，无真实分工 |
| 加 Plan-and-Execute 节点 | 问题不是「不会规划」，是「判据看不出失败在哪」 |
| 把多意图分解挪成图节点 | 它是确定性检索策略，不是模型决策；放检索层才能独立评测 |
| 重跑基线以适配新结构 | 无收益，确定损失 |

---

## 12. 文档可信度索引

| 文件 | 可信度 | 用途 |
|---|---|---|
| 源码 | **最高** | 唯一事实真源 |
| `data/eval/reports/*.md` | **高** | 实测报告；引用时注明跑次、口径与重跑命令 |
| `docs/ARCHITECTURE-AGENT.md` | **高** | 在线编排与服务层架构说明 |
| `README.md` | 高 | 进展、目录与启动方式 |
| 本文件 | 高 | 全景地图与答辩档案（2026-12-13 核对） |

---

## 13. 三条给答辩的底线表述

1. 我不是没做出东西——我证明了这条路在本语料条件下走不通，并给出了机理。
2. 我的每一个关键数字都能用命令复现（32 份报告，引用时注明跑次与口径）。
3. 我记录了自己被否证的 21 个方案，包括我一开始最看好的那个。
