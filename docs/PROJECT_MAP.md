# PROJECT MAP · 项目档案

> ⚠️ **2026-11-28 编排层已收敛为模型驱动**（意图路由 + `create_agent`）；历史五节点
> `workflow/` **已删除**。本文 §1.1、§1.2、§3、§4、§6、§10 中涉及旧编排的行**已按代码更新**，
> 以 `docs/ARCHITECTURE-AGENT.md` 与 `src/agents/` 为准；§5 检索链、§9 实验体系不受影响
> （检索链与评测口径均未改动）。

> 用途：给答辩、论文写作、以及半年后的自己看。**不是进展日志**（那是 `README.md`）。
>
> 这份文件回答四个问题：这个项目是什么、凭什么成立、边界在哪、证据在哪。
> 生成于 2026-11-28，基于代码实测而非文档转述；2026-12-06 复核测试、源文件、JWT 鉴权、前端收口与 `check_deps` 计数。

---

## 1. 定位与技术归属

**一句话**：以 Corrective RAG 为分支、以「可复现、可评测、可归因」为设计约束的
制度类问答系统。领域为对公账户运营制度，语料来自 `bank-rag-benchmark`（CC BY 4.0）。

### 1.1 三层的归属必须分清

| 层 | 由谁提供 | 本项目写了什么 | 代码证据 |
|---|---|---|---|
| 模型接口 / 提示模板 / 工具契约 | **LangChain 组件** | `OpenAICompatibleChat(BaseChatModel)` 实现原生 `_agenerate` / `_astream` 与 tool calling | `infra/llm.py` |
| 编排运行时 | **LangGraph 1.2.20** | 外层图三分类、`create_agent` 子图、精简 AgentState、history reducer | `agents/graph.py` + `schemas.py` |
| 检索算法 | **无框架** | 六步链路、端口 / 上下文注入、证据包契约 | `retrieval/` 13 文件 |

**准确表述**：以 LangGraph 为编排框架，LangChain 仅作组件库提供模型接口、提示模板与
`@tool` 契约，检索算法零框架依赖；外层路由自行编排，问题域内的检索决策交给模型。

### 1.2 两个「不用」与一个「用」

「不用」的两项均已 grep 核实为零命中，理由各不相同：

| 不用 | 它的契约 | 为什么不用 |
|---|---|---|
| **LCEL**（`.\|.` 管道） | 线性数据流组合 | 外层图要按 `route` 分三支，`policy` 内部还是「模型 ⇄ 工具」循环；线性管道表达不了条件分支与环 |
| **`BaseRetriever`** | `_get_relevant_documents(query) -> list[Document]` | ① 装不下 `query_status` / `stats` / `trace`；② **会把「检索故障 / 查询无效 / 证据为空」三种失败形态压平成同一个 `[]`**，而这三者干预策略互不相同；③ 不支持 `TIER_FEATURES` 的配置化变体 |

**用了 `create_agent`**：检索决策（调不调工具、调几次、换不换问法）交给模型，因为自纠正
要观察的正是这个行为本身。可复现性不是靠把决策收回编排层，而是靠三条硬约束：

1. **工具签名只有 `query`**——`top_k` / 档位 / 降权系数是实验条件，封在 `aretrieve()` 默认值里；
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
| 在线检索 | `retrieval.pipeline.aretrieve()` | Qdrant + TEI | ~100 ms | **闸门 1**：不经图、不经模型 |
| 编排 | `agents.run.arun()` / `astream()` | + LLM | ~32 s | **闸门 2**：不经服务、不经前端 |

分闸门的意义：检索链出问题时可不经图、不经模型单独复现。**这是能做归因实验的前提**——
否则你分不清是检索错了还是生成错了。

---

## 4. 代码分层（src 71 文件 / 9807 行）

| 层 | 文件数 | 关键模块 | 边界 |
|---|---|---|---|
| `infra/` | 9 | llm / vectorstore / embeddings / reranker / adapters / checkpointer | 禁 import 上层；`__init__.py` 无 import |
| `ingestion/` | 6 | loaders / chunking / contract / checks / indexer | 只用于离线链 |
| `retrieval/` | 13 | contracts / ports / context / corpus / bootstrap / chain / pipeline / 策略模块 | 零框架；策略不直接 import infra |
| `tools/` | 3 | agent_tools / contracts | 模型唯一能力面 |
| `agents/` | 15 | contracts / schemas / messages / answer / router / route_node / policy_node / finalize_node / nodes / graph / response / run / prompt / metrics | 模型自主调工具；路由与最终答案 Structured Output |
| `api/` | 6 | `__init__` / routes / deps / sse / contracts / errors | 只管 HTTP：端点、依赖、帧映射、状态码、信封 |
| `services/` | 11 | `__init__` / auth / chat / sessions / access / run_control / health / models / errors / dto / threads | 用例与事务；不 import `api`、不知道状态码 |
| `stores/` | 4 | `__init__` / sessions / runs / users | 只管 SQL；不 import 上层 |
| `memory/` | 3 | sessions checkpoint 投影 | 不另建消息索引表 |
| `main.py` | 1 | 组合根：选实现、装中间件、生命周期 | 唯一可同时 import 三层的位置 |

测试：45 个 Python 文件 / 723 项 / 约 15 秒；评测脚本 11 个；报告 32 份。
`check_deps.py` 检查 70 个在线链文件、13 个 retrieval 文件。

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
| ⑥ 模板降权 + 分组打包 | `dup_group` 非空 ×0.7；按文档分组取 M 份，每文档保底 1 块、单文档 1500 token 上限；补充通知显式引用的主规程额外补齐 | `LAM=0.7`、`GROUP_DOC_LIMIT=4`、`PER_DOC_CAP_TOKENS=1500` | +1.39pp |

**分档消融（每档只改一处，R02）**：

| 档 | 配置 | recall@5 | strict@5 | MRR |
|---|---|---:|---:|---:|
| 1 | 归一 + 语义路 | 0.7642 | 0.5044 | 0.8444 |
| 2 | + BM25 + RRF | 0.7919 | 0.5333 | 0.8870 |
| 3 | + 混合重排 | 0.8021 | 0.5533 | 0.8893 |
| 4 | + 条件化版本过滤 | 0.8204 | 0.5844 | 0.9059 |
| **产品** | **+ 模板降权** | **0.8339** | — | — |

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

## 6. 编排（`agents/`，模型驱动）

```
START → route ─┬─ policy ──(create_agent: 模型 ⇄ rag_search 循环)──→ finalize → END
               ├─ smalltalk（固定回复）──────────────────────────────→ finalize → END
               └─ offtopic（固定拒答）───────────────────────────→ finalize → END
```

### 6.1 路由

三分类：规则寒暄短路 → 模型 JSON 判定 → 兜底**升格**到 `policy`。
失败方向选「升格」而不是「拒答」：路由错了顶多答得不好，落到拒答则是用户无法解释的失败。
`route` 的模型调用带 `tags=["nostream"]`，它吐的 JSON 不进答案流。

### 6.2 工具循环

- 唯一工具 `rag_search(query)`，输入只有 `query`；输出 `content_and_artifact`，模型看证据文本，应用层拿当前轮累计 `EvidencePack`；
- 模型自己决定调不调、要不要换问法；`tool_call_budget` 将同一轮检索硬限制为 2 次，框架级 `RECURSION_LIMIT=25` 兜底；
- 多次检索按 chunk_id 去重，rank 跨调用连续，二次空检索不会丢弃首次有效证据；
- policy 最终答案使用 `AnswerDraft` 结构化输出，模型只给 claim/rank，程序校验并渲染引用，原始 JSON 不进入 SSE；子图未返回 AnswerDraft 或 rank 校验失败时，仅用已有消息做一次无检索结构化修复；
- policy 包装节点通过 `build_policy_context_messages` 仅把最近 8 轮（默认 `MEMORY_CONTEXT_TURNS=8`，剥离历史轮次 `ToolMessage` 检索原文）与超窗早期滚动摘要传给模型，checkpointer 仍保存全部原始消息供历史条款抽屉投影；
- `create_agent` 是子图，流式必须开 `subgraphs=True`；
- 观测走类型化 `AgentConfigurable["trace_recorder"]`，不进 state。

### 6.3 终态与归因

`finalize` 写 `status` / `trace` / `history` / `turns`，并在已完成轮次超出 `MEMORY_CONTEXT_TURNS - 1` 时通过 `summarize.py`（`nostream` + 规则降级）增量更新 `summary` / `summarized_turn`；答案与证据从当前轮 messages / ToolMessage artifact 派生。
`status` 九态：`ok` / `empty_query` / `no_retrieval` / `retrieval_error` / `no_evidence` /
`insufficient_evidence` / `citation_invalid` / `generate_error` / `offtopic`。其中 **`no_retrieval` 是模型驱动特有的失败形态**——模型一次工具都没调；
`insufficient_evidence` 表示有证据但模型明确承认不足以回答；`citation_invalid` 表示答案引用编号超出当前证据范围。

归因不靠模型自述：trace 分为 `RouteTrace` / `ToolSuccessTrace` / `ToolErrorTrace`，
记录路由理由、工具查询、耗时、状态、来源与错误。路由模型接收最近 6 轮问答上下文（超窗时前置早期摘要），
`source` 由程序设置；`verdict.judge` 与 `errors` 分别从路由来源和终态/trace 派生。

### 6.4 与旧编排的关系

旧五节点（`prepare → retrieve → assess → rewrite/expand → generate`）**已删除**（2026-11-28，
连同 `tests/workflow/`）。判据与生成节点的复现脚本已清理，相关实验报告保留为历史证据。
**代价**：没有「模型驱动 vs 判据驱动」的对照评测，换代收益缺一组可比数字。

---

## 7. 服务与前端

15 个路由：认证 5 个（`POST /api/auth/register` · `POST /api/auth/login` · `POST /api/auth/refresh` · `POST /api/auth/logout` · `GET /api/auth/me`，纯标准库 HS256 双 Token JWT + `scrypt` 密码哈希 + HttpOnly Refresh Cookie 轮换）+ 业务 10 个：`POST /api/sessions/{session_id}/messages`（SSE，会话须先登记、归属不符开流前 404）· `GET /api/sessions/{session_id}/messages`（历史分页，游标用 turn）· `POST /api/runs/{run_id}/cancel`（200，幂等）· `GET /api/models` · `/api/health` ·
`POST /api/sessions`（首次 201 / 幂等命中 200）· `GET /api/sessions` · `GET|PATCH|DELETE /api/sessions/{session_id}`（GET 只回元数据）

关键实现取舍：
- 图与 HTTP 跑在**同一个事件循环**（`run.astream` → `graph.astream`），SSE 端点本身是异步生成器
- SSE 出口 = `EventSourceResponse` + 逐帧 `ServerSentEvent`：`start`（认证与占用成功后）→ `delta*` →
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
  `turns`（全量按轮日志，给 `GET /api/sessions/{id}/messages` 分页与摘要数据源）及 `summary` / `summarized_turn`（同会话超窗滚动摘要）；模型上下文走 8 轮去冗余滑窗 + 早期摘要。详情接口只回元数据；
  分页游标是本页最小 `turn`，页内升序，前端整页 prepend 即可
- **统一异常**：`services/errors.py` 只定义领域错误（`code` + 默认文案）；`api/errors.py` 的
  `_STATUS_BY_ERROR` + `status_for()` 按 MRO 映射成 400/404/409/499，未登记者 500。四类 handler
  统一输出 `{"code","message","data","request_id"}`（`data` 空时为 null），
  request_id 由 ASGI 中间件生成并回写响应头；流内仍只能写 `error` 帧
- **工具层只保留异步入口**：`rag_search` 用 `StructuredTool(coroutine=apolicy_search)`，
  输出 `content_and_artifact`；模型 `OpenAICompatibleChat` 使用原生 `_astream` / `_agenerate`，
  异步 token 回调 `await on_llm_new_token`；SSE 行解析统一在 `_parse_sse_line`
- 校验做成依赖（`_checked`），否则开流之后写不出 400
- 会话状态从 checkpoint **单一真源**投影，不另建索引表；历史消息接口按需从 `messages` 的 `rag_search` artifact 投影条款原文
- `preflight(strict=True)`：Qdrant / TEI 不可达就拒绝启动，不静默降级

前端：`frontend/` 是 React + Ant Design 源码（Vite MPA），构建产物位于 `frontend/dist/`，由 FastAPI 同源托管在 `/`。
保留 `/`（对公账户首页，含登录/注册入口与 6 项账户产品卡片）和 `/advisor`（登录后使用的制度问答）两个入口；`mock-api.js` 自动探测 `GET /api/models`：
后端可用时直连真实 `/api/*` 接口，不可用时回退浏览器内 `localStorage` Mock（支持 `?api=real` / `?api=mock` 强制切换）。
已接入双 Token JWT 登录拦截与自动刷新、停止生成（`POST /api/runs/{run_id}/cancel`）与刷新后历史条款引用抽屉。

---

## 8. 提示词体系

在线只用 `answer.md`（`agents/prompt.py` 取 system 段再拼工具使用规则）+ 2 个共享片段
（`domain` / `history`）。`answer.md` 只有 system 段，问题与证据由 agent 消息与 ToolMessage 承担；`assess.md` / `rewrite.md` 不在在线路径，仅作历史设计资料。
`prompt_sha` 进 `meta` 做溯源。

**`answer.md` 的三条硬约束**（这是「证据约束生成」的落地）；工具使用规则不写在提示词文件里，
由 `agents/prompt.py` 在 system 段后拼接（4 条硬约束）：
1. 只使用证据内容，不足时明确说缺什么，不猜测、不用常识补齐
2. 每条结论后标 `[编号]`，编号必须是证据序号，无对应证据的结论不写
3. 版本冲突时先说明适用哪一版及依据，再给结论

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
| 检索 | recall@5（450 题，最新报告） | **0.8339** | `retrieval_eval.md` |
| 检索 | strict@5 / MRR（tier4） | 0.5844 / 0.9059 | 同上 |
| 检索 | 历史产品跑次 | 0.8335 / MRR 0.9071 | `batch_b_table_ablation.md` 等 |
| 检索 | 难集 recall@5 | 0.7913（原 0.7753） | `decomposition_eval.md` |
| 检索 | 合并题 recall@5 | 0.6720（原 0.6080） | 同上 |
| 生成 | 引用合法率（100 题） | 100%（仅该批样本） | `graph_eval_*.json` |
| 生成 | 引用覆盖率 | 0.553 / 0.617 / 0.600（试点/开发/留出） | 同上 |
| 端到端 | 40 题真模型（早期跑次） | 零错误、越界 1/40、32.0s、TTFT 13.6s | `graph_eval_end_to_end.md` |
| 端到端 | 覆盖率 / hedging | 0.622 / 0.50 | 同上 |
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
| 离线链 / 六步检索 / **模型驱动编排（agents）** / FastAPI+SSE / 前端 / 会话记忆 | 完成 |
| 单元测试 723 项、`check_deps` exit 0、Ruff / format / mypy（81 文件）全过 | 实测通过 |
| 真模型三渠道（aliyun / deepseek / xiaomi） | 已打通；HM003/HC006 最终验收通过 |
| 多意图/多地域分解 | 已接线，合并题 +6.40pp、难集 +1.60pp、450 题零回归；显式多地域按地域并发拆分 |
| **LLM 判据（ISSUP）** | 已随 workflow 删除；报告结论保留，复现脚本已清理 |
| 改写干预 / 启发式判据 / hedging 判据 | 均已否证 |
| 长期记忆 | 未实现 |
| **块级可答性指标（C3）** | 缺失：76 题金块可定位，进 top-5 仅 36 |
| 真实改写挽回率（C7） | 未测（现有是 oracle 上界） |
| 前端渲染 | 已完成桌面 Chrome 验收（账户首页 / 制度问答 / 引用 / 会话 CRUD / `/advisor` 直达刷新） |
| mypy | **零错误** |
| 产品化缺口 | 细粒度 RBAC、分布式限流、异步任务队列、OTel 可观测、计费配额、管理后台均未实现；基础 HS256 双 Token JWT 登录鉴权已落地 |
| `docs/` 设计稿 | 已 gitignore、内容滞后、**不可作为事实依据** |

---

## 11. 毕设改造路线图

### P0（决定分数）

1. **论文叙事重构**：从「我构建了一个 Agentic RAG 系统」改为「我建立了一套可归因的
   评测方法，并用它证伪了 Corrective RAG 中被默认有效的机制」。
2. **最近契约变更后的真模型回归**：messages 裁剪、Tool artifact、异步回调修复后，重跑小规模端到端并核对 trace / SSE / API。

### P1（堵漏洞）

3. **C3 块级可答性指标**：当前 `doc_recall@5 = 0.8339` 是文档级，块级支撑不足。
4. **移动端 / 跨浏览器适配**：桌面 Chrome 已验收，答辩前仍需过一遍小屏和刷新路径。
5. **多 worker 会话与 PostgreSQL checkpointer**：当前锁与单进程 SQLite checkpointer 仅适合单进程。

### P2（提升）

6. **路由 Structured Output 真模型回归**：契约已接入，需用真实模型核对工具调用、解析失败兜底与 `nostream` 流式行为。
7. 长期记忆与真实身份认证。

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
| 本文件 | 高 | 全景地图与答辩档案（2026-12-06 核对） |

---

## 13. 三条给答辩的底线表述

1. 我不是没做出东西——我证明了这条路在本语料条件下走不通，并给出了机理。
2. 我的每一个关键数字都能用命令复现（32 份报告，引用时注明跑次与口径）。
3. 我记录了自己被否证的 21 个方案，包括我一开始最看好的那个。
