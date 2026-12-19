  当前编排架构：LangGraph + LangChain 模型驱动

> 本文描述唯一在线编排。历史五节点 workflow 与复现脚本已删除；相关实验报告保留为历史证据。
> 设计真源是代码与本文件，`docs/` 不作为事实依据。

   1. 职责边界

| 层 | 负责 | 不负责 |
|---|---|---|
| LangGraph | 图拓扑、状态归并、checkpointer、子图执行 | 检索算法、HTTP 映射 |
| LangChain | `BaseChatModel`、Message、`StructuredTool`、Tool Schema | 业务编排 |
| `agents/` | 单循环 policy 包装、引用归一化与核验、终态派生、执行入口 | Qdrant / TEI 传输细节 |
| `tools/` | 模型 4 工具能力面（检索 / 目录 / 原文精读 / 版本对比） | 暴露检索实验参数 |
| `retrieval/` | 零框架检索策略与 `EvidencePack` | 模型决策、会话状态 |
| `api/` | 路由、请求体模型、SSE 帧、状态码映射、信封 | 写 SQL、跑图 |
| `services/` | 会话用例、事务边界、运行取消、领域异常 | 任何 HTTP 概念（状态码、Header、帧） |
| `stores/` | SQL 与表结构（sessions / runs / users / refresh_tokens） | import 上层 |
| `src/main.py` | 组合根：选实现、装中间件、生命周期 | 业务逻辑 |

   2. 拓扑

```text
START → policy（Token 双水位线去冗余滑窗 + 批量摘要 → create_agent）→ finalize → END
```

- `policy`：`create_agent` 子图，寒暄回应、域外拒答与业务检索全部在单循环内由模型自主决策，按需调度 4 工具矩阵（`rag_search`、`list_policy_catalog`、`get_policy_document`、`compare_policy_versions`）；`rag_search` 同轮硬上限 2 次，结构化工具独立软上限 3 次。
- `finalize`：派生 `status` / `trace` / `turns`（并经零耗时正则 `bad_citations()` 守住引文合法性底线），不写重复的答案或证据字段。
- `RECURSION_LIMIT=14`：框架级工具循环刹车。

   3. 文件职责

| 文件 | 职责 |
|---|---|
| `src/agents/contracts.py` | `ChatModelFactory`、`AgentConfigurable` 与响应侧共享 TypedDict |
| `src/agents/schemas.py` | `AgentState`、Intent/Status、turns reducer |
| `src/agents/messages.py` | 轮次选择、文本读取、当前轮证据 artifact 投影 |
| `src/agents/answer.py` | 引用格式归一化（`normalize_answer_citations`）与零耗时越界核验（`bad_citations`） |
| `src/agents/policy_node.py` | Token 水位线去冗余滑窗 + 滚动摘要注入、`answer_system_prompt`、`emit_stream_event`、SSE 工具进度与答案回写 |
| `src/agents/summarize.py` | 超窗早期轮次增量滚动摘要（`nostream` + 规则降级） |
| `src/agents/finalize_node.py` | status / trace / turns 收尾与按需滚动摘要 |
| `src/agents/nodes.py` | 共享 `AgentNode` 协议与早期 checkpoint 历史过滤兼容常量 |
| `src/agents/graph.py` | 外层图 + 4 工具 `create_agent` 子图 + 参数化 Graph 类型 |
| `src/agents/response.py` | `ChatResponse` 与 `AgentState` 投影 |
| `src/agents/run.py` | `astream` / `arun`、运行配置、判别式事件类型（`token`/`status`/`done`）、token 过滤 |
| `src/tools/agent_tools.py` | 语义混合检索工具 `rag_search(query)` |
| `src/tools/policy_tools.py` | 制度目录 `list_policy_catalog`、全文/章节精读 `get_policy_document`、版本对比 `compare_policy_versions` |
| `src/tools/contracts.py` | `POLICY_TOOL_NAMES`、ToolTrace 三类契约与 `ToolConfigurable` |

   4. Tool 契约（4 工具矩阵）

- 工具清单（`POLICY_TOOL_NAMES`，共享同一轮 `evidence_recorder` 与独立调用预算：`rag_search` 2 次、结构化工具 3 次）：
  1. `rag_search(query)`：走六步检索链（`await aretrieve(..., group_docs=2, include_other_chunks=False)`），仅暴露 `query: str`；在线场景仅展开命中块及相邻上下文，并在尾部附带其他候选制度提示（渐进披露），450 题离线基线仍使用默认全展开参数；
  2. `list_policy_catalog(keyword?, status?)`：基于内存 `CorpusStore` 聚合制度目录与生效状态，向模型输出紧凑元信息与章节清单（不倾倒全文首块），`artifact` 保留代表块以支持前端溯源与引文核验；
  3. `get_policy_document(doc_id, section?)`：按编号精准读取整篇制度或指定章节；章节未命中回退全文或触发 token 预算截断时显式告知可选/剩余章节；
  4. `compare_policy_versions(target, doc_ids?)`：支持同版本族对比、显式多编号（`doc_ids` 或行内多编号）及跨地域/多主体对比查询。
- 所有工具统一异步执行，输出 `response_format="content_and_artifact"`：
  - `content`：`query_status=...` + 编号证据文本，供模型阅读与引用；
  - `artifact`：当前轮累计 `EvidencePack`，供应用层溯源、响应与审计；按 `chunk_id` 去重，`rank` 跨工具调用连续递增。
- `RunnableConfig` 携带观测、检索依赖与轮级控制器：`trace_recorder` / `retrieval_context` /
  `evidence_recorder` / `tool_call_budget`。

   5. State 与消息所有权

`AgentState` 当前包含 8 类键：

```text
messages
turn / route / status / trace / meta
turns
summary / summarized_turn
```

- `messages` 是完整对话唯一真源，跨轮累积并持久化（完整保留各轮 `ToolMessage` 供历史证据抽屉回溯）。
- policy 节点用 `build_policy_context_messages` 按 Token 预算（`MEMORY_TRIGGER_TOKENS=3000` / `MEMORY_MIN_RECENT_TURNS=2` / `MEMORY_MAX_TURNS=20`）与 `summarized_turn` 构造窗口：过滤闲聊/拒答轮，跳过已并入 `summary` 的早期业务轮，剥离历史 `AIMessage(tool_calls)` 与大体积 `ToolMessage` 检索原文，仅保留纯净业务问答；当前轮完整保留；若存在早期滚动摘要 `summary`，在头部以带护栏边界的 `SystemMessage` 注入。
- 子图显式 `checkpointer=False`；包装节点只保留配对的检索消息，并把归一化引文后的自然 Markdown 答案作为最终 `AIMessage` 回写。
- `turns` 按轮去重累加，供 `GET /api/sessions/{id}/messages` 分页与超窗摘要数据源；长会话记忆由 `build_policy_context_messages` 与 `summary` 承担。
- 问题：最近一条 HumanMessage。
- 答案：当前轮最后一条非工具调用 AIMessage。
- 证据：当前轮最后一个业务工具（`POLICY_TOOL_NAMES`）`ToolMessage` artifact，其内容为累计证据包。
- `question` / `answer` / `last_pack` / `route_reason` / `errors` 不再进 state。

   6. 观测与配置契约

- `ToolTrace = RouteTrace | ToolSuccessTrace | ToolErrorTrace`（`RouteTrace` 保留用于兼容历史 checkpoint）。
- 工具成功 trace 必填查询、状态、证据数、来源、top score、耗时与 turn。
- 工具失败 trace 必填查询、错误、耗时与 turn。
- `ToolConfigurable`：`trace_recorder` / `retrieval_context` / `evidence_recorder` /
  `tool_call_budget`；后两者按问答轮次创建，不进 checkpoint。
- `meta.prompt_sha` 由 `prompt_fingerprint()` 生成，覆盖全套在线提示词版本与 SHA-256 指纹。
- `verdict.judge` 默认归因 `model`（兼容历史 checkpoint 的 `route` trace）；`errors` 从终态与工具 trace 派生。
- `AgentConfigurable` 扩展 `thread_id` / `channel_id`；`thread_id` 是 LangGraph 的键名，业务层统一称 `session_id`，只在 `agents/run.py`、`memory/sessions.py`、`session_access.py` 构造 `configurable` 时映射。
- `ChatModelFactory` 是 Protocol：`(channel_id, model) -> BaseChatModel`。
- 会话轮次日志统一写入 `turns`（按轮去重累加并记录 `route`，供 `GET /api/sessions/{id}/messages` 分页与摘要数据源），并在未摘要业务轮累计达到高水位 `MEMORY_TRIGGER_TOKENS`（默认 `3000`）时批量压缩回落至低水位 `MEMORY_KEEP_TOKENS`（默认 `1500`，且至少保留 `MEMORY_MIN_RECENT_TURNS=2` 轮完整原文），更新 `summary` / `summarized_turn`（未达高水位零额外 LLM 调用）。读路径 `memory/sessions.py` 仍保留对老 checkpoint `history` 字段的只读回退。

   7. 执行与 SSE

- `astream(...)` 产出 `("status", StreamStatusPayload)`、`("token", str)` 与 `("done", AgentState)`。
- `arun(...)` 通过 `to_response` 返回 `ChatResponse`。
- 服务层 `ChatService` 把 `astream` 的原始终态投影为 `ChatResponse`，再附 `session_id`。
- 后台滚动摘要模型调用带 `tags=["nostream"]`，摘要文本不进入答案流。
- `policy` 主模型移除 `nostream` 标签，最终答案直接以原生 `AIMessageChunk` 流式输出 Markdown 文本；`policy_node.py` 仅通过 LangGraph `get_stream_writer` 推送工具执行与深度思考 `status` 进度帧，结束后由 `normalize_answer_citations()` 统一引文格式并由 `finalize_node` 做越界校验。取消或退出时各流式层均在 `anyio.CancelScope(shield=True)` 中 `aclose()` 释放上游连接。
- `graph.astream(..., stream_mode=["messages", "custom", "values"], subgraphs=True)`。
- SSE 协议（`PROTOCOL_VERSION = 2`，载荷契约见 `api/contracts.py`）：

  | 事件 | 次数 | data |
  |---|---|---|
  | `start` | 1，认证与占用成功后 | `protocol_version` / `request_id` / `session_id` / `run_id` / `user_message_id` / `assistant_message_id` / `model` |
  | `status` | 0～N | `{stage, label, n_docs?, n_evidence?}`（思考、检索/目录/精读/对比、命中数） |
  | `delta` | 0～N | `{text}` |
  | `done` | 1 | `ChatResponse` + `session_id` + `run_id` |
  | `error` | 1 | `{code, message, request_id, run_id, retryable}`；用户主动停止时为 `code=CANCELLED` |
  | `: ping` | 任意 | 无 data；SSE 注释行，前端 `parseBlock` 因无 `event` 键自动忽略 |

  帧序 `start → status* → delta* → (done | error)`，之后关流；`run_id` 与 `runs` 表主键同值，
  占用失败时无 `start`、error 的 `run_id` 为 null。`start` 之前失败只可能是占用/
  归属类错误，参数类错误在开流前就以 HTTP 4xx 结束。

   8. 模型协议

`OpenAICompatibleChat` 只依赖 `langchain-core`：

- `_payload_messages` 支持 tool 角色与 `assistant.tool_calls`。
- `bind_tools` 用 `model_copy` 固化 OpenAI tools schema，并将 LangChain 的 `tool_choice="any"` 规范化为 OpenAI 标准 `"required"`。
- `_agenerate` / `_astream` 都是原生异步出口；同步 `_generate` 是墓碑。
- `_aopen` 只在连接阶段重试 429 / 5xx / 网络错误并记录 `WARNING` 日志，4xx 与结构错误立即失败。
- 流式解析统一在 `_parse_sse_line`：工具调用增量透成 `tool_call_chunks`，支持推理模型 `reasoning_content` 思考信号检测、思考停滞超时与总流式截止保护。
- 异步 token 回调使用 `await run_manager.on_llm_new_token(...)`。
- `StubChat` 保持无状态，只验证图与协议，不代表真实模型效果。

   9. 服务与组合根

`src/main.py` lifespan 组装：

- `build_retrieval_context()`（内含支持原子 `reload()` 的 `CorpusStore`）
- `build_chat_model` 作为 `ChatModelFactory`
- checkpointer + `SessionStore`
- `ChatService` + `SessionService` + `KnowledgeService` + `RunStore`（`runs` 表，与 `sessions` 同库）

知识库在线热更新（`GET/POST/PATCH/DELETE /api/knowledge/documents`）经 `KnowledgeService` 串行写锁（event-loop 级 `asyncio.Lock`）执行：`.md`/`.txt` 切块 → 分批向量化写入 Qdrant（`batch_size=64`）→ 同步 `chunks.jsonl` → `CorpusStore.reload()` 单飞锁局部构建并原子替换内存索引与 BM25，零停机生效。

路由只做边界校验和 SSE / HTTP 映射；会话归属裁决在 `session_access.authorize_session`。
`ChatService` 在发 `start` **之前**先向 `runs` 表插一行 `status="running"` 的占位（`run_id` /
`session_id` / 模型 / 渠道 / 时间），终态再按 `run_id` upsert 覆盖成真实摘要（终态、路由、`prompt_sha`、
延迟、工具调用次数、trace JSON）；执行抛异常时同一行改成 `generate_error`。这样 `start` 帧给出的
`run_id` 在整个流式期间都能查到行，不会出现「有 id 没记录」的窗口。写失败只记日志，不影响回答。
删除会话时依次清 checkpoint、`runs`、`sessions` 元数据：`runs` 随会话删除而不保留（无会话即
不可达，留下只会污染全局状态分布统计）。元数据最后删，作为「删没删完」的判据，任一步失败都能
整体重试（各步幂等）；重复删除、删除不存在或他人的会话都返回 404，忙会话 409。
聊天与删除都先 `try_claim` 再授权，避免删除在授权与占用之间穿插；占用锁是进程内
`set + threading.Lock`，不排队。聊天的占用放在路由依赖 `_claimed_session` 里（UUID → 占用 →
归属），都在响应构建前完成，所以忙会话返回**真正的 HTTP 409 + JSON 信封，不产生任何 SSE 帧**；
服务层收到 `claim=False` 后不再自己占用/释放，释放由依赖的 `yield` 清理负责。
落到生成器内部的失败（图执行、模型调用）此时已是 200，只能发 `error` 帧。

取消是第三条收尾路径：`POST /api/runs/{run_id}/cancel` 全幂等，掐到了回 `{"cancelled": true}`，
已经结束 / 从没开始 / 属于别人回 `{"cancelled": false}`，两种都是 200（「没任务」不是错误，
前端连点停止不必写容错分支）。`run_control` 注册表里
的 `anyio.CancelScope` 被 `cancel()`，作用域只包住「`start` + 图执行 + `done`」，退出时吞掉
`CancelledError`，于是 `ChatService.stream` 还能补一帧 `error(code=CANCELLED)`，前端把气泡收成
「已停止」而不是「连接断了」；`runs` 行写 `cancelled`（`error="Cancelled"`），单独成一档，不并入
`generate_error`，否则「用户不看了」会被算成系统失败。`done` 之后才到达的取消不会改写终态
（`completed` 旗标）。客户端直接断连走 `except anyio.get_cancelled_exc_class()`：只写记录、
不再发帧。注册表只在进程内，多 worker 部署下取消会打空。
checkpointer 无删除能力时整次删除失败。

   10. 验证

```bash
uv run python -m unittest discover -s tests -t tests
uv run ruff check .
uv run ruff format --check .
uv run python scripts/check_deps.py
uv run mypy src scripts evals
```

stub 编排验证：

```bash
LLM_PROVIDER=stub uv run python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream
```

需要真实检索时先确保 Qdrant / TEI 已启动，并运行 `uv run python -m src.services.health`。
启动服务用 `uv run python -m src.main --host 127.0.0.1 --port 8000`（`src/main.py` 是唯一组合根）。
真实模型探针与评测可能计费，必须先获批准。

   11. 已知边界

- 会话占用锁只在单进程有效；多 worker 需分布式锁或数据库约束。
- checkpointer 生产服务固定使用 `sqlite`（WAL 模式）；`memory` 仅测试显式使用。
- 模型上下文按 Token 双水位线去冗余滑窗 + 早期批量滚动摘要压缩（支持通过 `MEMORY_*` 环境变量调节），但 checkpoint 仍保存完整消息供历史条款溯源，单会话存储会随轮次增长。
- 已完成 `v2_a10` 40 题真模型全链路与 40 题独立裁判 RAGAS 评测（`0.9707 / 0.8651 / 0.9039`），详见 `data/eval/reports/overview/thesis_experiment_summary.md`；4 工具与在线知识库热更新已完成单测与端到端实测验证。
- 前端源码与构建产物统一收口在 `frontend/`（React + Ant Design + Vite MPA，输出到 `frontend/dist/`），由 FastAPI 同源托管在 `/`；支持双 Token JWT 登录拦截与自动刷新、SSE 阶段进度条与增量流式、停止生成、刷新后历史条款原文抽屉、以及在线知识库管理抽屉。
