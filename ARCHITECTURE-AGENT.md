# 当前编排架构：LangGraph + LangChain 模型驱动

> 本文描述唯一在线编排。历史五节点 workflow 与复现脚本已删除；相关实验报告保留为历史证据。
> 设计真源是代码与本文件，`docs/` 不作为事实依据。

## 1. 职责边界

| 层 | 负责 | 不负责 |
|---|---|---|
| LangGraph | 图拓扑、状态归并、checkpointer、子图执行 | 检索算法、HTTP 映射 |
| LangChain | `BaseChatModel`、Message、`StructuredTool`、Tool Schema | 业务编排 |
| `agents/` | 路由、policy 包装、终态派生、执行入口 | Qdrant / TEI 传输细节 |
| `tools/` | 模型唯一能力面 `rag_search` | 暴露检索实验参数 |
| `retrieval/` | 零框架检索策略与 `EvidencePack` | 模型决策、会话状态 |
| `service/` | HTTP/SSE、会话用例、组合根 | 编排细节 |

## 2. 拓扑

```text
START → route ─┬─ policy_qa（最近 3 轮 → create_agent）→ finalize → END
               ├─ chitchat（固定回复）────────────────→ finalize → END
               └─ out_of_scope（固定拒答）────────────→ finalize → END
```

- `route`：规则寒暄短路 → 带最近对话上下文的结构化判定（`RouteResult`）→ 原始 JSON 回退 → 失败升格到 `policy_qa`。
- `policy_qa`：`create_agent` 子图，模型自主决定是否调用 `rag_search`；工具侧硬限制同一轮最多 2 次。
- `finalize`：派生 `status` / `trace` / `history`，不写重复的答案或证据字段。
- `RECURSION_LIMIT=25`：框架级工具循环刹车。

## 3. 文件职责

| 文件 | 职责 |
|---|---|
| `src/agents/contracts.py` | `ChatModelFactory`、`AgentConfigurable` 与响应侧共享 TypedDict |
| `src/agents/schemas.py` | `AgentState`、Intent/Status、history reducer |
| `src/agents/messages.py` | 轮次选择、文本读取、当前轮证据 artifact 投影 |
| `src/agents/answer.py` | `AnswerDraft` / `AnswerClaim` 结构化答案与 rank 校验渲染 |
| `src/agents/router.py` | 规则 + Structured Output + 原始 JSON 回退 + 兜底升格 |
| `src/agents/prompt.py` | `answer.md` system 段 + 带版本号的工具使用规则 |
| `src/agents/route_node.py` | 路由 trace 与模型溯源 |
| `src/agents/policy_node.py` | 最近 3 轮模型输入、新增消息回写 |
| `src/agents/finalize_node.py` | status / trace / history 收尾 |
| `src/agents/nodes.py` | 共享 `AgentNode` 协议与固定回复节点 |
| `src/agents/graph.py` | 外层图 + `create_agent` 子图 + 参数化 Graph 类型 |
| `src/agents/response.py` | `ChatResponse` 与 `AgentState` 投影 |
| `src/agents/run.py` | `astream` / `arun`、运行配置、判别式事件类型、token 过滤 |
| `src/agents/metrics.py` | 评测共享的引用与无据断言指标 |
| `src/tools/agent_tools.py` | 唯一工具 `rag_search(query)` |
| `src/tools/contracts.py` | ToolTrace 三类契约与 `ToolConfigurable` |

## 4. Tool 契约

- 输入 Schema：Pydantic `RagSearchInput`，只有 `query: str`。
- 执行入口：只挂异步 `apolicy_search`，内部 `await aretrieve(...)`。
- 输出：`response_format="content_and_artifact"`。
  - `content`：`query_status=...` + 编号证据文本，供模型阅读与引用；
  - `artifact`：当前轮累计 `EvidencePack`，供应用层溯源、响应与审计；按 chunk_id 去重，rank 跨检索连续。
- `RunnableConfig` 携带观测、检索依赖与轮级控制器：`trace_recorder` / `retrieval_context` /
  `evidence_recorder` / `tool_call_budget`。
- `top_k` / `group_docs` / 档位 / 降权系数不进入模型可见参数。

## 5. State 与消息所有权

`AgentState` 当前只有 7 类键：

```text
messages
turn / route / status / trace / meta
history
```

- `messages` 是完整对话唯一真源，跨轮累积并持久化。
- policy 节点用 `recent_turn_messages` 取最近 3 个完整 Human 起始轮次传给模型。
- 子图显式 `checkpointer=False`；包装节点只保留检索消息，并把 AnswerDraft 校验后的文本作为最终 AIMessage 回写。
- `history` 只服务侧栏 3 轮滑窗，不喂模型。
- 问题：最近一条 HumanMessage。
- 答案：当前轮最后一条非工具调用 AIMessage。
- 证据：当前轮最后一个 `rag_search` ToolMessage artifact，其内容为累计证据包。
- `question` / `answer` / `last_pack` / `route_reason` / `errors` 不再进 state。

## 6. 观测与配置契约

- `ToolTrace = RouteTrace | ToolSuccessTrace | ToolErrorTrace`。
- 路由 trace 必填 `node/turn/action/reason/source`。
- 工具成功 trace 必填查询、状态、证据数、来源、top score、耗时与 turn。
- 工具失败 trace 必填查询、错误、耗时与 turn。
- `ToolConfigurable`：`trace_recorder` / `retrieval_context` / `evidence_recorder` /
  `tool_call_budget`；后两者按问答轮次创建，不进 checkpoint。
- 路由模型只接收本轮问题与最近 3 轮问答上下文；`source` 由程序强制设置。
- `meta.prompt_sha` 记录为 `prompt_sha + TOOL_GUIDE_VERSION`，工具指南变化可溯源。
- `verdict.judge` 随路由来源取 `rule` / `model` / `fallback`；`errors` 从终态与工具 trace 派生。
- `AgentConfigurable` 扩展 `thread_id` / `channel_id`。
- `ChatModelFactory` 是 Protocol：`(channel_id, model) -> BaseChatModel`。

## 7. 执行与 SSE

- `astream(...)` 产出 `("token", str)` 与 `("done", AgentState)`。
- `arun(...)` 通过 `to_response` 返回 `ChatResponse`。
- 服务层 `ChatService` 把 `astream` 的原始终态投影为 `ChatResponse`，再附 `thread_id`。
- 路由模型调用带 `tags=["nostream"]`；路由 JSON 不进入答案流。
- policy 模型副本带 `nostream`；最终答案通过 AnswerDraft 结构化生成，rank 校验前不产 token，校验后从 done 返回完整文本。子图未返回 AnswerDraft 或 rank 校验失败时，仅用已有消息做一次无检索结构化修复，不重新检索。
- `graph.astream(..., stream_mode=["messages", "values"], subgraphs=True)`。
- SSE：`delta:{text}` / `done:ChatResponse` / `error:{type,message,request_id}`。

## 8. 模型协议

`OpenAICompatibleChat` 只依赖 `langchain-core`：

- `_payload_messages` 支持 tool 角色与 `assistant.tool_calls`。
- `bind_tools` 用 `model_copy` 固化 OpenAI tools schema；普通检索工具拒绝 `tool_choice`，
  RouteResult/AnswerDraft 等结构化 schema 工具允许 `tool_choice="any"`。
- `_agenerate` / `_astream` 都是原生异步出口；同步 `_generate` 是墓碑。
- `_aopen` 只在连接阶段重试 429 / 5xx / 网络错误，4xx 与结构错误立即失败。
- 流式解析统一在 `_parse_sse_line`，工具调用增量透成 `tool_call_chunks`。
- 异步 token 回调使用 `await run_manager.on_llm_new_token(...)`。
- `StubChat` 保持无状态，只验证图与协议，不代表真实模型效果。

## 9. 服务与组合根

`service.app` lifespan 组装：

- `build_retrieval_context()`
- `build_chat_model` 作为 `ChatModelFactory`
- checkpointer + `SessionStore`
- `ChatService` + `SessionService`

路由只做边界校验和 SSE / HTTP 映射；会话归属裁决在 `session_access.authorize_session`。
聊天与删除都先 `try_claim` 再授权，避免删除在授权与占用之间穿插；占用锁是进程内
`set + threading.Lock`，忙会话直接返回 409，不排队。checkpointer 无删除能力时整次删除失败。

## 10. 验证

```bash
python -m unittest discover -s tests -t tests   # 469 项
ruff check .
ruff format --check .
python scripts/check_deps.py
mypy src                                       # 零错误
```

stub 编排验证：

```bash
LLM_PROVIDER=stub python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream
```

需要真实检索时先确保 Qdrant / TEI 已启动，并运行 `python -m src.service.health`。
真实模型探针与评测可能计费，必须先获批准。

## 11. 已知边界

- 会话占用锁只在单进程有效；多 worker 需分布式锁或数据库约束。
- checkpointer 代码默认 `memory`；持久化部署显式使用 `sqlite`，PostgreSQL 迁移见 `DESIGN-PG-CHECKPOINTER.md`。
- 模型上下文按 3 轮裁剪，但 checkpoint 仍保存完整消息，存储仍会随轮次增长。
- 最近类型整理、消息裁剪与回调修复后，尚未重跑付费真模型端到端评测。
- 前端浏览器验收尚未完成。
