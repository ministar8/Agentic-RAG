# HANDOFF · 项目交接

> 先读本文件，再读 `CLAUDE.md`。`docs/` 是历史草稿，不读、不引用。

- 交接时 HEAD：`4c080b7`（2026-11-28）+ 当前未提交改动
- 仓库根：`C:\Users\star\Desktop\Agentic-RAG`
- 项目：本科毕业设计，银行对公账户运营制度问答，模型驱动 Agentic RAG

## 0. 三十秒速览

工程已完整：离线链、六步检索、`agents/` 模型驱动编排、FastAPI + SSE、会话 CRUD、前端。
当前 **469 项离线测试全过**、`mypy src` 零错误、Ruff / check_deps 通过；`data/eval/reports/` 有 32 份报告。

在线编排只有：

```text
route → policy_qa / chitchat / out_of_scope → finalize
```

`policy_qa` 是 `create_agent` 子图，模型自主决定是否调 `rag_search`。
历史 workflow 与复现脚本已删除，相关实验报告保留为历史证据。

## 1. 环境

- conda `Agentic-RAG`，Python 3.12.16。
- Git Bash 推荐直接用 `/d/Anaconda/envs/Agentic-RAG/python.exe`。
- 命令前设置 `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`。
- 本地服务设置 `NO_PROXY=localhost,127.0.0.1`。
- Qdrant `6333/6334`、TEI embed `11435`、TEI rerank `11436` 由本机容器提供。
- 不读 `.env` / `.env.local`；配置校验用 `python -m src.infra.settings`。

## 2. 常用命令

| 用途 | 命令 |
|---|---|
| 架构边界 | `python scripts/check_deps.py` |
| 测试 | `python -m unittest discover -s tests -t tests` |
| lint / 格式 | `ruff check .` / `ruff format --check .` |
| 类型 | `mypy src` |
| 启动自检 | `python -m src.service.health` |
| 检索闸门 | `python -m src.retrieval.chain "<query>" --tier 4 --measure` |
| 编排闸门 | `LLM_PROVIDER=stub python -m src.agents.run "<query>" --stream` |
| 450 题评测 | `python -m evals.retrieval_eval` |
| 分解实验 | `python -m evals.decomposition_eval` |
| 生成侧评测 | `python -m evals.graph_eval --channel-id X --model Y --limit N`（付费） |
| 端到端探针 | `python -m evals.e2e_probe --cases ... --timeout 600 --tag <run-id>`（完整 evidence/trace/SSE error，付费） |
| 端到端报告重算 | `python -m evals.e2e_probe --reeval`（不调模型，保留旧汇总并重算引用合法率） |

## 3. 当前可信指标

以当前 `data/eval/reports/retrieval_eval.md/.json` 为准：

| 档 | recall@5 | strict@5 | MRR |
|---|---:|---:|---:|
| 1 | 0.7642 | 0.5044 | 0.8444 |
| 2 | 0.7919 | 0.5333 | 0.8870 |
| 3 | 0.8021 | 0.5533 | 0.8893 |
| 4 | 0.8204 | 0.5844 | 0.9059 |
| 产品（tier4 + U05） | **0.8339** | — | — |

历史报告中的 0.8335 / 0.9071 等属于更早跑次，引用时必须带报告名与日期。

其他研究结果：

- 难集 100 题：分解后 recall 0.7913（原 0.7753）。
- 跨文档合并 25 题：0.6720（原 0.6080）。
- 生成侧 100 题：引用合法率 100%，覆盖率 0.553 / 0.617 / 0.600。
- 端到端真模型 40 题：零错误、引用越界 1/40、平均 32.0s、TTFT 13.6s。
- 上述真模型结果早于最近类型整理、消息裁剪、路由 Structured Output 与回调修复，尚未重跑。

## 4. 当前架构

### 4.1 离线

```text
PDF → loaders → 100 md → chunking → 491 块 → indexer → Qdrant(1024 维)
```

- 加载 14 项断言；切分 12 项断言；`ChunksMeta` / `ChunkRecord` 在读取时做类型与溯源校验。
- 索引向量层断言失败时保留旧集合；破坏性重建前移除旧元数据，只有集合层断言全过才写新 `index_meta.json`。
- Batch B 表格渲染已回退；541 块那一档作废。
- `DUP_GRAM_FREQ_CAP=60` 是标定参数，不是 bug。

### 4.2 在线检索

```text
归一 → 双路召回 → RRF → 混合重排 → 条件化版本过滤 → 模板降权 + 分组打包
```

公开异步入口：

```python
arun_chain(query, *, tier=1, top_k=5, exact=True, measure=False, ...) -> EvidencePack
aretrieve(query, *, top_k=5, exact=True, group_docs=None, ...) -> EvidencePack
```

`chain.py` 是检索实现主体。多意图与显式多地域分解在检索层完成，不新增图节点；地域子查询并发运行，不增加模型工具调用次数。

### 4.3 编排与 Tool

- 图：`route → policy_qa / chitchat / out_of_scope → finalize`，节点拆为 route_node / policy_node / finalize_node。
- 路由使用 LangChain Structured Output（`RouteResult`），接收本轮问题与最近 3 轮问答上下文；`source` 由程序设置。
- `AgentState`：`messages/turn/route/status/trace/meta/history`。
- `messages` 全量进入外层 checkpoint；policy 子图 `checkpointer=False`，模型只读最近 3 个完整轮次。
- policy 最终答案使用 `AnswerDraft`，模型给出 claim/rank，程序校验并渲染引用；原始结构化 JSON 不进入 messages/SSE。未返回 AnswerDraft 或 rank 校验失败时只做一次无检索结构化修复，校验前仍不产 token。
- `rag_search` 输入只有 `query`，只挂异步 coroutine。
- Tool 输出 `content_and_artifact`：模型看证据文本，应用层拿当前轮累计 `EvidencePack`；按 chunk_id 去重、rank 跨检索连续，同一轮最多检索 2 次。
- `ToolTrace` 分为路由、工具成功、工具失败三类。
- `RunnableConfig.configurable` 使用 `ToolConfigurable` / `AgentConfigurable`。
- `astream` / `arun` 是仅有的异步出口；policy 结构化答案校验前不产 token，校验后从 done 返回；SSE 必须开 `subgraphs=True`。

### 4.4 服务

- 8 个路由：chat、models、health、sessions CRUD。
- `ChatService` 管归属、占用、登记、执行、投影。
- `SessionService` 管 CRUD、checkpoint 投影、删除。
- SSE：`delta` / `done` / `error`。
- 消息 / 证据 / trace 在 checkpoint；标题 / 归属 / 时间在 `sessions` 表。
- 删除同样先占用再授权，先 checkpoint 再元数据；checkpointer 不支持删除时失败并保留元数据，忙会话 409。
- 会话锁是进程内实现，多 worker 部署前必须替换。

## 5. 研究结论：不要重做的路线

- 检索侧相关度判据方向相反；生成侧 hedging 判据留出集塌陷。
- oracle 改写在块级 −3.27pp、文档级 −5.00pp；改写路线已否证。
- MMR、组内硬去重、提高 HNSW ef 等排序干预均无正收益。
- 唯一稳定正收益是多意图结构分解，但收益来自难集特定场景，不能表述为普适能力。
- 历史自纠正逻辑不在在线链；不要重新接回已否证的判据 / expand / rewrite 闭环。

## 6. 当前未完成事项

1. 最近契约整理、messages 裁剪与异步回调修复后，重跑付费真模型端到端评测。
2. 前端浏览器验收（状态标签、SSE、会话 CRUD、模型选择）。
3. 多 worker 会话占用与 PostgreSQL checkpointer 迁移。
4. 真实身份认证；当前 `X-User-Id` 只是演示用归属头。
5. 长期记忆仍是空占位。

## 7. 红线

1. 改 `retrieval/` 必须获明确批准并重跑 450 题。
2. 改切分参数必须重建索引。
3. 不要改 `DUP_GRAM_FREQ_CAP=60` 来“优化性能”。
4. 不要用题库构造词作为生产触发器。
5. 付费 API 调用必须先获批准并说明模型与题数。
6. 不读 `.env` / `.env.local`，不提交密钥。
7. 不擅自提交；提交前 Ruff、format、check_deps、unittest、mypy 全过，不绕过钩子。
8. 不要读取或引用 `docs/`。

## 8. 文档可信度

| 文件 | 用途 |
|---|---|
| 源码 + `CLAUDE.md` | 当前事实与长期规则 |
| `ARCHITECTURE-AGENT.md` | 当前编排契约 |
| `README.md` | 项目叙事与研究记录 |
| `PROJECT_MAP.md` | 答辩证据与否证台账 |
| `data/eval/reports/` | 实验报告；引用时注明跑次与口径 |
| `DESIGN-PG-CHECKPOINTER.md` | 未实施的 PostgreSQL 设计 |

## 9. 立即可做的验收

```bash
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_PROXY=localhost,127.0.0.1
PY=/d/Anaconda/envs/Agentic-RAG/python.exe
$PY -m unittest discover -s tests -t tests     # 469 项 OK
$PY -m ruff check .
$PY -m ruff format --check .
$PY scripts/check_deps.py
$PY -m mypy src
$PY -m src.service.health                       # 需 Qdrant/TEI 在跑
```

450 题评测会覆写 `data/eval/reports/retrieval_eval.*`，重跑前先确认是否需要保留当前跑次。
