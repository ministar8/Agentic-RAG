# Agentic RAG · 制度类知识问答系统

> 本科毕业设计。目标是用 **LangChain 组件 + LangGraph 编排 + 自研 RAG 工具**实现一个**自纠正**的检索增强生成系统。
>
> 领域：对公账户运营制度问答。数据：**bank-rag-benchmark**（100 份制度 PDF / 450 条标注案例，CC BY 4.0）。

**当前状态（2026-11-11）**：离线链、六步检索链、基础设施层、LangGraph 编排层、工具封装与两套评测题库**均已实现并验收**；
**真模型未接（stub 模式）、FastAPI 与前端未实现、`tests/` 为空**。

> ⚠️ **当前环境自检未通过**：Qdrant `6333/6334` 无响应，`11435/11436` 返回 424
> （「不是 embedding / reranker 模型」，端口上的服务与 `.env` 配置不匹配）。
> 下面「快速开始」里所有检索类命令需先恢复服务；历史评测数字仍是有效记录，不因环境暂不可用而失效。

| 层 | 产出 | 状态 |
|---|---|---|
| 文档加载 | 100 个 Markdown + 指纹清单 | ✅ 10 项断言全过 |
| 切分 | 491 块 + 近重复标注 | ✅ 12 项断言全过 |
| 索引 | 491×1024 向量 + Qdrant 集合 | ✅ 13 项断言全过 |
| 检索链 | 六步 + 证据包 + 分档评测（`src/retrieval/`，4 文件） | ✅ **已冻结**，450 题 0.7635 → 0.8321 |
| 基础设施 | `src/infra/`（8 文件：配置 / 日志 / 四个外部客户端 / llm / checkpointer） | ✅ 完成 |
| 编排与工具 | `src/workflow/` + `src/tools/rag_search.py`：五节点图、条件边、流式、出口投影 | ✅ 闸门 2a 通过（stub） |
| 评测数据 | `bench_450.jsonl`（450）+ `bench_hard.jsonl`（100，规则扰动） | ✅ 已生成，可复现 |
| 生成（真模型） | `LLM_PROVIDER=openai` + `.env.local` 填 key | ⛔ 未接入 |
| 服务 / 前端 | FastAPI 路由、SSE、静态页 | ⛔ 未实现（`service/` 目前只有 `health.py` 自检） |
| 单元测试 | `tests/` | ⛔ 空目录，后续设计 |

---

## 定位

**Agentic RAG 的 Corrective RAG（自纠正）分支**，且是**显式编排的 agentic workflow**——是否重试、如何改写、何时降级，由节点写入 `decision`、条件边只做翻译，不由模型临时决定。代价是自主性弱一点，换来的是**可复现、可评测、可归因**，而这三点正是本文要研究的东西。

**三者的关系**：LangChain 只提供组件（模型调用 / 提示模板 / `@tool` 契约）；**它内部的 LCEL 管道不用，编排由 LangGraph `StateGraph` 承担**；自研 RAG 检索链是 agent 的一个工具，`tools/rag_search` → `retrieval.retrieve()`，**调用权归图**。检索链因此可独立评测、整体替换。

## 技术栈

环境：Anaconda `Agentic-RAG`，Python 3.12.16。依赖见 `requirements.txt`：

```
numpy 2.5.4   qdrant-client 1.20.0   pypdf 7.0.0   openpyxl 3.1.5
langgraph 1.2.20   langchain-core 1.7.5
```

端点、端口、超时、模型参数从 `.env` 读取（模板 `.env.example`，27 个键），
由 `src/infra/settings.py` 用标准库解析，不引 `python-dotenv`；密钥放 `.env.local`。
代理由运行环境 `NO_PROXY` 处理，**项目代码不介入**。

| 层 | 选型 | 边界 | 现状 |
|---|---|---|---|
| 组件 | LangChain | `ChatModel` / `ChatPromptTemplate` / `@tool`，**不进 `retrieval/`**；不用 LCEL / `BaseRetriever` / `create_agent` | ✅ 已落地 |
| 控制流 | LangGraph `StateGraph` 1.2.20 | 节点、条件边、reducer、checkpointer、执行痕迹；工具调用权归图 | ✅ 已落地 |
| 检索 | 100% 自研 | 六步链、`retrieval/` 零框架依赖，封装成一个 `@tool` | ✅ 已冻结 |
| 模型 | 自研 OpenAI 兼容 `ChatModel` | 只依赖 `langchain-core`；支持 SSE 流式；429/5xx 重试、4xx 不重试 | ✅ 已落地（stub 模式验证，真模型未接） |
| 服务 | FastAPI | 两个路由 + SSE + 静态页 | ⛔ 未实现 |

## 目录

```
Agentic-RAG/
├── .env.example             配置模板（复制为 .env 生效；.env / .env.local 不进仓库）
├── docs/                    设计文档 3 份（本地保留，不进仓库）
├── src/
│   ├── infra/               配置 · 日志 · 外部客户端（embeddings / reranker / vectorstore / llm / checkpointer）
│   ├── ingestion/           离线：加载 → 切分 → 向量化 → 入库
│   ├── retrieval/           检索策略 4 文件（归一 / BM25 / 六步编排）；已冻结
│   ├── tools/               rag_search.py（@tool 契约）
│   ├── workflow/            state / edges / nodes / response / graph
│   ├── prompts/             rewrite.md · answer.md + 加载与 prompt_sha
│   ├── service/             health.py（启动自检）；FastAPI 未实现
│   └── memory/              空占位
├── evals/                   9 个评测与数据生成脚本（不进服务进程）
├── data/eval/               benches/（题库）+ reports/（实验报告）
├── scripts/                 3 个一次性运维脚本
├── static/                  空（前端未实现）
└── tests/                   空（后续设计）
```

**依赖方向**（由 `scripts/check_deps.py` 静态检查，38 文件）：

```
ingestion/ ──写入──→ infra.vectorstore ←──读取── retrieval/ ──→ infra/
workflow/ ──→ tools/rag_search ──→ retrieval.retrieve()
workflow/ ──→ infra.llm / infra.checkpointer / prompts/ / infra.settings
service/health ──→ 全部（仅启动自检，不进请求路径）
evals/ ──→ infra + retrieval + ingestion（开发期，单向）
```

硬约束：`retrieval/` 不 import `infra.llm` / `infra.checkpointer`（`infra/__init__.py` 保持为空）、
不 import 任何上层包、不依赖 `ingestion/`（运行时语料只从 Qdrant 全量扫描）；
`infra/` 不反向依赖上层。

## 文档

> 设计文档按约定 **`docs/` 不进仓库**，以下链接仅在本机有效。
> 旧版 13 份文档已合并精简，备份在 `data/tmp/docs_backup_20261111/`。

| 文档 | 内容 |
|---|---|
| [00-设计总纲](docs/00-设计总纲.md) | 项目顶层：定位、技术立场（LangChain 组件 + LangGraph 编排取代 LCEL + 自研 RAG 作为 tool）、分层、**当前进度**、范围 |
| [01-离线阶段与数据（已实现）](docs/01-离线阶段与数据-已实现.md) | 加载 / 切分 / 索引 / Qdrant / 数据三层 / 450 题 / 实测结论 / 已落地规则 / **§8 检索链** |
| [02-在线阶段（已实现与待办）](docs/02-在线阶段-已实现与待办.md) | 六步链契约、归因与分档、**LangGraph 编排 v2**、流式、难集诊断、服务与前端待办 |

## 核心设计要点

**检索链对外只有一个接口**：`retrieve(query, *, top_k, exact) -> EvidencePack`。上层拿不到中间候选池，链路可整体替换、独立评测。`top_k` 是证据包条数硬上限（与评测截断位置同义）；归一后无检索价值时返回空包并置 `query_status="empty_query"`。

**分档验证，每档只改一处**（R02，已实现）：语义路 → +关键词路+RRF → +混合重排 → +条件化版本过滤，产品配置再叠模板降权。450 题实测 **0.7635 → 0.7867 → 0.7999 → 0.8204 → 0.8321**，每档均为正增益。被证伪的方案也留了记录：重排接管排序 −0.4pp、相对阈值 −3.9pp、一刀切版本过滤 −3.5pp、关键词路加宽召回 −0.21pp（`docs/01` §8）。

**失败可归因**（已实现）：每个失败题落到一个互斥标签——`QUERY_LOST` / `RECALL_MISS` / `WRONG_VERSION` / `FUSE_LOST` / `RERANK_LOST` / `PACK_LOST`。档 4 的剩余瓶颈：`RERANK_LOST` 133、`RECALL_MISS` 60、`WRONG_VERSION` 7、`QUERY_LOST` 3。

**编排**（已实现，stub 模式验通）：`prepare → retrieve → assess → generate`，证据不足则 `rewrite → retrieve` 回边；决策写在节点里（`decision` 字段），`edges.py` 只做翻译；`graph.stream()` 按 `langgraph_node == "generate"` 过滤 token 后输出 SSE 事件流。所有路径都经 `generate`，保证终态 `answer` 非空。

**当前最大的研究风险**：150 题抽样 / 100 题难集实测，`assess` 的自纠正触发率为 **0%**。难集让首轮 recall 退化 6.50pp，但零参数判据（证据为空 / top-k 无语义命中 / 两路无交集）全都感知不到——瓶颈在**判据设计**，不是题目难度。详见 `data/eval/reports/hard_set_diagnosis.md`。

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

cp .env.example .env          # 本机端点/端口；默认值与代码默认值一致，可先不改
python -m src.infra.settings  # 打印生效值与来源（shell / env 文件 / 代码默认）
python -m src.service.health  # 启动自检：Qdrant / 集合 / embed / rerank / llm / 预热
```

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
LLM_PROVIDER=stub python -m src.workflow.graph "企业开立基本存款账户需要什么材料？" --stream
python -m src.workflow.graph --graph          # 打印 Mermaid 拓扑

# 评测：450 题分档，约 8 分钟；会覆写 data/eval/reports/retrieval_eval.{json,md}
python -m evals.retrieval_eval

# 难查询集：生成 100 题（固定 seed）+ 诊断首轮退化与判据敏感度
python -m evals.make_hard_set
python -m evals.hard_set_diagnose
```

接真模型：在 `.env.local` 写 `LLM_PROVIDER=openai` / `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`，
自检显示 `PASS llm` 后即可用真实流式问答。
