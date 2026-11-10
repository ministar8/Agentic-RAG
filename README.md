# Agentic RAG · 制度类知识问答系统

> 本科毕业设计。用 LangGraph 显式编排一个**自纠正**的检索增强生成系统：检索后自评证据质量，不足则改写查询重试，超限则降级并标注证据不足。
>
> 领域：对公账户运营制度问答。数据：**bank-rag-benchmark**（100 份制度 PDF / 450 条标注案例，CC BY 4.0）。

**当前状态：加载 / 切分 / 索引已完成，进入检索链路实现。**

| 阶段 | 产出 | 状态 |
|---|---|---|
| 文档加载 | 100 个 Markdown + 指纹清单 | ✅ 9 项断言全过 |
| 切分 | 491 块 + 近重复标注 | ✅ 12 项断言全过 |
| 索引 | 491×1024 向量 + 450 题评测集 | ✅ 8 项断言全过 |
| 检索链 | 语义路 + 关键词路 + 融合 + 重排 | 待做 |

---

## 定位

**Agentic RAG 的 Corrective RAG（自纠正）分支**，且是**显式编排的 agentic workflow**——是否重试、如何改写、何时降级，由状态图的边决定，不由模型临时决定。这样做的代价是自主性弱一点，换来的是**可复现、可评测、可归因**，而这三点正是本文要研究的东西。

## 技术栈

| 层 | 选型 | 边界 |
|---|---|---|
| 组件 | LangChain | **只在生成侧**用 `ChatModel` / `ChatPromptTemplate` / `@tool`；**不用 LCEL、不用 `BaseRetriever`、不用 `create_agent`、不用任何框架 RAG 链** |
| 控制流 | LangGraph `StateGraph` | 节点、条件边、循环边界、执行痕迹 |
| **检索** | **100% 自研** | 查询理解 / 多路召回 / RRF 融合 / 重排 / 打包 / 证据包 / 失败归因全部自研；`retrieval/` **零框架依赖**，逐档验证 |
| 服务 | FastAPI | 两个路由 + 静态托管 |
| 前端 | 原生 HTML / JS / CSS | 无构建工具，双击即开 |

## 目录

```
Agentic-RAG/
├── docs/                    设计文档（唯一真相）
├── src/
│   ├── core/                配置 · 客户端 · 模型工厂
│   ├── ingestion/           离线：加载 → 切分 → 向量化 → 入库
│   ├── retrieval/           在线：归一 → 召回 → 融合 → 重排 → 打包
│   ├── tools/               检索工具封装
│   ├── workflow/            LangGraph 状态图与节点
│   ├── memory/              短期会话 + 长期偏好
│   ├── prompts/             提示词模板
│   └── service/             FastAPI 服务层
├── evals/                   评测工具与题库（不进服务进程）
├── static/                  前端页面
├── scripts/                 一次性运维脚本
└── tests/                   单测（链路稳定后再写）
```

**在线链与离线链并列，都只依赖 `core/`，彼此不互相依赖。**

```
在线  service → workflow → tools → retrieval ─┐
离线  loaders → chunking → indexer ───────────┴→ core/
```

`core/` 放共用能力（`config` / `embedder`）。**在线链不许 import `ingestion/`**——
否则单独部署在线服务时得把 PDF 解析库一起带进镜像。`retrieval/` 现在只依赖 `core/`。

## 文档

| 文档 | 内容 |
|---|---|
| [DECISIONS](docs/DECISIONS.md) | **决策台账：哪些已锁定、哪些还没定**（讨论前先看这张） |
| [00-设计总纲](docs/00-设计总纲.md) | 定位、题目、架构分层、技术立场、评测设计、论文映射、答辩预案 |
| [01-最小框架计划](docs/01-最小框架计划.md) | 图设计（节点/状态/条件边/循环边界）、依赖版本、实施顺序 |
| [02-包结构设计](docs/02-包结构设计.md) | 目录结构、层包映射、依赖规则 |
| [03-检索链路设计](docs/03-检索链路设计.md) | 离线四步 + 在线六步、证据契约、7 类失败归因、五档实施 |
| [04-数据方案](docs/04-数据方案.md) | 数据集、语料结构、chunk 与 metadata、450 题用法、指标口径、六条锁定项 |
| [05-切分与索引设计](docs/05-切分与索引设计.md) | 切分的六种策略实测对比、块字段、9 项断言；索引 |
| [06-数据加载设计](docs/06-数据加载设计.md) | 加载细化：清单校验、页级去噪、文档头解析、Markdown 产物规范 |
| [07-数据目录与产物设计](docs/07-数据目录与产物设计.md) | **三层数据分层**：原始层 / 中间产物层 / 索引层，进仓库规则与逐层重建表 |
| [08-向量化与索引设计](docs/08-向量化与索引设计.md) | 归一化与余弦、query 前缀（实测 +4.1pp 显著）、维度选择、分数分布实测 |
| [09-Qdrant向量库设计](docs/09-Qdrant向量库设计.md) | Collection / payload 索引 / HNSW 双阈值 / exact-ANN 双路径 / gRPC |
| [10-领域关系索引设计](docs/10-领域关系索引设计.md) | **仅设计、未实现**：文档头部关系边的抽取、四类边、断言、触发条件 |

## 核心设计要点

**检索链对外只有一个接口**：`retrieve(query, top_k, filters) -> EvidencePack`。上层拿不到中间候选池，链路可整体替换、独立评测。

**失败可归因**：每个失败题都落到一个互斥标签上——`QUERY_LOST` / `RECALL_MISS` / `WRONG_VERSION` / `FUSE_LOST` / `RERANK_LOST` / `PACK_LOST`。追着目标文档走完全程，看它消失在哪一步。

**分档验证，每档只改一处**：语义路（基线）→ +关键词路+RRF → +重排 → +版本状态过滤 → +查询改写。每档用一组针对性题型验证，增益可单独归因。

## 数据

外部数据集不进仓库，放在 `data/external/bank-rag-benchmark/`：

```
documents/                                 100 份制度 PDF，265 页，25 万字
bank-rag-benchmark-test-cases.xlsx         450 条案例（问题 / 类型 / 难度 / 预期答案 / 应命中文档）
```

来源 `https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark`（CC BY 4.0）。
下载后跑 `python scripts/probe_dataset.py` 核对：100 份 / 265 页 / 251,317 字 / 450 条。
**抽取后的 chunk 清单要进仓库**，原始 PDF 不入库。

## 快速开始

待第 1 档实现完成后补充。
