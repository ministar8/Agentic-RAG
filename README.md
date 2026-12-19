# Agentic-RAG · 对公账户制度智能问答系统

面向**银行对公账户运营制度**的端到端 Agentic RAG 系统（语料来源：[bank-rag-benchmark](https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark)，100 份制度 PDF / 450 条标注案例，CC BY 4.0）。

### 核心特性
- **极简单循环多工具 Agent 与同会话长记忆（LangGraph）**：外层收口为 `policy → finalize`（去除了独立 LLM 意图路由与重量级 JSON 输出壳），寒暄、拒答与业务检索全部由 `create_agent` 在单循环内自主调度 **4 工具矩阵**（`rag_search` 聚焦语义检索、`list_policy_catalog` 紧凑制度目录、`get_policy_document` 原文/章节精读与截断提示、`compare_policy_versions` 版本族及跨地域多制度对比）；上下文采用 **Token 双水位线去冗余滑窗**（高水位 `3000` tokens 触发、保留低水位 `1500` tokens 且保底最近 `2` 轮原文）+ **批量滚动摘要**（持久化进 SQLite checkpoint，未达高水位零额外调用）。
- **原生 Markdown 流式输出与零开销引文核验**：答案直接以原生 `AIMessageChunk` 流式推送正文 `delta`（首字延迟低、表达自然），`finalize_node` 经正则归一化与 `bad_citations()` 强制校验 `[n]` 不越界；SSE `status` 帧实时推送思考、检索、目录、精读与对比进度，支持点击停止时屏蔽清理上游连接。
- **零框架六步检索链（`src/retrieval/`）**：查询归一 → 多意图/多地域拆分 → Qdrant 语义 + 本地 BM25 双路召回 → RRF 融合 → TEI Cross-Encoder 重排 + 条件化版本过滤 → 模板降权、文档分组与版本元通告动态补全（A10）；完全不依赖 LangChain / FastAPI，可独立评测替换。
- **在线知识库管理与零停机热更新**：支持 `.md`/`.txt` 在线上传自动切分向量化写入 Qdrant、一键切换现行/废止状态及删除文档；`CorpusStore.reload()` 采用单飞锁 + 局部构建后原子指针替换，毫秒级热生效且不中断线上问答。
- **全栈双 Token JWT 鉴权与严格工程闸门**：纯标准库 HS256 JWT + `scrypt` + HttpOnly Refresh Cookie 轮换与重放全量吊销；AST 架构边界守卫（`scripts/check_deps.py`）、离线单测全过、`mypy src scripts evals` 零错误、`ruff` 零警告。

---

## 系统架构

![Agentic-RAG 系统架构](docs/architecture.svg)

**分层依赖铁律**（由 `scripts/check_deps.py` 静态校验，接入 `pre-commit`）：
- `src/main.py` 是唯一组合根；在线链不 import `src/ingestion/`，底层 `src/infra/` 不反向依赖上层。
- `src/retrieval/` 13 个文件零框架依赖，外部客户端仅通过 `ports.py` + `bootstrap.py` 注入。
- `api → services → stores` 严格单向，HTTP 状态码映射仅存在于 `src/api/errors.py`。

> 编排拓扑、取消机制与状态机细节见 [docs/ARCHITECTURE-AGENT.md](docs/ARCHITECTURE-AGENT.md)。

---

## 技术栈

| 层级 | 技术选型 | 说明 |
|---|---|---|
| **后端服务** | FastAPI + Uvicorn + SSE | 19 个 HTTP 路由（5 认证 + 10 对话/运维 + 4 知识库管理），统一错误信封 `{code, message, data, request_id}` |
| **Agent 编排** | LangGraph 1.2 + LangChain 1.5 | 单循环 `policy → finalize` 状态图 + 4 工具 `create_agent` 子图；原生 Markdown 流式输出与后置引文核验；自研 OpenAI 兼容 `BaseChatModel`（阿里云 / DeepSeek / 小米 / stub） |
| **检索与精排** | Qdrant + 自建 BM25 + TEI | 向量 `bge-m3`（1024 维，REST `6333`）+ 重排 `bge-reranker-v2-m3`；`CorpusStore.reload()` 原子零停机热更新 |
| **持久化与鉴权** | SQLite（WAL）+ 标准库 HS256 / `scrypt` | `data/sessions.db` 共存 LangGraph `AsyncSqliteSaver` 与 `sessions / runs / users / refresh_tokens` |
| **前端应用** | React 18 + TypeScript + Vite 6 + Ant Design 5 | 同源托管 `frontend/dist/`；冷白+钴蓝极简 AI 界面，支持多渠道模型切换、登录拦截、SSE 阶段进度条、流式对话、悬浮条款溯源抽屉及在线知识库热更新管理 |

---

## 评测基线速览

> 详细实验设计、消融分析与论文级汇总见 [data/eval/reports/overview/thesis_experiment_summary.md](data/eval/reports/overview/thesis_experiment_summary.md)、[docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) 及 [data/eval/README.md](data/eval/README.md)。

| 评测项 | 题库 | 核心指标 | 复现命令 |
|---|---|---|---|
| **检索四档消融** | `bench_450`（450 题） | `recall@5`: **0.7642 → 0.7919 → 0.8021 → 0.8204**（`strict` 0.5844 / `MRR` 0.9059） | `python -m evals.retrieval_eval` |
| **模板降权 + 版本元通告（U05+A10）** | `bench_450`（450 题） | `recall@5`: **0.8812**，`strict`: **0.7222**（`版本更新` strict **0.2300 → 0.6900**，+46.0pp 零回归） | `python -m evals.retrieval_eval` |
| **多意图/多地域分解** | `bench_hard`（100 题） | 合并题 **+6.40pp**（0.6080 → 0.6720），全难集 **+1.60pp**，450 题零回归 | `python -m evals.decomposition_eval` |
| **端到端真模型（v2_a10）** | 难集 40 题（SSE 全链路） | 40/40 零失败，引文合法率 **100.0%**，零重复证据，中位数 26.5s | `python -m evals.e2e_probe` |
| **RAGAS 语义评测（独立裁判）** | 难集 40 题（`deepseek-flash` 裁判） | Faithfulness **0.9707** · Answer Correctness **0.8651**（Recall 0.8229）· Context Recall **0.9039** | `python -m evals.ragas_eval` |

---

## 目录结构

```text
Agentic-RAG/
├── src/
│   ├── main.py              唯一组合根与 uvicorn 入口
│   ├── infra/               配置 / 日志 / JWT 与密码学 / 公共切块 / Qdrant / TEI / LLM / Checkpointer（11 文件）
│   ├── ingestion/           离线入库链：加载 → 切分 → 索引 → 断言校验（6 文件）
│   ├── retrieval/           零框架六步检索链与多意图分解（13 文件）
│   ├── tools/               4 工具矩阵（检索 / 目录 / 原文精读 / 版本对比）与调用 trace（4 文件）
│   ├── prompts/             在线提示词模板、变量契约校验与 SHA-256 指纹（3 文件）
│   ├── agents/              LangGraph 图装配、单循环 policy/finalize 节点、引用归一化、滚动摘要与校验（12 文件）
│   ├── memory/              checkpoint 历史分页投影（2 文件）
│   ├── stores/              SQLite 业务表底座与 sessions / runs / users & refresh_tokens（5 文件）
│   ├── services/            用例层：auth / chat / sessions / knowledge / access / run_control / health / models（12 文件）
│   └── api/                 HTTP 路由、JWT 依赖、SSE 编码、统一异常信封（6 文件）
├── frontend/                React + Ant Design 前端源码（构建至 frontend/dist/）
├── evals/                   主评测入口（检索消融 / 多意图分解 / 块级可答性 / E2E / RAGAS）与 scans/ 标定归档
├── scripts/                 check_deps.py（依赖边界守卫）· audit_md.py（语料审计）
├── tests/                   40 个测试文件，全离线单元测试
├── docs/                    PROJECT_MAP.md · ARCHITECTURE-AGENT.md · 架构图 SVG
└── data/                    语料清单、评测题库 benches/ 与实验报告 reports/
```

---

## 快速开始

### 1. 环境与配置

需 Python 3.12，使用 [uv](https://docs.astral.sh/uv/) 管理依赖与虚拟环境（依赖声明见 [pyproject.toml](pyproject.toml)，精确锁版本见 [uv.lock](uv.lock)）：

```bash
uv sync                                      # 创建 .venv 并安装全部运行时与开发依赖
uv run pre-commit install                    # 提交前自动跑 ruff + check_deps

cp .env.example .env                         # 本地端口与默认参数；密钥请写在 .env.local
uv run python -m src.infra.settings          # 查看当前生效配置与来源（密钥脱敏）
```

> **接入真实大模型**：在 `.env.local` 中配置 `LLM_PROVIDER=openai` 及 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`（或配置 `ALIYUN_*` / `DEEPSEEK_*` / `XIAOMI_*` 渠道及模型白名单）；未配置时默认使用离线 `stub` 模型。
>
> **JWT 鉴权开关**：默认 `AUTH_ENABLED=true`（签名密钥可配 `JWT_SECRET`，未配时自动持久化至 `data/.jwt_secret`）；本地调试需要免登录时可设 `AUTH_ENABLED=false`。

### 2. 前置服务与离线建库

完整检索需本机运行 Qdrant（REST `6333`）、TEI Embedding（`11435`，bge-m3）与 TEI Rerank（`11436`，bge-reranker-v2-m3）；本地访问建议设置 `NO_PROXY=localhost,127.0.0.1`。

```bash
uv run python -m src.services.health         # 启动自检（未就绪时服务会拒绝启动）

# 仅首次或语料更新后执行离线入库（原始 PDF 放 data/external/bank-rag-benchmark/）
uv run python -m src.ingestion.loaders
uv run python -m src.ingestion.chunking
uv run python -m src.ingestion.indexer
```

### 3. 启动服务与前端

```bash
# 1) 构建前端（输出至 frontend/dist/，由 FastAPI 同源托管）
cd frontend && npm ci && npm run build && cd ..

# 2) 启动后端服务（访问 http://127.0.0.1:8000）
uv run python -m src.main --host 127.0.0.1 --port 8000

# 开发模式（前端热更新 http://127.0.0.1:5173，/api 自动代理到 8000）
cd frontend && npm run dev
```

### 4. 质量检查与评测命令

```bash
# 离线单测与静态闸门（不联网、不依赖外部容器）
uv run python -m unittest discover -s tests -t tests
uv run ruff check . && uv run ruff format --check .
uv run python scripts/check_deps.py
uv run mypy src scripts evals

# 独立验证检索链与编排层（stub 免费）
uv run python -m src.retrieval.chain "企业开立基本存款账户需要什么材料？" --tier 4 --measure
LLM_PROVIDER=stub uv run python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream

# 评测脚本（e2e_probe / ragas_eval 调真模型会产生 API 费用；支持 --token 或 --username/--password）
uv run python -m evals.retrieval_eval
uv run python -m evals.e2e_probe --cases HM003,HC006 --username <user> --password <pass>
uv run python -m evals.ragas_eval --report data/eval/reports/generation/graph_eval_e2e_xiaomi_mimo-v2.6-flash_v2_a10.json --judge-channel deepseek --judge-model deepseek-flash
```

---

## 延伸文档

- [docs/ARCHITECTURE-AGENT.md](docs/ARCHITECTURE-AGENT.md) — 在线编排拓扑、节点职责、流式取消与验证命令
- [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) — 项目档案、技术归属、实验体系与答辩边界说明
- [data/eval/README.md](data/eval/README.md) — 评测题库与实验报告目录说明
