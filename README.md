# Agentic-RAG · 对公账户制度智能问答系统

面向**银行对公账户运营制度**的端到端 Agentic RAG 系统（语料来源：[bank-rag-benchmark](https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark)，100 份制度 PDF / 450 条标注案例，CC BY 4.0）。

### 核心特性
- **模型驱动编排与同会话长记忆（LangGraph）**：外层 `route → policy / smalltalk / offtopic → finalize`，业务问题由 `create_agent` 自主决定是否调用 `rag_search`（每轮上限 2 次），结构化输出 `AnswerDraft` 并强制校验引文 `[n]` 不越界；上下文采用 **8 轮去冗余滑窗**（剥离历史轮次大体积检索块）+ **超窗增量滚动摘要**（`nostream` 持久化进 SQLite checkpoint，短对话零额外调用）。
- **零框架六步检索链（`src/retrieval/`）**：查询归一 → 多意图/多地域拆分 → Qdrant 语义 + 本地 BM25 双路召回 → RRF 融合 → TEI Cross-Encoder 重排 + 条件化版本过滤 → 模板降权与文档分组打包；完全不依赖 LangChain / FastAPI，可独立评测替换。
- **全栈双 Token JWT 鉴权 + SSE 流式体验**：纯标准库 HS256 JWT + `scrypt` 密码哈希 + HttpOnly Refresh Cookie 轮换与重放攻击全量吊销；支持 SSE 流式输出、主动停止生成（`anyio.CancelScope`）、多轮 SQLite（WAL）持久化与条款原文溯源抽屉。
- **严格工程闸门**：AST 架构边界守卫（`scripts/check_deps.py`）、**748 项离线单测全过**、`mypy src scripts evals`（**94 个源文件零错误**）、`ruff` 零警告。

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
| **后端服务** | FastAPI + Uvicorn + SSE | 15 个 HTTP 路由（5 认证 + 10 业务），统一错误信封 `{code, message, data, request_id}` |
| **Agent 编排** | LangGraph 1.2 + LangChain 1.5 | 外层状态图 + `create_agent` 子图；自研 OpenAI 兼容 `BaseChatModel`（阿里云 / DeepSeek / 小米 / stub） |
| **检索与精排** | Qdrant + 自建 BM25 + TEI | 向量 `bge-m3`（1024 维，REST `6333`）+ 重排 `bge-reranker-v2-m3` |
| **持久化与鉴权** | SQLite（WAL）+ 标准库 HS256 / `scrypt` | `data/sessions.db` 共存 LangGraph `AsyncSqliteSaver` 与 `sessions / runs / users / refresh_tokens` |
| **前端应用** | React 18 + TypeScript + Vite 6 + Ant Design 5 | 同源托管 `frontend/dist/`；支持登录拦截、快捷提问、流式对话、条款抽屉及离线 Mock 回退 |

---

## 评测基线速览

> 详细实验设计、消融分析与被否证方案记录见 [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) 及 [data/eval/README.md](data/eval/README.md)（`data/eval/reports/` 已按 6 大主题分目录归档）。

| 评测项 | 题库 | 核心指标 | 复现命令 |
|---|---|---|---|
| **检索四档消融** | `bench_450`（450 题） | `recall@5`: **0.7642 → 0.7919 → 0.8021 → 0.8204**（`strict` 0.5844 / `MRR` 0.9059） | `python -m evals.retrieval_eval` |
| **模板降权（U05）** | `bench_450`（450 题） | `recall@5`: **0.8339**（λ=0.7，只降权不删块） | `python -m evals.retrieval_eval` |
| **多意图/多地域分解** | `bench_hard`（100 题） | 合并题 **+6.40pp**（0.6080 → 0.6720），全难集 **+1.60pp**，450 题零回归 | `python -m evals.decomposition_eval` |
| **端到端真模型** | 难集 40 题（SSE 全链路） | 零错误，引文越界 **1/40**，引用覆盖率 **0.622**，平均 32.0s / TTFT 13.6s | `python -m evals.e2e_probe` |

---

## 目录结构

```text
Agentic-RAG/
├── src/
│   ├── main.py              唯一组合根与 uvicorn 入口
│   ├── infra/               配置 / 日志 / JWT 与密码学 / Qdrant / TEI / LLM / Checkpointer（10 文件）
│   ├── ingestion/           离线入库链：加载 → 切分 → 索引 → 断言校验（6 文件）
│   ├── retrieval/           零框架六步检索链与多意图分解（13 文件）
│   ├── tools/               唯一模型工具 rag_search 封装与调用 trace（3 文件）
│   ├── prompts/             问答/修复提示词与共享片段，启动期契约校验（6 文件）
│   ├── agents/              LangGraph 图装配、路由/策略/收尾节点、滚动摘要与结构化校验（16 文件）
│   ├── memory/              checkpoint 历史分页投影 + long_term 占位（3 文件）
│   ├── stores/              SQLite 业务表：sessions / runs / users & refresh_tokens（4 文件）
│   ├── services/            用例层：auth / chat / sessions / access / run_control / health / models（11 文件）
│   └── api/                 HTTP 路由、JWT 依赖、SSE 编码、统一异常信封（6 文件）
├── frontend/                React + Ant Design 前端源码（构建至 frontend/dist/）
├── evals/                   题库构建、检索消融、参数标定、端到端探针与 RAGAS 评测（12 文件）
├── scripts/                 check_deps.py（依赖边界守卫）· audit_md.py（语料审计）
├── tests/                   48 个测试文件，748 项全离线单元测试
├── docs/                    PROJECT_MAP.md · ARCHITECTURE-AGENT.md · 架构图 SVG
└── data/                    语料清单、评测题库 benches/ 与实验报告 reports/
```

---

## 快速开始

### 1. 环境与配置

需 Python 3.12（推荐 conda `Agentic-RAG`）。依赖范围见 [requirements.txt](requirements.txt)：

```bash
conda activate Agentic-RAG
pip install -r requirements.txt
pre-commit install                    # 提交前自动跑 ruff + check_deps

cp .env.example .env                  # 本地端口与默认参数；密钥请写在 .env.local
python -m src.infra.settings          # 查看当前生效配置与来源（密钥脱敏）
```

> **接入真实大模型**：在 `.env.local` 中配置 `LLM_PROVIDER=openai` 及 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`（或配置 `ALIYUN_*` / `DEEPSEEK_*` / `XIAOMI_*` 渠道及模型白名单）；未配置时默认使用离线 `stub` 模型。
>
> **JWT 鉴权开关**：默认 `AUTH_ENABLED=true`（签名密钥可配 `JWT_SECRET`，未配时自动持久化至 `data/.jwt_secret`）；本地调试需要免登录时可设 `AUTH_ENABLED=false`。

### 2. 前置服务与离线建库

完整检索需本机运行 Qdrant（REST `6333`）、TEI Embedding（`11435`，bge-m3）与 TEI Rerank（`11436`，bge-reranker-v2-m3）；本地访问建议设置 `NO_PROXY=localhost,127.0.0.1`。

```bash
python -m src.services.health         # 启动自检（未就绪时服务会拒绝启动）

# 仅首次或语料更新后执行离线入库（原始 PDF 放 data/external/bank-rag-benchmark/）
python -m src.ingestion.loaders
python -m src.ingestion.chunking
python -m src.ingestion.indexer
```

### 3. 启动服务与前端

```bash
# 1) 构建前端（输出至 frontend/dist/，由 FastAPI 同源托管）
cd frontend && npm ci && npm run build && cd ..

# 2) 启动后端服务（访问 http://127.0.0.1:8000）
python -m src.main --host 127.0.0.1 --port 8000

# 开发模式（前端热更新 http://127.0.0.1:5173，/api 自动代理到 8000；后端未起时自动回退本地 Mock）
cd frontend && npm run dev
```

### 4. 质量检查与评测命令

```bash
# 离线单测与静态闸门（不联网、不依赖外部容器）
python -m unittest discover -s tests -t tests     # 748 项，约 12 秒
ruff check . && ruff format --check .
python scripts/check_deps.py
mypy src scripts evals                            # 94 文件零错误

# 独立验证检索链与编排层（stub 免费）
python -m src.retrieval.chain "企业开立基本存款账户需要什么材料？" --tier 4 --measure
LLM_PROVIDER=stub python -m src.agents.run "企业开立基本存款账户需要什么材料？" --stream

# 评测脚本（e2e_probe 调真模型会产生 API 费用；支持 --token 或 --username/--password）
python -m evals.retrieval_eval
python -m evals.e2e_probe --cases HM003,HC006 --username <user> --password <pass>
```

---

## 延伸文档

- [docs/ARCHITECTURE-AGENT.md](docs/ARCHITECTURE-AGENT.md) — 在线编排拓扑、节点职责、流式取消与验证命令
- [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) — 项目档案、技术归属、实验体系与答辩边界说明
- [data/eval/README.md](data/eval/README.md) — 评测题库与实验报告目录说明
