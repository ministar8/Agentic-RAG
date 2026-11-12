# AGENTS.md

编码 agent 的操作手册，进仓库、每次会话先读。项目背景与进度见 README.md（给人看）。
**设计规范以本文件为准**：docs/ 已 gitignore，仅本机可读（00-设计总纲 / 01-离线 / 02-在线），不依赖其在 fresh clone 中存在。

## 环境
- conda 环境 `Agentic-RAG`（Python 3.12）；PATH 上的 `python` 是 3.14，务必先 `conda activate Agentic-RAG`。
- 模块一律 `python -m src.xxx`；导入写 `from src.xxx`（`src` 是包，含 `__init__.py`）。
- 配置走 `.env`（模板 `.env.example`），由 `src/infra/settings.py` 标准库解析，不引 python-dotenv。

## 常用命令
| 用途 | 命令 |
|---|---|
| 架构 / 依赖自检 | `python scripts/check_deps.py`（exit 0 通过） |
| lint / 格式化 | `ruff check .` / `ruff format .` |
| 类型 | `mypy src`（从仓库根跑） |
| 测试 | `python -m unittest discover -s tests` |
| 启动自检 | `python -m src.service.health` |
| 检索链验证 | `python -m src.retrieval.pipeline "<query>" --tier 4 --measure` |
| 评测（约 8 分钟，覆写 reports） | `python -m evals.retrieval_eval` |

## 硬约束（违反即破坏设计）
- `retrieval/` 已冻结、100% 自研、零框架依赖（R20）；非明确指示不改。
- 检索链唯一接口 `retrieve(query, *, top_k, exact) -> EvidencePack`；上层拿不到中间候选池。
- LangChain 只用组件（ChatModel / ChatPromptTemplate / @tool），不用 LCEL；编排走 LangGraph `StateGraph`。
- 决策写在节点 `decision` 字段，`edges.py` 只做翻译；工具调用权归图。

## 可机械检查的禁令
括号内为执行者；提交前 `check_deps.py` 必须 exit 0。
- retrieval/ 禁 import `langchain*` / `langgraph` / `llama_index`（check_deps，R20）
- retrieval/ 禁 import `src.tools` / `src.workflow` / `src.service`，禁 `src.infra.llm` / `src.infra.checkpointer`（check_deps）
- 在线链（infra/retrieval/tools/workflow/service/memory）禁 import `src.ingestion`（check_deps）
- `infra/` 禁 import 任何上层包（check_deps）
- 共用客户端 `embeddings` / `vectorstore` 必须在 `infra/`，不得出现在 `ingestion/`（check_deps）
- pyproject 禁设 `mypy_path = "src"`（grep）：`src` 是包，设了会触发 mypy「Source file found twice under different module names」；mypy 从根跑 `mypy src` + `explicit_package_bases`
- 禁新增 `python-dotenv`（grep requirements）：settings 用标准库解析
- 禁 LCEL `|` 管道链 / `BaseRetriever` / `create_agent`（grep）
- 密钥只放 `.env.local`，禁入仓库 / 聊天（.gitignore 已挡 `.env` / `.env.local`）

## 改动纪律
- 改检索链必须重跑 `evals.retrieval_eval`，记录前后数字（450 题基线 0.8321）。
- 分档验证每档只改一处（R02）；被证伪的方案也留记录，不删。
- 默认 `LLM_PROVIDER=stub`（假模型），真模型未接；不声称真模型结果。
- 改 `QDRANT_COLLECTION` 或索引配置须重建索引（`python -m src.ingestion.indexer` 会 drop 重建）。

## 代码风格
- 中文 docstring / 注释 / commit message；docstring 以「。」结尾。
- ruff：E/F/I/D/ANN/UP，google docstring，行宽 100；`ignore=["D415"]`（中文句号）；`tests/**` 免 ANN/D。
- mypy strict；新代码补全类型注解。
- 约束来源：pyproject `[tool.ruff.lint.pydocstyle] convention="google"`。最小示例：

```python
def retrieve(query: str, *, top_k: int = 5, exact: bool = False) -> EvidencePack:
    """执行六步检索链，返回证据包。

    Args:
        query: 用户原始查询。
        top_k: 证据包条数硬上限。
        exact: 是否走精确检索（评测对照用）。

    Returns:
        归一后的证据包；无检索价值时为空包且 query_status="empty_query"。
    """
```

## 测试与架构检查
- 测试用 unittest（`unittest.TestCase`）：`python -m unittest discover -s tests`（目前仅 test_llm.py）。
- 不引 pytest / pytest-archon：pytest-archon 靠 pytest fixture 定义架构规则，`unittest.TestCase` 用不了 fixture。
- 架构边界由 `scripts/check_deps.py`（标准库 AST、与运行器无关）强制，等价承担 pytest-archon 的职责。

## 提交闸门（pre-commit）
- 配置见 `.pre-commit-config.yaml`；`pip install pre-commit` 后 `pre-commit install`，全量 `pre-commit run --all-files`。
- 当前挂：ruff check --fix、ruff format、check_deps.py（ruff 仅查改动文件，check_deps 全局跑）。
- mypy 暂不挂全量闸门：存量未清（mypy 131 / ruff 184），清理后再启用，避免每次提交都红。

## 数据与文档
- 原始 PDF 不进仓库（`data/external/`）；抽取后的 chunk 清单进仓库。
- 题库在 `data/eval/benches/`；评测报告会覆写 `data/eval/reports/`。
- docs/ 不进仓库（仅本机）；别把 docs/ 链接当已提交资源。

## 当前状态坑
- 真模型未接：在 `.env.local` 填 `LLM_PROVIDER` / `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`（厂商预设见 .env.example）。
- Qdrant（6333/6334）/ TEI（11435 embed / 11436 rerank）可能未起；检索命令前先 `python -m src.service.health`。
- 代理靠环境 `NO_PROXY=localhost,127.0.0.1`，代码不处理代理。
- FastAPI / 前端未实现（service/ 仅 health.py）。
