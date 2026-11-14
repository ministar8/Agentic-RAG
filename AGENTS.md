# AGENTS.md

编码 agent 的操作手册，进仓库、每次会话先读。项目背景与进度见 README.md（给人看）。
**设计规范以本文件为准**：docs/ 已 gitignore，仅本机可读（00-设计总纲 / 01-离线 / 02-在线 / 03-服务与前端 / 04-提示词体系 / 05-消息契约 / 06-全局速查，共 7 份），不依赖其在 fresh clone 中存在。**docs/ 是早期设计稿、内容滞后，不作为规范来源**；与本文冲突时一律以本文为准（可信度分级见 `HANDOFF.md` §8）。

## 环境
- conda 环境 `Agentic-RAG`（Python 3.12.16）；PATH 上的 `python` 是 3.14，务必先 `conda activate Agentic-RAG`。
- Git Bash 里 `conda activate` 可能报 `Run 'conda init' before 'conda activate'`；此时直接用解释器绝对路径 `/d/Anaconda/envs/Agentic-RAG/python.exe`（本机 Anaconda 装在 D 盘）。
- 中文输出需 `PYTHONIOENCODING=utf-8 PYTHONUTF8=1`，否则 Windows 控制台按 GBK 解码成乱码。
- 模块一律 `python -m src.xxx`；导入写 `from src.xxx`（`src` 是包，含 `__init__.py`）。
- 配置走 `.env`（模板 `.env.example`，38 个键），由 `src/infra/settings.py` 标准库解析，不引 python-dotenv。

## 常用命令
| 用途 | 命令 |
|---|---|
| 架构 / 依赖自检 | `python scripts/check_deps.py`（exit 0 通过） |
| lint / 格式化 | `ruff check .` / `ruff format .` |
| 类型 | `mypy src`（从仓库根跑） |
| 测试（250 项，约 2 秒） | `python -m unittest discover -s tests` |
| 启动自检 | `python -m src.service.health`（`--probe-llm` 才发真实请求，可能计费） |
| 检索链验证 | `python -m src.retrieval.pipeline "<query>" --tier 4 --measure` |
| 编排验证（stub） | `python -m src.workflow.graph "<query>" --stream`；`--graph` 只看 Mermaid 拓扑 |
| 启动服务 | `python -m src.service.app --host 127.0.0.1 --port 8000` |
| 评测（约 8 分钟，覆写 reports） | `python -m evals.retrieval_eval` |
| 难集生成 / 诊断 | `python -m evals.make_hard_set` / `python -m evals.hard_set_diagnose` |
| 近重复上限标定（约 2 分钟） | `python -m evals.dup_cap_scan` |

## 硬约束（违反即破坏设计）
- `retrieval/` 已冻结、100% 自研、零框架依赖（R20）；非明确指示不改。
- 检索链唯一接口 `retrieve(query, *, top_k, exact, group_docs) -> EvidencePack`（dict）；上层拿不到中间候选池。`top_k` 在分组模式下是 Stage 1 候选块数，`group_docs=0` 才回到「证据条数硬上限」旧口径。
- LangChain 只用组件（ChatModel / ChatPromptTemplate / @tool），不用 LCEL；编排走 LangGraph `StateGraph`。
- 决策写在节点 `decision` 字段，`edges.py` 只做翻译；工具调用权归图。
- **两条补救边不可互换**：`expand`（同一份候选多取几份文档，cov 口径实测 +24.48pp）只用于「有文档但缺答案」；`rewrite`（换查询入口）只用于「没有文档 / 术语不匹配」。对前者用改写是负收益（oracle 上界 −5.00pp，见 `data/eval/reports/rewrite_ceiling.md`）。改这一段前先重跑 `evals.rewrite_ceiling`。
- **`group_docs` 是唯一允许图干预的检索参数**，其余（`top_k` / 分档 / 降权系数）定稿在检索链内。理由不同类：前者是本轮检索决策（自纠正干预本身），后者是实验条件。
- `status` 只由 `generate` 在终态写一次；过程状态用 `pack` / `verdict` / `decision` 表达。
- 派生值不进 state：`sources` / `evidence` 都是 `pack` 的投影，由 `response.to_response()` 出口现取。
- 评测与 CLI **不挂 checkpointer**（state 会按 thread_id 累积，指标失真）；只有服务层注入。
- 同一 `thread_id` 必须串行：`routes._lock_for()` 用**非阻塞** acquire，抢不到回 `ThreadBusy`。改成阻塞排队会死锁（等锁请求占满线程池，持锁请求的下一帧排不上队）。锁必须持有到 **worker 线程结束**，不能交给异步生成器的 finally——客户端断连会提前关闭生成器，而图仍在写 checkpoint。
- `get_chat_model` 带 `@cache`，实例跨请求跨线程复用：**模型类必须无状态**，任何累积型字段都会无界增长（stub 是默认 provider，泄漏必然发生）。调用序列的断言看图的 trace，不要在模型里记日志。
- 提示词契约校验 `prompts.validate()` 已接进 `service/app.py` 的 lifespan（在网络自检之前）。改提示词后启动即校验，不要把它退回「只有测试调」。
- **多意图分解在 `retrieval/decompose.py`，不要挪成图节点**：`attempts` 契约是「本轮检索次数」，不变量为 `len(tried) ≤ attempts`，差值等于**同查询重检**（扩覆盖）次数。分解若在图里跑两次检索，就与「一次工具调用 = 一个 attempt」冲突，且会把扩覆盖与分解混进同一个计数器、无法归因。放检索层则「一次工具调用 = 一次 attempt」，图与 state 不受影响。
- **分解触发器不得改用题库构造常量**：`make_hard_set` 的连接词（`，另外，`/`；还有，`/`，顺带问下，`）是测试数据的生成规则，用它们当触发器等于信息泄漏。生产用通用词 + 子句边界（`另外/还有/以及/同时/顺带`）。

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
- 改检索链必须重跑 `evals.retrieval_eval`，记录前后数字（450 题基线 **0.8335**，2026-11-12 修 C1/H2/H1/H4 并重建索引后）。
- 分档验证每档只改一处（R02）；被证伪的方案也留记录，不删。
- 默认 `LLM_PROVIDER=stub`（假模型），真模型未接；不声称真模型结果。
- 改 `QDRANT_COLLECTION` 或索引配置须重建索引（`python -m src.ingestion.indexer` 会 drop 重建）。
- `index_meta.json` **只在全部断言通过后才落盘**：它是 `check_fresh` 与服务自检的可信基准。无条件写会让重建中断留下的残缺集合被判为新鲜且健康。
- `chunking.DUP_GRAM_FREQ_CAP = 60` 是**经 450 题标定的检索参数，不是性能优化，不要当 bug 删掉**。删掉它会让近重复判据回到语义正确的真实 ≥90% 相似，但降权召回反而从 0.8328 降到 0.8298（上限 40 更差：0.8260；≥80 饱和）。改它必须重跑 `python -m evals.dup_cap_scan` 并记录曲线。
- 改**多意图分解**（触发器词表 / 合并策略）必须重跑 `python -m evals.decomposition_eval` 并记录曲线。当前基线：难集合并题 0.6080、全集 0.7753；接线后合并题 0.6720、全集 0.7913；**官方 450 题零回归（触发 0 题）**。

## 代码风格
- 中文 docstring / 注释 / commit message；docstring 以「。」结尾。
- ruff：E/F/I/D/ANN/UP，google docstring，行宽 100；`ignore=["D415"]`（中文句号）；`tests/**` 免 ANN/D。
- mypy strict；新代码补全类型注解。
- 约束来源：pyproject `[tool.ruff.lint.pydocstyle] convention="google"`。最小示例：

```python
def retrieve(
    query: str, *, top_k: int = 5, exact: bool = True, group_docs: int | None = None
) -> dict:
    """执行六步检索链，返回证据包（EvidencePack）。

    Args:
        query: 用户原始查询。
        top_k: 分组模式下是 Stage 1 的候选块数；group_docs=0 时才是证据包条数硬上限。
        exact: 是否走精确检索（True 全扫描 / False HNSW）。
        group_docs: 文档分组证据包取前几份文档；None 跟随产品默认，0 关闭分组。

    Returns:
        归一后的证据包；无检索价值时为空包且 query_status="empty_query"。
    """
```

## 测试与架构检查
- 测试用 unittest（`unittest.TestCase`）：`python -m unittest discover -s tests`。
- 现有 16 个文件 / **250 项**：`test_llm`（渠道白名单、脱敏、重试分类、流式、**stub 无状态**）、`test_prompts`（占位符契约、INCLUDE 展开、prompt_sha）、`test_state`（history reducer）、`test_generate`（三出口写 history）、`test_sessions`（checkpoint 读投影）、`test_checkpointer`（memory/sqlite）、`test_service`（SSE 帧与头、同 thread 并发、**断连持锁**、**提示词闸门接入 lifespan**、边界 400）、`test_normalize`（受保护词、空查询护栏、事件动词一致性）、`test_vectorstore`（同分并列按 chunk_id 打破）、`test_indexer`（**断言失败不盖新鲜指纹**、残缺集合检出）、`test_chunking`（**页标记剔除后的绝对行号**）、`test_infra_clients`（**重排 index 排列校验**、**编码 4xx 不重试 / 5xx 重试**、错误翻译）、`test_provenance`（**产品路径 evidence 带 chunk_id/page_start**、出口带 query/filters_applied、meta 档位）、`test_decompose`（**单意图不触发、裸词不误切、预算恒 ≤ top_k、轮转非拼接**）、`test_grouped_evidence`（**分组展开保留 Stage 1 召回路由**、预算只留首块、两条路径字段一致）、`test_assess_llm`（**判据解析方向：不充分不得判成充分、解析失败必须放行**、扩覆盖/改写/降级三分支、`group_docs` 真进检索调用、**判据 markdown 输出解析、理由保留、非 LLMError 兜底、verdict 字段集合一致**）。这些用例均用假客户端/假 urlopen/假语料/假模型/临时目录/合成 md，离线可跑。
- **测试若 patch `pipeline` 的语料缓存，必须同时 patch `_bm25_cache`**：否则 BM25 索引跨测试文件残留旧语料，后续测试会拿到不存在的 chunk_id 而 KeyError（已实际踩过）。
- **出口契约**：`evidence[]` 必带 `chunk_id` 与 `page_start`（段落级溯源锚点，不受 `measure` 影响）；`to_response` 必带 `query`（含 `clues` / `filters_applied`，让条件化过滤可被观察）；`meta` 必带 `retrieval_tier`（取自 `pipeline.PRODUCT_TIER`，不要写字面量）。
- **外部客户端的两条契约**：① 返回结构必须校验到「不会静默错位」的程度（重排 index 要是完整排列、编码返回要是等长二维数组）；② 重试只给 429/5xx/网络错误，4xx 与结构异常立即失败，且对外只抛本模块的 Error 类型。`llm.py` / `embeddings.py` 共用 `_Transient` 惯例，新增客户端照此办理。
- **改并发或资源释放路径时，必须先证明新测试在旧代码下会失败**（临时改回旧行为跑一次再还原）。C3、H3、H4 都这样验过：原有测试全绿却照不出缺陷，因为它们没覆盖断连/失败构建/页标记剔除路径。
- 全部用 stub 与假检索，不联网、不产生 API 费用；新增测试不要依赖 Qdrant/TEI 起没起。
- 不引 pytest / pytest-archon：pytest-archon 靠 pytest fixture 定义架构规则，`unittest.TestCase` 用不了 fixture。
- 架构边界由 `scripts/check_deps.py`（标准库 AST、与运行器无关）强制，等价承担 pytest-archon 的职责。

## 提交闸门（pre-commit）
- 配置见 `.pre-commit-config.yaml`；`pip install pre-commit` 后 `pre-commit install`，全量 `pre-commit run --all-files`。
- 当前挂：ruff check --fix、ruff format、check_deps.py（ruff 仅查改动文件，check_deps 全局跑）。
- **ruff 存量已于 2026-11-12 清零**（`ruff check .` 与 `ruff format --check .` 全过；不记文件数——ruff 打印的计数与去重后的实际文件数对不上，写进文档只会腐烂）。
- mypy 仍不挂全量闸门：存量 **128 项 / 23 文件**未清（2026-11-14 实测 `mypy src`，多为裸 `dict` 缺泛型参数、第三方 stub 缺失），清理后再启用，避免每次提交都红。
- 钩子里 `check-deps` 用 `language: system`，跑的是 PATH 上的 `python`（3.14）；该脚本只用标准库 AST，跨版本可跑。

## 数据与文档
- 原始 PDF 不进仓库（`data/external/`）；抽取后的 chunk 清单进仓库。
- 题库在 `data/eval/benches/`（`bench_450.jsonl` 官方 450 题 + `bench_hard.jsonl` 难集 100 题）；评测报告会覆写 `data/eval/reports/`。
- docs/ 不进仓库（仅本机）；别把 docs/ 链接当已提交资源。
- `static/recap.html`（设计复盘演示页）与 `.workbuddy/`（工具会话日志）按约定保持本地未跟踪，不要提交。

## 当前状态坑
- 真模型未接，默认 `LLM_PROVIDER=stub`。接法两条：默认模型填 `LLM_PROVIDER=openai` / `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`；或按渠道填 `ALIYUN_*` / `DEEPSEEK_*` / `XIAOMI_*`，其中 `*_MODELS` 是逗号分隔的白名单，**留空即该渠道未启用**，请求里的 model 必须与白名单一致。
- Qdrant（6333/6334）/ TEI（11435 embed / 11436 rerank）可能未起；检索命令前先 `python -m src.service.health`。
- **服务启动会被自检挡住**：`app.py` 的 lifespan 调 `preflight(strict=True)`，Qdrant 或 TEI 不可达就抛 `StartupError`、进程不接流量。这是刻意的——降级会让后面的失败看起来像检索质量问题。
- 代理靠环境 `NO_PROXY=localhost,127.0.0.1`，代码不处理代理。
- 生成侧评测已建立：`evals/graph_eval.py`（此前被引用却缺失，现已补齐）。用**生产提示词与生产证据渲染**、不跑图，强制显式 `--channel-id/--model`、`--limit` 默认 10 以控花费；`--per-type/--per-type-offset` 做分层抽样与留出验证（难集按类型排序，连续切片会抽样偏差）。**会产生 API 费用，跑前先确认模型与题数**。已跑满 100 题（xiaomi/mimo-v2.6-flash，10 试点 + 20 开发 + 80 留出）：引用合法率 **100%**、引用覆盖率 **39–54%**、hedging 率 41–70%。改写挽回率仍未测。
- **引用覆盖率指标曾口径错误，已修**：原按逗号切分并把小标题/依据清单计入分母，把 53.9% 低估成 27.0%。现按句切分并排除标题与清单行。**不要再用旧口径的数字**。残留的无引用句多为「结论。依据：…[n]」这种引用挂在依据句上的位置问题，以及关于证据缺失的元陈述，严重度需人工标注才能定，不要凭覆盖率数字断言质量差。
- **自纠正判据已研究，检索侧路线被否证**：`evals/assess_criterion.py` 实测所有相关度信号**方向相反**（失败时原始重排分反而更高，因语料 310/491 是模板块），`max_fam_count` 失败组与成功组完全相同。唯一同向的可用信号是 `status_mixed`（触发 11%、精确率 90.9%、但检出率仅 18.2%，且几乎全落在未施加版本过滤的题上，属查询类型代理）。oracle 改写（还原母题）整体 **−3.27pp**，三类单母题平均仅 +0.89pp。**失败模式是 RERANK_LOST（正确文档已在池中却被挤出 top-5），改写查询不对症**。详见 `data/eval/reports/assess_criterion.md`。
- **生成侧判据路线也已被留出验证否证**：开发集（难集每类前 5 题，共 20）上 `hedge AND answer_chars>950` 表现很好（触发 30%、精确率 83.3%、5 个失败全命中），但**冻结阈值在留出集（每类第 6–25 题，共 80，交集 0）上塌陷**：精确率 47.1%、检出率仅 16.3%（8/49，漏检 41），hedge 在失败组 0.408 vs 成功组 0.419 **判别力完全消失**。两样本基线失败率 25% vs 61.25%，每类前 5 题明显偏易、不可交换。**结论：开发集结果是过拟合，不得接进 assess**。数据见 `reports/graph_eval_xiaomi_mimo-v2.6-flash_strat5.json` 与 `..._strat20skip5.json`。
- **自纠正回边已接线，不再是死代码**（2026-11-13）：`assess` 判不足 → `decision="expand"` → 回 `retrieve`，把 `group_docs` 抬到 `EXPAND_GROUP_DOCS=4`；`pipeline._budget_for` 同步把预算 3000→6000，否则第 3、4 份文档只剩首块、**扩覆盖自我抵消**。上界（完美判据）cov 口径 **+24.48pp**、any 口径 +7.00pp。`rewrite` 边保留但只用于「没有文档 / 术语不匹配」。**但两条阈值判据路线仍被否证、不要重做**：检索侧相关度信号方向相反、生成侧 hedging 留出验证塌陷（见上两条）。根因是 RERANK_LOST + 高置信模板匹配——模型即使答错也产出流畅、引用合法、不 hedging 的答案。详见 `reports/assess_criterion.md`。
- **LLM 判据（ISSUP）是第三条路线：已实现、试点通过、留出集未复验**：`assess_mode="llm"`（`settings.ASSESS_MODE`，**默认仍是 `heuristic`**），提示词 `src/prompts/assess.md`，调用失败 / 解析失败一律放行但必须写 `errors`（不静默）。30 题试点（xiaomi/mimo-v2.6-flash，seed 20261113）：**cov 口径精确率 0.739 / 召回率 0.773，通过预注册（均 ≥0.5）；any 口径 0.391 / 1.000，不通过**。**两个口径必须一起报**，只报通过的数等于让结论可被任意摆布。标签是**文档级代理**（应命中文档是否落在前 M 份），不是答案级，论文里必须写明。**下一步是留出集复验，不是直接默认开启**——本项目已被 hedging 判据的开发集过拟合坑过一次。已知缺陷：`render_evidence` 每条只喂正文前 240 字，块尾条款被截掉会压低精确率（应由改渲染解决，不是改判据）。详见 `reports/assess_llm.md`。
- **「扩覆盖后判据转充分」不是干预效果的地面真值**：`reports/assess_llm.md` 的「判不足 23 题中 20 题转充分（66.7%）」是**同一个判据自己改口**，属自评、非独立证据。可引用的地面真值是同页标签口径的 **cov@2 → cov@4：0.439 → 0.726**。写论文/简历时不要用前者当效果数字。
- **产品路径的 exact 与「产品走 HNSW」的旧表述不一致**：`infra/vectorstore.search` 注明「True 全扫描（评测用）/ False HNSW（产品用）」，但产品入口 `retrieval.retrieve()` 默认 `exact=True`，`tools/rag_search` 也未覆盖 → 线上实际走全扫描。**实测支持现状**：491 点规模下 Qdrant exact p50 1.52ms / recall 0.7487，ANN(HNSW) p50 1.53ms / recall 0.7424——HNSW 反而慢 0.01ms 且损失 0.63pp（见 `data/eval/reports/qdrant_consistency.md`、`qdrant_ef_curve.md`）。该规模下「以精度换延迟」不成立，应修正表述而非改代码；改 `exact` 默认值属冻结层行为变更，需明确指示并重跑评测。
- `retrieval/pipeline.py` 的 `retrieve()` docstring 路径已修正为 `data/eval/reports/`（原引旧路径，属冻结层文字陈旧，已随 H4 批次修掉）。
