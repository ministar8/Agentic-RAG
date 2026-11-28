# 交接文档（HANDOFF）

> 给接手本项目的编码 agent。**先读本文件，再读 `CLAUDE.md`（长期规则），
> 最后读 `README.md`（给人看的背景）。`docs/` 不可信，不要读、不要引用。**

- 交接时 HEAD：`9ecdbed`（2026-11-27 21:18）+ 2026-11-28 未提交改动（编排收敛、workflow 删除）
- 仓库根：`C:\Users\star\Desktop\Agentic-RAG`
- 项目性质：本科毕业设计，Agentic RAG（银行对公账户制度问答），Corrective RAG 分支

---

## 0. 三十秒速览

工程已完整：离线链、六步检索链、**模型驱动编排（`agents/`）**、FastAPI+SSE、前端、会话记忆、
**350 项测试**、18 份报告（`data/eval/reports/*.md`）。**检索侧有扎实正增益**；**自纠正的
启发式判据与「改写查询」干预均被实测否证**，历史干预逻辑随 workflow 删除、只在
`evals/_legacy.py` 留作复现。多意图查询分解拿到一条可复现正收益。

**编排层收敛（2026-11-28，重大）**：`src/workflow/` 与 `tests/workflow/` **已删除**，
在线编排只剩 `src/agents/`（意图路由 + `create_agent`，模型自主决定是否检索、检索几次）。
判据与生成节点的评测逻辑搬到 `evals/_legacy.py`；四个历史评测脚本
（`assess_llm_eval` / `hard_set_diagnose` / `group_docs_answer_ab` / `graph_eval`）
改从新位置取函数，import 已验证。`check_deps.py` 第 5 条「两套编排互斥」随代码下线。
测试 409 → **350 项**（删 59 项 workflow 测试）。**代价**：不再有「模型驱动 vs 判据驱动」
的对照实现，换代收益缺一组可比数字——论文里必须写明。

**离线管线刚做过一批质量修复（2026-11-27，Batch A 保留、Batch B 已回退）**：加载层修了 version 抽取
与横幅整行匹配（Batch A），100 份 md 正文与 491 块文本 0 变化，但 450 题里 194 题的金文档属于
被救回的 21 份补充通知，版本字段参与 tier4 过滤。表格重建（Batch B）实测 tier1 −3.56pp，
生成侧 12 题 A/B 数值召回两组同为 0.6667、逐题 0 差异，故撤掉接线、`merge_short` 恢复 `MAX_CHARS`，
语料回到 **491 块**、索引重建 491 点。**450 题已重跑**：tier1 0.7644 / tier2 0.7919 / tier3 0.7977 /
tier4 **0.8204**、strict 0.5844、MRR 0.9071、U05 0.8335；541 块那一档作废，别当对照。
依据见 `data/eval/reports/batch_b_table_ablation.md` 与 `table_render_ab.md`。

**加载层代码加固（2026-11-27，未改可检索文本）**：写盘固定 UTF-8 + LF（原先 100 份 md、manifest、
load_report 全是 CRLF）；L8/L9/L13 残留检查改用独立宽松模式（不再与删除正则自证）；补 L3「无元数据
键/摘要行残留」与 L14「连续重复删除 ≤120」；长元数据值改按结构边界跳过（不再靠 `len>20`）；标题候选
排除元数据键。加载 **14/14 断言全过**、正文逐字与改前一致、`chunks.jsonl` 492 行记录 0 差异、索引
`index_meta.json` 未变、健康检查 491 点，因此未重跑 450 题。测试先 292 → 295（加载层 +3），随后
删除已停用的 `tables.py` / `test_tables.py`（Batch B 实验实现，-16 项），当时 **279 项**。

**切分层冻结前加固（2026-11-27，块内容 0 变化）**：`chunking` 枚举 md 改用 `doc_sort_key`（原先
自制 `int(前缀)`，与加载层/指纹不同源）；front matter 未闭合时报明确错误；单行超过 `HARD_MAX` 时
硬切直接失败（不产出超长块）；断言前移到写盘之前，失败不覆盖 `chunks.jsonl`；C10 从「字段存在」
改为「统计数与块标注一致」；`chunks.jsonl` / 切分报告 / 预览统一写 UTF-8 + LF（原先 Windows 下
CRLF）。改后 **12/12 断言全过**、491 块、492 行记录与改前逐条 JSON 相等（仅换行变化），索引已
重建 491 点并 `check_fresh=True`，抽查 10 题 top-5 与重建前完全一致；测试 **279 项**、ruff 与
`check_deps` 通过。**切分层自此冻结，非明确指示不再改切分参数。**

接手后**最可能被要求做的事**见第 6 节。**不要重做的失败路线**见第 5 节。

---

## 1. 环境（这些坑会直接浪费时间）

- conda 环境 `Agentic-RAG`（Python 3.12.16）。**Git Bash 里 `conda activate` 会报
  `Run 'conda init'`**，直接用解释器绝对路径：
  `/d/Anaconda/envs/Agentic-RAG/python.exe`
- 每条命令前导出：`export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_PROXY=localhost,127.0.0.1`
  （不加编码变量，中文输出在 Windows 控制台是乱码；不加 NO_PROXY，本地服务会被代理拦）
- 模块一律 `python -m src.xxx`；导入写 `from src.xxx`
- **服务当前是停的**。启动：`python -m src.service.app --host 127.0.0.1 --port 8000`
  （需 Qdrant + TEI 在跑，否则 lifespan 自检会挡）
- 外部服务：Qdrant `6333/6334`、TEI embed `11435`、TEI rerank `11436`。
  先跑 `python -m src.service.health` 确认。**索引已在库：491 点 / 1024 维**

## 2. 常用命令

| 用途 | 命令 |
|---|---|
| 防火墙（架构边界） | `python scripts/check_deps.py`（必须 exit 0） |
| lint / 格式化 | `ruff check .` / `ruff format .` |
| 测试（350 项，约 3.0s，全离线） | `python -m unittest discover -s tests -t tests` |
| 启动自检 | `python -m src.service.health` |
| 检索链单独验证 | `python -m src.retrieval.pipeline "<query>" --tier 4 --measure` |
| 编排验证（stub） | `python -m src.agents.run "<query>" --stream` |
| **450 题评测（约 4.5 分钟）** | `python -m evals.retrieval_eval` |
| 难集判据研究（免费） | `python -m evals.assess_criterion` |
| **分解实验（免费，约 3 分钟）** | `python -m evals.decomposition_eval` |
| 生成侧评测（**会产生 API 费用**） | `python -m evals.graph_eval --channel-id X --model Y --limit N` |

---

## 3. 已交付与当前指标（可信数字）

**检索（450 题官方题库，k=5）**

| 档 | 配置 | recall@5 |
|---|---|---|
| 1 | 归一 + 语义路 | 0.7653 |
| 2 | +BM25 + RRF | 0.7911 |
| 3 | +混合重排 | 0.8003 |
| 4 | +条件化版本过滤 | 0.8197 |
| **产品** | **+模板降权** | **0.8335** |

strict@5 0.5844、MRR 0.9049。归因（1104 个应命中文档）：OK 858 / **RERANK_LOST 167** /
RECALL_MISS 60 / WRONG_VERSION 16 / QUERY_LOST 3。

**难集（100 题，四类扰动各 25）**：接线分解后 **0.7913**（原 0.7753）。
其中跨文档合并 25 题 **0.6720**（原 0.6080）。

**多意图分解已接线**：`retrieval/decompose.py` + `retrieve()` 内部调用。
合并题 **+6.40pp**、全难集 **+1.60pp**、**官方 450 题零回归**（触发 0 题）。
详见 `data/eval/reports/decomposition_eval.md`。

**生成侧基线（100 题，mimo-v2.6-flash）**：引用合法率 **100%**、引用覆盖率 **0.553 / 0.617 / 0.600**
（试点 / 开发 / 留出，新口径）、hedging 率 41–70%。详见 `data/eval/reports/graph_eval_*.json`。
⚠️ **旧的「39–54%」作废**：口径漏算了「引用写在句号后 / 独占一行」的情况，整体低估约 21pp，
见 `graph_eval_end_to_end.md` 第 3 节。

**端到端真模型（40 题，2026-11-14）**：`evals/e2e_probe.py` 走 FastAPI+LangGraph+SSE，
零错误、**引用越界 1/40**、平均 **32.0s / TTFT 13.6s**（p90 46.9s / TTFT 24.5s，最慢 79.2s）、
覆盖率 0.622、hedging 0.50。生成占全程 97%，检索不是瓶颈。
⚠️ 12 题小样本全部偏乐观（27.1s / 0.558 / 0.25 / 越界 0），**n<30 不要下结论**。
见 `data/eval/reports/graph_eval_end_to_end.md`。

---

## 4. 架构（改动前必须理解）

```
离线  PDF → loaders → md(100) → chunking → 491块 → indexer → Qdrant(1024维)
在线  HTTP → routes(SSE+会话锁) → LangGraph: prepare→retrieve→assess→(rewrite→retrieve)→generate
      retrieve → rag_search(@tool) → retrieval.retrieve()
                 归一 → 双路召回 → RRF → 混合重排 → 模板降权 → 打包
                 └ 多意图时先 split_intents → 各子查询检索 → 轮转合并
```

**分层与硬边界**（`scripts/check_deps.py` 机械强制，改代码后必须 exit 0）：

- `retrieval/` 零框架依赖（R20），只可 import `infra/`（禁 `infra.llm` / `infra.checkpointer`）、
  qdrant-client、numpy、标准库
- 在线链（infra/retrieval/tools/agents/service/memory）禁 import `src.ingestion`
- `infra/` 禁 import 任何上层包；`infra/__init__.py` **必须保持无 import**
- `retrieval/` 对外唯一接口 `retrieve(query, *, top_k, exact, group_docs) -> EvidencePack(dict)`
  （`group_docs` 是唯一允许图干预的旋钮；分组模式下 `top_k` 是 Stage 1 候选块数）

**State 契约（改动编排前必读 `src/agents/schemas.py`）**：
`messages` 用 `add_messages` 累积，是模型唯一的上下文来源；`history` 只服务侧栏
（`memory/sessions.py` 读它），**不喂模型**——喂模型的已经是 messages，两份历史会互相矛盾。
`answer` / `status` / `last_pack` / `trace` 是**本轮**产物（覆盖语义），由 `finalize` 单点写。
`trace_recorder` 走 `configurable`、不进 state：观测对象不该被 checkpointer 固化，也不该对下一轮可见。
出口键集由 `tests/agents/test_agents.py::test_response_contract_keys_are_frozen` 钉死。

**`create_agent` 的三条硬约束**：工具签名只有 `query`（`top_k` / 档位 / 降权系数不可由模型调）；
`RECURSION_LIMIT=25` 做框架级兜底；流式必须开 `subgraphs=True`（否则 SSE 一帧 token 都没有）。
另：`nostream` 标签必须留在路由调用上，否则路由的 JSON 会混进答案流。

---

## 5. 研究结论：不要重做的失败路线（重要）

### 5.1 自纠正的**质量判据**已被两次独立否证

- **检索侧**：所有相关度信号**方向相反**（失败时原始重排分反而更高 0.6258 vs 0.4614）。
  因语料 310/491 块是模板/近重复，扰动查询与模板强匹配但不是答案。
  `max_fam_count` 失败组与成功组完全相同（4.40）。唯一同向的 `status_mixed`
  检出率仅 18.2%，且是查询类型代理。
- **生成侧**：`hedge AND answer_chars>950` 在开发集上精确率 83.3%、5/5 检出，
  **冻结阈值留出验证塌陷至 47.1% / 16.3%**，hedging 判别力消失（0.408 vs 0.419）。

**根因**：失败模式是 `RERANK_LOST`——正确文档**已在候选池**却被模板挤出 top-5。
改写查询作用于召回入口，解决不了排序挤占。oracle 改写（还原母题）整体 **−3.27pp**，
三类单母题平均仅 +0.89pp。

**结论**：不要再尝试「标定一个相关度阈值」或「用 hedging 当判据」。详见
`data/eval/reports/assess_criterion.md`。

### 5.2 排序层的明显修法也已被否证

- MMR 冗余惩罚：负向
- 更激进的模板降权：上限扫描证明 `DUP_GRAM_FREQ_CAP=60` 最优，删掉 −0.30pp
- 同 dup_group 组内去重：−0.93pp

### 5.3 唯一成功的方向：查询**结构**判据 + 覆盖型干预

判据检测「查询是否含多个意图」（表层可判定，不依赖相关度），干预是「增加召回覆盖」
而非改写措辞。已接线，见第 3 节。

**但局限必须保留**：触发器只覆盖**显式标记**的多意图（另外/还有/以及/同时/顺带 +
子句边界）；真实「那…呢」「还想问」或无标记并例会漏。官方 450 题不含合并题，
收益是**难集特定的**。**不得表述为普适能力。**

### 5.4 改写干预本身也被否证（2026-11-13 新增）

`B22`：在**文档级**新口径下重测 oracle 改写（还原母题），any@2 由 0.9100 降到
0.8600（**−5.00pp**，救回 2 / 弄坏 7）。与块级口径的 −3.27pp 方向一致。

**结论**：不是「块级口径的产物」，而是本语料的性质——文档级排序不随查询措辞改善，
扰动查询甚至更贴近制度正文表述。**改写这条干预路线到此为止**，判据做得再准也只是
把负收益执行得更精准。

**替代干预已实现并接图**：`assess` 判不足 → `decision="expand"` → 同一份候选把
文档分组从 2 份扩到 4 份（`pipeline._budget_for` 同步把预算 3000→6000，
否则第 3、4 份只剩首块、扩覆盖自我抵消）。上界 **cov 口径 +24.48pp**（any 口径 +7.00pp，免费实测）。
`rewrite` 边保留但只在「没有文档 / 术语不匹配」时使用。

---

## 6. 未完成任务（按建议顺序）

### 6.1 LLM 判据（ISSUP）：**代码已随 workflow 删除**，只剩报告结论

`assess` 节点与 `src/prompts/assess.md` 的在线接线已不存在；复现逻辑在 `evals/_legacy.py`，
`evals/assess_llm_eval.py` 仍可跑（**会产生 API 费用**，需先获批准）。
**不要**再把判据接回在线链：它属于已否证路线，且模型驱动下「证据够不够」由模型在工具循环里自己决定。

**试点结论（30 题，mimo-v2.6-flash）**：cov 口径精确率 0.739 / 召回率 0.773 → 按预注册
标准通过；`any` 口径 0.391 / 1.000 → 不通过。**结论依赖口径**，两者都要报
（见 `data/eval/reports/assess_llm.md`）。

⚠️ 报告里「判不足 23 题中 20 题扩后转充分（66.7%）」是**同一个判据自己改口**，属自评、
不是干预效果的地面真值。可引用的效果数字是标签口径的 **cov@2 → cov@4：0.439 → 0.726**。
⚠️ 标签是**文档级**代理（应命中文档是否在前 M 份），不是答案级——论文里必须写明。

**不要**再做：启发式相关度阈值、hedging 判据、改写干预（B14/B15/B16/B22）。

### 6.2 真实改写挽回率（未测）

现有 oracle 实验给的是上界。真实模型改写的实际挽回率从未测过。
需要真模型跑「触发 → 改写 → 重检 → 对比」。

### 6.3 工程债（Medium，逐条独立、风险低）

| 项 | 位置 | 问题 |
|---|---|---|
| M3 | `service/routes.py` | 会话锁是**进程内**的，`uvicorn --workers N` 下失效 |
| M4 | `service/routes.py` | `/api/sessions` 与 `/{id}` 无访问控制，对外部署即泄露 |
| M7 | `infra/vectorstore.py` | 单例命中时忽略 `prefer_grpc`；reset 不 close 通道、不联动 `pipeline.reset_caches()` |
| M8 | `ingestion/checks.py` | `duplicate_impact` 把探针自身算进 top-k，报告高估约 1 席 |
| M9 | `loaders.py` / `chunking.py` / `contract.py` | 排序键先于命名校验，语料目录多一个 `README.pdf` 会 ValueError 崩 |

### 6.4 Low（陈旧文字，可一次清）

`logging.py` 的「将来的 FastAPI 钩子」已接（文案未改）；其余 Low 项多为表述滞后。
`loaders.py` 的 `+= 0` 空操作与重复清空块**已于 `bb89a4d` 修掉，验收时无需再查**。

### 6.5 其他

- `memory/long_term/` 是空占位（长期记忆未实现，README 已声明）
- 前端渲染未实测（浏览器工具当时不可用）；接线改动后应重验
- mypy 存量 **128 项 / 23 文件**未清（2026-11-14 实测；不在提交闸门内，多为裸 `dict` 缺泛型参数）

---

## 7. 红线（违反会破坏项目）

1. **`retrieval/` 曾是冻结层**，本会话经用户明确批准后解禁修改。
   **改它必须重跑 `evals.retrieval_eval` 并记录前后数字**（基线 0.8335）。
2. **改 `chunking.py` 必须重建索引**（`indexer` 会 drop 重建）。改切分参数会影响 491 基线。
3. **`DUP_GRAM_FREQ_CAP = 60` 是标定参数，不是 bug**。改它必须重跑 `evals.dup_cap_scan`。
4. **分解触发器不得改用题库构造常量**（`make_chunks` 的连接词是测试数据的生成规则，
   用它们 = 信息泄漏）。
5. **付费 API 调用必须先获得用户明确批准**，并说明模型名与题数。
   `evals/graph_eval.py` 每次调用约 4K tokens。
6. **不要提交这些未跟踪文件**（用户明确要求保持本地）：
   `data/eval/reports/optimization_record.md`、
   `data/eval/reports/thesis_self_correction_analysis.md`、
   `static/recap.html`、`.workbuddy/`
7. **不要读 `.env` / `.env.local`**（含密钥）。需要校验配置时用
   `python -m src.infra.settings`（已脱敏为末 4 位）。
8. 提交前必须：`ruff check .` 全过、`format --check` 全过、`check_deps.py` exit 0、
   `unittest` 全过。钩子已配，**不要用 `--no-verify`**。

---

## 8. 文档可信度

| 文件 | 可信度 | 说明 |
|---|---|---|
| `CLAUDE.md` | **高** | 长期规则、硬约束、当前状态坑。**以此为准** |
| `HANDOFF.md`（本文） | 高 | 交接快照：环境、指标、失败路线、待办。与 `CLAUDE.md` 冲突时以后者为准 |
| `README.md` | 高 | 给人类看的背景与进度，已同步 |
| `data/eval/reports/*.md` | **高** | 实测报告，每份都有重跑命令 |
| `data/eval/reports/*_plan.md` | 高 | 预注册实验方案，含判读标准 |
| `docs/`（7 份） | **不可信** | 已 gitignore 的早期设计稿、内容滞后、**不要读不要引用**。`CLAUDE.md` 头部已同步此判断，规范一律以 `CLAUDE.md` 为准 |
| `src/**` 的 docstring | 高 | 本会话已逐条校正过「声称 vs 实现」的落差 |

---

## 9. 立即可做的验收（接手后先跑一遍）

```bash
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_PROXY=localhost,127.0.0.1
PY=/d/Anaconda/envs/Agentic-RAG/python.exe
$PY -m unittest discover -s tests -t tests     # 应 350 项 OK
$PY -m ruff check .                   # 应 All checks passed
$PY scripts/check_deps.py             # 应 exit 0
$PY -m src.service.health             # 需 Qdrant/TEI 在跑，6 项 PASS
```

若 450 题评测要重跑，注意它约 4.5 分钟且会覆写 `data/eval/reports/retrieval_eval.*`。