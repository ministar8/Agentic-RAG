# eval —— 评测题库与实验报告（进仓库）

按输入/输出分为两层，二者严格分离：

| 目录 | 定位 | 变更原则 |
|---|---|---|
| `benches/` | **评测题库**（输入真源） | **只增不改**；改动会导致与历史报告不可比 |
| `reports/` | **实验报告**（脚本输出） | 可随时重跑覆盖，禁止手工编辑 |

## `benches/` —— 两套题库与分工

`bench_450.jsonl` 与 `bench_hard.jsonl` 服务不同架构层，不得混在一起统计：

| 题库 | 规模 | 服务层 | 生成命令 | 核心指标 |
|---|---:|---|---|---|
| `bench_450.jsonl` | 450 题（已冻结） | 检索层 | `python -m evals.convert_cases` | `doc_recall@5` / `strict@5` / MRR / 分档增益 |
| `bench_hard.jsonl` | 100 题（固定 seed） | 编排层自纠正 | `python -m evals.make_hard_set` | 首轮失败率 / 改写触发率 / 挽回率 / 引用合法率 |

- `bench_450.jsonl` 中 88%（398/450）为多目标题，指标统一采用 `doc_recall@k`（而非单目标 `hit@k`）；用于验证检索链分档增益（档 1 `0.764` → 档 4 + U05 降权 `0.834`），并附转换报告 `case_report.md`。
- `bench_hard.jsonl` 通过四类规则扰动（口语化 / 省略限定 / 同音错别字 / 跨文档合并，各 25 题）制造首轮检索退化，带 `source_case_id` 支持同母题配对比较，并附构成报告 `hard_set_report.md`；统计须按扰动类型分层。

## `reports/` —— 现行验收入口与历史报告

每组报告以 `.md`（可读汇总）+ `.json`（机器数据）成对落盘：

| 报告 | 生成命令 | 验证目标 |
|---|---|---|
| `retrieval_eval` | `python -m evals.retrieval_eval` | 检索链 4 档分档增益与 U05 模板降权 |
| `qdrant_consistency` | `python -m evals.qdrant_consistency` | 向量库与矩阵离线计算结果一致性（450/450） |
| `dup_cap_scan` | `python -m evals.dup_cap_scan` | 近重复 8-gram 频次上限标定曲线 |
| `group_docs_scan` | `python -m evals.group_docs_scan` | 文档分组份数、覆盖率与 token 成本 |
| `decomposition_eval` | `python -m evals.decomposition_eval` | 多意图/多地域分解触发、合并与净增益 |
| `graph_eval_e2e_*` | `python -m evals.e2e_probe --cases ...` | FastAPI/SSE 全链路真模型验收（付费） |
| `graph_eval` | `python -m evals.graph_eval --reeval` | 仅复算已有报告汇总（旧付费入口已停用） |

其余历史专项报告（如 `qdrant_ef_curve`、`vectorization_experiments`、`prefix_significance`、`hard_set_diagnosis`、`assess_criterion`、`rewrite_ceiling` 等）作为历史决策证据留档，对应一次性脚本已清理。

## 评测约定

1. **数字以 JSON 为准**：报告可重跑覆盖，引用指标以当次 `.json` 产物为准（R06）。
2. **口径统一**：聚合指标统一走 `evals/metrics.py`（R18），小于 1pp 的差异不作结论（R10）；报告须注明 tie-break 与检索后端（R12 / R13）。
3. **路径常量**：在 `src/infra/settings.py` 中集中定义 `BENCH_DIR`、`REPORT_DIR`、`BENCH`、`BENCH_HARD`。
