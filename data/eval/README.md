# eval —— 评测题库与实验报告（进仓库）

按输入/输出分为两层，二者严格分离：

| 目录 | 定位 | 变更原则 |
|---|---|---|
| `benches/` | **评测题库**（输入真源） | **只增不改**；改动会导致与历史报告不可比 |
| `reports/` | **实验报告**（脚本输出） | 按 6 大主题分目录存放，可随时重跑覆盖 |

## `benches/` —— 两套题库与分工

`bench_450.jsonl` 与 `bench_hard.jsonl` 服务不同架构层，不得混在一起统计：

| 题库 | 规模 | 服务层 | 生成命令 | 核心指标 |
|---|---:|---|---|---|
| `bench_450.jsonl` | 450 题（已冻结） | 检索层 | `python -m evals.convert_cases` | `doc_recall@5` / `strict@5` / MRR / 分档增益 |
| `bench_hard.jsonl` | 100 题（固定 seed） | 编排层与生成语义 | `python -m evals.make_hard_set` | 首轮退化 / 分解增益 / 引用合法率 / RAGAS 语义分 |

- `bench_450.jsonl` 中 88%（398/450）为多目标题，指标统一采用 `doc_recall@k`（而非单目标 `hit@k`），附转换报告 `case_report.md`。
- `bench_hard.jsonl` 通过四类规则扰动（口语化 / 省略限定 / 同音错别字 / 跨文档合并，各 25 题）制造首轮检索退化，带 `source_case_id` 支持同母题配对比较，附构成报告 `hard_set_report.md`。

---

## `reports/` —— 按主题分目录索引（67 文件）

```text
data/eval/reports/
├── overview/          总台账与论文综述（3 文件）
├── indexing/          向量化与 Qdrant 索引验证（7 文件）
├── retrieval/         检索主基线、多意图分解与参数消融（29 文件）
├── diagnosis/         块级/难集深度诊断与设计记录（8 文件）
├── generation/        端到端、裸模型生成与 RAGAS 语义打分（8 主报告 + probes_20261129/ 6 份调试小样本）
└── legacy_workflow/   旧五节点编排自纠正历史否证实验（6 文件）
```

### 1. `overview/` —— 总台账与综述
| 文件 | 说明 |
|---|---|
| **`thesis_experiment_summary.md`** | **毕设实验总览主表**：全项目核心实验数据一站式汇总（可直接用于论文） |
| `experiment_ledger.md` | 全项目实验总台账（含全部正/负向实验编号 A1–A10 / B1–B26 / C1–C13） |
| `optimization_record.md` | 检索与编排优化历程记录 |
| `thesis_self_correction_analysis.md` | 毕业论文自纠正机制分析素材 |

### 2. `indexing/` —— 向量化与索引层
| 报告 | 生成命令 | 验证目标 |
|---|---|---|
| `qdrant_consistency.{md,json}` | `python -m evals.qdrant_consistency` | 向量库与 numpy 离线计算一致性（450/450） |
| `qdrant_ef_curve.{md,json}` | 历史专项留档 | HNSW `ef` 参数曲线 |
| `vectorization_experiments.{md,json}` | 历史专项留档 | 向量化前缀与模型对照 |
| `prefix_significance.md` | 历史专项留档 | 查询指令前缀显著性检验 |

### 3. `retrieval/` —— 检索主基线与参数消融
| 报告 | 生成命令 | 验证目标 |
|---|---|---|
| **`retrieval_eval.{md,json}`** | `python -m evals.retrieval_eval` | **核心主表**：检索链 4 档消融与 U05 模板降权 |
| **`decomposition_eval.{md,json}`** | `python -m evals.decomposition_eval` | **核心主表**：多意图/多地域分解触发、合并与净增益 |
| `group_docs_scan.{md,json}` | `python -m evals.group_docs_scan` | 文档分组份数（2/3/4/5）、覆盖率与 token 成本 |
| `family_expansion_ab.{md,json}` | 离线 A/B（复用 `group_docs_scan`） | P1 版本族兄弟文档补拉 A/B（strict +1.56pp，相似文档 +6.00pp，零退化，已采纳） |
| `version_meta_notice_ab.md` | 离线 A/B（档 4 + BM25 + 难集） | 版本更新短板定向消融：全局版本管理通告按需补拉（strict +10.44pp，版本更新 +46.00pp，零退化，台账 A10 已采纳） |
| `clue_alias_ab.md` | 离线 BM25 消融 | P2「专户」别名与线索软加权消融（专户/账户加权否证，地域加权低于 1pp 暂不合入） |
| `dup_cap_scan.{md,json}` | `python -m evals.dup_cap_scan` | 近重复 8-gram 频次上限标定曲线 |
| `archive/`（21 个文件） | 历史专项归档 | BM25 参数、分词器、表格渲染、打包预算、配额、可答性对照与过滤顺序等历史消融 |

### 4. `diagnosis/` —— 深度诊断与方案设计
| 文件 | 说明 |
|---|---|
| **`block_level_diagnosis.md`** | 块级可答性诊断（揭示文档级 recall 与金块进 top-5 的落差） |
| **`block_answerability.{md,json}`** | 台账 C3 块级可答性评测（`python -m evals.block_eval`，零容器 450 题 `gold_hit / gold_mrr / term_coverage / first_chunk_ratio`） |
| `chunk_attribution.{md,json}` | 块级失败归因明细 |
| `hard_set_diagnosis.{md,json}` | 100 题难集按扰动类型分层退化与判据灵敏度诊断 |
| `recall_pool_scan.md` | 召回池宽度放大负结果记录 |
| `grouped_evidence_design.md`、`decomposition_experiment_plan.md` | 分组证据与查询分解实验设计方案 |

### 5. `generation/` —— 端到端、生成质量与 RAGAS 语义打分
| 报告 | 生成命令 | 说明 |
|---|---|---|
| **`graph_eval_e2e_xiaomi_mimo-v2.6-flash_v2_a10.json`** | `python -m evals.e2e_probe --per-type 10 --tag v2_a10` | **最新主表**：A9/A10 + 长记忆上线后 40 题难集 E2E（40/40 完成，引文合法率 100.0%，0 重复证据） |
| **`ragas_eval_graph_eval_e2e_xiaomi_mimo-v2.6-flash_v2_a10_by_deepseek-flash.{md,json}`** | `python -m evals.ragas_eval` | **最新主表**：完整 40 题独立裁判 RAGAS（`evidence` 精确口径：Faithfulness 0.9707 / Correctness 0.8651 / Context Recall 0.9039） |
| `graph_eval_end_to_end.md` + `graph_eval_e2e_xiaomi_mimo-v2.6-flash.json` | 历史基线留档 | 早期 40 题难集端到端基线（优化前对照） |
| `ragas_eval_graph_eval_e2e_xiaomi_mimo-v2.6-flash_by_deepseek-flash_n15.{md,json}` | 历史基线留档 | 早期 15 题 RAGAS 对照基线（Faithfulness 0.9684 / Correctness 0.7835 / Context Recall 0.7948） |
| `graph_eval_xiaomi_mimo-v2.6-flash_strat20skip5.json` | `python -m evals.graph_eval --reeval` | 80 题裸模型生成基线（可离线复算口径） |

### 6. `legacy_workflow/` —— 旧五节点编排历史否证证据
| 文件 | 说明 |
|---|---|
| `assess_criterion.{md,json}` | 规则判据触发与留出集塌陷记录 |
| `assess_llm.{md,json}` | LLM 判据对比记录 |
| `rewrite_ceiling.{md,json}` | 查询改写挽回率上界测算 |

---

## 评测约定

1. **数字以 JSON 为准**：报告可重跑覆盖，引用指标以当次 `.json` 产物为准（R06）。
2. **口径统一**：聚合指标统一走 `evals/metrics.py`（R18），小于 1pp 的差异不作结论（R10）；报告须注明 tie-break 与检索后端（R12 / R13）。
3. **路径常量**：在 `src/infra/settings.py` 中集中定义 `BENCH_DIR`、`REPORT_DIR`、`BENCH`、`BENCH_HARD`。
