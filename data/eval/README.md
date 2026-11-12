# eval —— 评测数据与实验报告（进仓库）

先按**作用**分，再按**输入 / 输出**分，两层不要混：

| 目录 | 是什么 | 能不能改 |
|---|---|---|
| `benches/` | **题库**：评测的输入，唯一真源 | 只增不改。改了就与历史报告不可比 |
| `reports/` | **实验报告**：脚本输出 | 随时可重跑覆盖，别手工编辑 |

## benches/ —— 两套题库，服务两个不同的层

**`bench_450.jsonl` 和 `bench_hard.jsonl` 不是同一份东西的两个版本，不能混着统计。**

| 题库 | 服务对象 | 来源 | 指标 | 状态 |
|---|---|---|---|---|
| `bench_450.jsonl` | **检索层**（已冻结） | 官方 xlsx 转换 | doc_recall@5 / strict / mrr / 分档增益 | 冻结，450 条 |
| `bench_hard.jsonl` | **编排层自纠正** | 450 题规则扰动 | 首轮失败率 / 改写触发率 / 挽回率 / 引用合法率 | 100 条，seed 固定 |

- 450 题用于证明「六步检索链每一步都正增益」（0.764 → 0.833），**不要**拿它验证自纠正——
  它的首轮几乎不失败，回边是死代码。
- 难集专门制造首轮失败，答的是「改写能不能挽回」。它**不用于**检索层分档评测。
- 难集带 `source_case_id`，可与母题做配对比较；`perturbation` 用于分层统计，
  四类扰动的退化幅度差异很大，只看总体均值会误判。

| 文件 | 内容 | 生成方式 |
|---|---|---|
| `bench_450.jsonl` | 官方题库，450 条，7 字段 | `python -m evals.convert_cases` |
| `case_report.md` | 转换报告：6/6 断言 + 类型/难度分布 | 同上，随题库一起生成 |
| `bench_hard.jsonl` | 难查询集，100 条，7 字段 + 4 个溯源字段 | `python -m evals.make_hard_set` |
| `hard_set_report.md` | 构成报告：四类扰动的失效假设、9 条断言、样例对照 | 同上，随题库一起生成 |

**450 题有 88%（398/450）是多目标题**，所以指标必须用 `doc_recall@k`，单目标 `hit@k`
会把多跳题的结论吃掉。难集沿用同一口径；合并题的标注是两母题并集，需分层列出。

## reports/ —— 实验报告

每组 `.md`（给人看）+ `.json`（给脚本读）成对出现，**内容全部由数据生成**，不写死结论。

| 报告 | 生成命令 | 回答什么问题 |
|---|---|---|
| `retrieval_eval` | `python -m evals.retrieval_eval` | 六步检索链的分档增益（0.764 → 0.833） |
| `qdrant_consistency` | `python -m evals.qdrant_consistency` | 换后端是否改变语义（450/450 分数一致） |
| `qdrant_ef_curve` | `python -m evals.qdrant_ef_curve` | ANN 相对 exact 的召回损失与延迟 |
| `vectorization_experiments` | `python -m evals.vectorization_experiments` | 切分 / 前缀 / 维度的对照实验 |
| `prefix_significance` | `python -m evals.prefix_significance` | 查询前缀方案的显著性检验 |
| `hard_set_diagnosis` | `python -m evals.hard_set_diagnose` | 难集的首轮退化幅度 + `assess` 判据敏感度 |
| `dup_cap_scan` | `python -m evals.dup_cap_scan` | 近重复 gram 频次上限的标定曲线（证明语义正确判据 ≠ 最优降权判据） |
| `assess_criterion` | `python -m evals.assess_criterion` | 自纠正判据可行性：检索侧信号判别力 + oracle 改写挽回上界（不花钱） |
| `graph_eval` | `python -m evals.graph_eval --channel-id X --model Y --limit N` | 生成侧质量与判据信号（**会产生 API 费用**） |
| `decomposition_eval` | `python -m evals.decomposition_eval` | 多意图分解：上界 / 触发器口径 / 合并策略 / 全集净效果（免费） |

前五组服务检索层，最后一组服务编排层——同样按服务对象分开看。

## 约定

1. **报告不是基准**：每次重跑都会覆盖，引用数字时以当次 `json` 为准（R06）。
2. **小于 1pp 的差异不作结论**（R10）；报告须说明 tie-break 与后端（R12 / R13）。
3. 聚合口径只有 `evals/metrics.py` 一份实现（R18），新脚本不要自己算 recall。
4. 生成题库的脚本放 `evals/`（与 `convert_cases.py` 一致），一次性运维脚本才放 `scripts/`。

## 路径常量

在 `src/infra/settings.py`：

```python
BENCH_DIR = data / eval / benches
REPORT_DIR = data / eval / reports
BENCH = benches / bench_450.jsonl  # 检索层
BENCH_HARD = benches / bench_hard.jsonl  # 编排层
```
