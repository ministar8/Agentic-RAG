"""一次性参数标定与索引一致性扫描脚本归档。

与 `evals/` 根目录下的核心主评测入口（`retrieval_eval` / `decomposition_eval` /
`block_eval` / `e2e_probe` / `ragas_eval`）区分存放，保留完整可复现命令：
- `python -m evals.scans.dup_cap_scan`（近重复 8-gram 频次上限扫描，台账 B11）
- `python -m evals.scans.group_docs_scan`（文档分组份数 2/3/4/5 扫描，台账 A8）
- `python -m evals.scans.qdrant_consistency`（Qdrant 与 numpy 离线一致性核验，台账 B12）
"""
