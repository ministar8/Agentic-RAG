"""在线检索层（零框架依赖）：归一 → 双路召回 → RRF 融合 → 混合重排 → 降权装包。

本文件不重导出子模块，避免导入纯规则模块（如 `normalize` / `bm25`）时隐式加载
基础设施组合根。调用方按需显式导入：
- 产品入口：`chain.aretrieve()`
- 分档评测入口：`chain.arun_chain()`
- 依赖组装与预热：`bootstrap.build_retrieval_context()` / `awarmup()`
"""
