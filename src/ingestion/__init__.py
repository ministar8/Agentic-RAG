"""离线入库流水线：PDF → Markdown → 切块 → 向量索引。

`loaders` 产出 `documents/*.md`，`chunking` 产出 `chunks.jsonl`，`indexer` 产出
Qdrant 集合与 `index_meta.json`。三级之间仅通过落盘文件交接，任一级均可单独重跑，
并用上一级指纹校验是否过期。
"""
