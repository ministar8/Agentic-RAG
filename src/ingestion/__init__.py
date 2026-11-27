"""离线数据层：PDF → Markdown → 切块 → 向量索引的逐级产物。

`loaders` 产出 `documents/*.md`，`chunking` 产出 `chunks.jsonl`，`indexer` 产出
Qdrant 集合与 `index_meta.json`。三级之间只通过落盘文件交接、不共享内存状态，
因此任一级都能单独重跑，也都能用上一级的指纹自查是否过期。
"""
