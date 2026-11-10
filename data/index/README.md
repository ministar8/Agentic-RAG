# index —— 向量索引（不进仓库）

索引是**缓存**，不是数据。随时可以删，按下面的方式重建。

## 这里放什么

```
index/
├── vectors.npy         # (n_chunks, dim) float32，约 2 MB
└── index_meta.json     # 维度 / embedding 模型 / 块数 / chunks 的 sha256 / 构建时间
```

## 怎么重建

```bash
python -m src.ingestion.indexer
```

约 15 秒（526 次 embedding 调用）。

**重建不读 PDF，只读 `data/corpus/bank/chunks.jsonl`**——保证入库内容与审过的内容完全一致。

## 什么时候会失效

`index_meta.json` 里存着 `chunks.jsonl` 的 `sha256`。以下任一情况会让它失效，建索引脚本会拒绝执行并要求先重跑 S2：

- 改了 `documents/*.md` 但没重跑切分
- 重跑了切分但块数变了
- 换了 embedding 模型或维度

## 为什么不用向量库

526 个块 × 1024 维 = 2 MB，全量余弦相似度不到 1 ms。用 ANN 索引没有收益，却会引入**无法归因的召回损失**——某题召回不到目标时，分不清是语义不匹配还是索引近似，分层归因会被污染。

超过 5 万块再考虑 FAISS，届时只需替换 `indexer.py` 一个文件。
