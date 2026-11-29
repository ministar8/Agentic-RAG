# index —— 向量索引（不进仓库）

索引是**缓存**，不是数据。随时可以删，按下面的方式重建。

## 这里放什么

```
index/
├── qdrant/             # Qdrant 容器的存储目录（Docker volume 挂载点）
├── index_meta.json     # 集合名 / 模型 / 维度 / 点数 / chunks 指纹 / HNSW 参数 / 构建时间
└── index_report.md     # 建索引报告：13 项断言 + 近重复挤占统计
```

向量只存 Qdrant 一份，**不落 vectors.npy**。评测需要矩阵时用
`infra/vectorstore.py` 的 `adump_vectors()` 从集合读回。

## 怎么重建

```bash
python -m src.ingestion.indexer
```

**重建不读 PDF，只读 `data/corpus/bank/chunks.jsonl`**——保证入库内容与审过的内容完全一致。

## 两道新鲜度校验

`indexer` 重建前先跑 `check_corpus_fresh()`；`check_fresh()` 供索引一致性检查使用。
任一不过都说明当前集合不能作为可信基线：

| 校验 | 比什么 | 不过时的提示 |
|---|---|---|
| `check_corpus_fresh()` | `documents/*.md` 的清单指纹 vs `chunks.jsonl` 里记录的 | `documents/*.md 已变化，先跑 python -m src.ingestion.chunking` |
| `check_fresh()` | `chunks.jsonl` 的规范化文本 sha256 vs `index_meta.json` 里记录的，并核对集合点数 | `chunks.jsonl 已变化，需重建索引` |

第一道是必要的：indexer 只读 `chunks.jsonl`、不读 md，改了 md 却没重跑切分时，
`chunks.jsonl` 本身没变，只看它自己的 sha 是发现不了的。

两道文本指纹都先经 `read_text()` 再 hash 字符串（不是 hash 文件字节），universal
newlines 会把 CRLF 归一成 LF，所以**指纹不随检出平台的换行风格变化**。

## 什么时候会失效

- 改了 `documents/*.md` 但没重跑切分 → 第一道校验拦住
- 重跑了切分（块数或内容变了）→ 第二道校验拦住
- 换了 embedding 模型或维度 → 维度断言（I2 / Q2）失败

## 重建失败时会发生什么

- 向量层断言失败：不删除旧集合，也不移除旧 `index_meta.json`。
- 集合层断言失败：旧元数据已在 drop 前移除，新集合不写元数据，避免被旧指纹误认证。
- 只有向量层与集合层断言全过，才写入新的 `index_meta.json`。

## 为什么用 Qdrant 而不是本地矩阵

491 块 × 1024 维只有 2 MB，全量余弦确实不到 2 ms——但索引层要的是**可替换的后端**
与**可测的 ANN**：`exact=True` 与 HNSW 两条路径都能跑，才能测出「ANN 召回损失」，
也才能把 `Q5 HNSW 索引已建立` 作为断言（索引没建成时 ANN 会静默退化为全扫描，
看起来"零损失"，实际没测到）。

当前规模下产品与评测都走 `exact=True`（精度不劣、延迟相当），ANN 只用于规模化实验，
曲线见 `data/eval/reports/qdrant_ef_curve.md`。集合名来自 `.env` 的 `QDRANT_COLLECTION`。
