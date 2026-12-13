# index —— 向量索引缓存（不进仓库）

本目录存放 Qdrant 向量索引与构建凭据，定位为**可随时删除重建的缓存**。除本说明外，其余文件均被 `.gitignore` 忽略。

## 目录结构

```text
data/index/
├── qdrant/           # Qdrant 容器持久化卷目录
├── index_meta.json   # 可用凭据（集合名、模型、维度、点数、HNSW 参数、chunks 指纹）
└── index_report.md   # 构建报告（I1–I7b / Q1–Q5 共 13 条断言 + 近重复挤占统计）
```

向量只存 Qdrant 一份，不单独落盘 `vectors.npy`；评测需要矩阵时通过 `src.infra.vectorstore.adump_vectors()` 读取。

## 重建方式

```bash
python -m src.ingestion.indexer
```

- 重建只读 `data/corpus/bank/chunks.jsonl`（不读 PDF），保证入库内容与审核过的切块一致。
- 运行期单篇制度的上传、状态切换（现行有效/已废止）与删除无需全量重建，可直接通过 `/api/knowledge/documents`（前端“知识库管理”抽屉）在线完成 Qdrant 分批写入与 `CorpusStore.reload()` 原子热更新。
- 若本机 shell 配置了 HTTP 代理，因 `qdrant-client` 默认 `trust_env=True`，运行前须设置 `NO_PROXY=localhost,127.0.0.1`。

## 新鲜度校验与门禁

| 检查函数 | 比对内容 | 失败时的保护行为 |
|---|---|---|
| `check_corpus_fresh()` | `documents/*.md` 语料总指纹 vs `chunks.jsonl` 头部指纹 | 阻断建库并提示先重跑 `chunking` |
| `check_fresh()` | `index_meta.json` 的集合名、`chunks_sha256` 及 Qdrant 实际点数 | 判定索引过期或重建中断 |
| 向量层断言（I1–I7b） | 数量、维度、L2 范数、有限值、dtype、重编码稳定性、自检索 | **保留旧集合与旧元数据**并中止重建 |
| 集合层断言（Q1–Q5） | 点数、维度/距离、抽样正文与必填 payload、HNSW 就绪 | 旧元数据已在重建前失效，**不写新元数据** |

文本指纹均先按 UTF-8 规范化换行（CRLF/CR → LF）再取 SHA-256，不随操作系统的换行风格漂移。

## 检索后端说明

当前规模（491 块 × 1024 维，约 2 MB）下，在线检索与评测均使用 `exact=True`；同时通过下调 Qdrant 阈值强制构建 HNSW（由 Q5 断言验证），以便开展 ANN 召回损失对照实验（见 `data/eval/reports/qdrant_ef_curve.md`）。集合名由 `.env` 的 `QDRANT_COLLECTION` 控制。
