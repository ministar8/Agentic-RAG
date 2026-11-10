"""全局配置：路径与常量。

原则：这里只放"被所有模块依赖、且不含业务逻辑"的东西。
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"

# L1 原始层（不进仓库）
EXTERNAL = DATA / "external" / "bank-rag-benchmark"
PDF_DIR = EXTERNAL / "documents"
CASES_XLSX = EXTERNAL / "bank-rag-benchmark-test-cases.xlsx"

# L2 语料产物层（进仓库）
CORPUS = DATA / "corpus" / "bank"
MD_DIR = CORPUS / "documents"
MANIFEST = CORPUS / "source_manifest.jsonl"
LOAD_REPORT = CORPUS / "load_report.md"
CHUNKS = CORPUS / "chunks.jsonl"
CHUNKS_REPORT = CORPUS / "chunks_report.md"

# L2 评测数据层（进仓库）
EVAL_DIR = DATA / "eval"
BENCH = EVAL_DIR / "bench_450.jsonl"

# L3 索引层（不进仓库）
INDEX_DIR = DATA / "index"
INDEX_META = INDEX_DIR / "index_meta.json"

# Qdrant（Docker 单容器，数据挂在 data/index/qdrant/）
# gRPC 比 REST 快约 75%（实测 p50 5.05 → 1.27 ms，p95 24.4 → 1.5 ms），
# 且结果语义一致（序列 40/40 相同，分数差 3e-08 属 float32 精度）
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333          # REST
QDRANT_GRPC_PORT = 6334     # gRPC（默认走这个）
QDRANT_PREFER_GRPC = True
QDRANT_TIMEOUT = 5

# HNSW 生效阈值（单位 KB）。2MB 集合低于 Qdrant 默认 10MB，不显式下调则
# 索引不建、查询走全扫描，exact/ANN 对照失效。理由与实测见 docs/09-Qdrant向量库设计.md §4。
QDRANT_INDEXING_THRESHOLD_KB = 100
QDRANT_FULL_SCAN_THRESHOLD_KB = 100

# 临时目录（不进仓库）
TMP = DATA / "tmp"
CLEAN_DIFF = TMP / "clean_diff"
CHUNKS_PREVIEW = TMP / "chunks_preview.md"

# ---------------------------------------------------------------- 向量化常量
# TEI 容器，模型 /data/bge-m3（pooling=cls，dtype=float16）
EMBEDDING_URL = "http://localhost:11435"
EMBEDDING_MODEL = "/data/bge-m3"
EMBEDDING_DIM = 1024

# TEI 单次请求上限（/info 的 max_client_batch_size）
EMBED_BATCH_SIZE = 32
EMBED_TIMEOUT = 60
EMBED_RETRIES = 2

# query 前缀方案。对照实验与显著性检验见 docs/08-向量化与索引设计.md、
# data/eval/prefix_significance.md。
QUERY_PREFIX_MODE = "instruction"

QUERY_PREFIXES = {
    "": "",
    "instruction": "为这个句子生成表示以用于检索相关文章：",
    "short": "检索：",
}

# 索引加载时的 L2 范数容差
NORM_TOLERANCE = 1e-5
