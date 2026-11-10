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
VECTORS = INDEX_DIR / "vectors.npy"
INDEX_META = INDEX_DIR / "index_meta.json"

# Qdrant（Docker 单容器，数据挂在 data/index/qdrant/）
# gRPC 比 REST 快约 75%（实测 p50 5.05 → 1.27 ms，p95 24.4 → 1.5 ms），
# 且结果语义一致（序列 40/40 相同，分数差 3e-08 属 float32 精度）
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333          # REST
QDRANT_GRPC_PORT = 6334     # gRPC（默认走这个）
QDRANT_PREFER_GRPC = True
QDRANT_TIMEOUT = 5
QDRANT_URL = f"http://{QDRANT_HOST}:{QDRANT_PORT}"
QDRANT_META = INDEX_DIR / "qdrant_meta.json"

# HNSW 生效阈值（单位 KB）——这两项不设，ANN 对照就是假的。
#
# Qdrant 默认两者都是 10000 KB（10 MB）：
#   indexing_threshold   小于此值→优化器不建 HNSW 索引（实测 indexed_vectors_count=0）
#   full_scan_threshold  小于此值→查询直接全扫描，索引不参与
# 我们的集合只有 2 MB，**两个条件都不满足**，于是 exact 与 ANN 走的是同一条路径，
# 测出来的"ANN 召回损失 = 0"是假象（这个坑已踩过一次）。
#
# 降到 100 KB 后索引真正建立（indexed_vectors_count=491），ANN 损失才测得出：0.19pp。
# 论文里应说明：阈值下调是为了让近似检索路径生效以完成对照，不是性能需要。
QDRANT_INDEXING_THRESHOLD_KB = 100
QDRANT_FULL_SCAN_THRESHOLD_KB = 100

# 检索候选池大小（给融合/重排留余量，不是最终出包数）
RECALL_K = 20

# 临时目录（不进仓库）
TMP = DATA / "tmp"
CLEAN_DIFF = TMP / "clean_diff"
CHUNKS_PREVIEW = TMP / "chunks_preview.md"

# ---------------------------------------------------------------- 加载常量
EXPECTED_DOCS = 100

# 固定页眉判定：跨页出现比例 ≥ 该值，且行长 < HEADER_MAX_LEN
HEADER_PAGE_RATIO = 0.80
HEADER_MAX_LEN = 30

# 文档最低字数，低于此值视为抽取失败
MIN_DOC_CHARS = 500

# 文档状态三态（实测：现行有效 80 / 已废止 19 / 征求意见稿·从未生效 1）
STATUS_VALUES = ("现行有效", "已废止", "征求意见稿/从未生效")

# ---------------------------------------------------------------- 向量化常量
# TEI 容器，模型 /data/bge-m3（pooling=cls，dtype=float16）
EMBEDDING_URL = "http://localhost:11435"
EMBEDDING_MODEL = "/data/bge-m3"
EMBEDDING_DIM = 1024

# TEI 单次请求上限（/info 的 max_client_batch_size）
EMBED_BATCH_SIZE = 32
EMBED_TIMEOUT = 60
EMBED_RETRIES = 2

# query 前缀方案：""（裸查询）/ "instruction"（bge-zh 指令串）/ "short"（"检索："）
# 由 V3 对照实验确定，写入 index_meta.json
#
# 实测结论（450 题，配对 bootstrap 5000 次）：
#   裸查询 0.7068 → 指令前缀 0.7480，Δ +4.12pp，95% CI [+1.98, +6.36] 显著
#   五类问题全部正向提升，逻辑推理 +7.3pp 最大，版本更新 +2.0pp 最小
# 与 bge-m3 官方"无需 query instruction"的说法相反，但本场景 query 高度口语化
# （中位 33 字），指令前缀带来的收益是可测的。证据见 data/eval/s3_significance.md
QUERY_PREFIX_MODE = "instruction"

QUERY_PREFIXES = {
    "": "",
    "instruction": "为这个句子生成表示以用于检索相关文章：",
    "short": "检索：",
}

# 索引加载时的 L2 范数容差
NORM_TOLERANCE = 1e-5
