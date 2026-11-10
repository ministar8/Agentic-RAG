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
