"""全局配置：路径、端点与常量。

原则：这里只放"被所有模块依赖、且不含业务逻辑"的东西。

取值优先级（高 → 低）：
    1. 进程环境变量（shell / `docker -e` / CI 注入）
    2. `.env.local`（本地覆盖，不进仓库）
    3. `.env`（默认配置，不进仓库；模板见 `.env.example`）
    4. 本文件里的默认值

**`.env` 只放随机器/部署变化的参数**（端点、端口、超时、批量、集合名、
HNSW 阈值）。实验定稿参数——`RRF_K`、重排混合 `α`、降权 `λ`、打包预算、
召回条数、`QUERY_PREFIX_MODE`——留在代码里：它们一改就改变 450 题指标，
放进 `.env` 等于允许指标静默漂移。定稿值与实测依据见
`data/eval/reports/retrieval_eval.md` 与 `optimization_record.md`。

`.env` 由下面的 `_load_dotenv()` 用标准库解析，不引 python-dotenv，
保持 `infra/` 零新增依赖（`retrieval/` 零框架依赖，R20）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NotRequired, TypedDict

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
# 两类东西作用不同，分开放：
#   benches/  题库 = 评测输入，只增不改（bench_450 / 未来的 bench_hard）
#   reports/  实验报告 = 脚本输出，可随时重跑覆盖
EVAL_DIR = DATA / "eval"
BENCH_DIR = EVAL_DIR / "benches"
REPORT_DIR = EVAL_DIR / "reports"
BENCH = BENCH_DIR / "bench_450.jsonl"  # 官方题库，评测唯一真源
BENCH_HARD = BENCH_DIR / "bench_hard.jsonl"  # 难查询集（扰动生成，验证自纠正）

# L3 索引层（不进仓库）
INDEX_DIR = DATA / "index"
INDEX_META = INDEX_DIR / "index_meta.json"

# 临时目录（不进仓库）
TMP = DATA / "tmp"
CLEAN_DIFF = TMP / "clean_diff"
CHUNKS_PREVIEW = TMP / "chunks_preview.md"

# 会话持久化（SQLite checkpointer，运行时产物，不进仓库）
SESSION_DB = DATA / "sessions.db"


# ---------------------------------------------------------------- .env 加载
def _load_dotenv(path: Path, *, override: bool, protected: frozenset[str]) -> None:
    """最小 `.env` 解析器：`KEY=VALUE`、`export ` 前缀、整行 `#` 注释、成对引号。

    不支持行尾注释（值里的 `#` 原样保留，避免误伤密码 / 带 fragment 的 URL），
    也不支持多行值。`protected` 里的键是 shell 已显式设置的，任何文件都不覆盖。
    格式错误按「跳过」处理而不是报错：.env 是运维文件，不能因为一行写错就
    让整个进程起不来；但类型转换错误（见 `_int/_float/_bool`）会直接抛错。
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key in protected:
            continue
        if override or key not in os.environ:
            os.environ[key] = value


# 先记住 shell 已显式设置的键，保证「shell > .env.local > .env」这条优先级
_SHELL_ENV = frozenset(os.environ)
_load_dotenv(ROOT / ".env", override=False, protected=_SHELL_ENV)
_load_dotenv(ROOT / ".env.local", override=True, protected=_SHELL_ENV)


def _str(name: str, default: str) -> str:
    return os.environ.get(name) or default


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f".env 配置 {name}={raw!r} 不是整数") from e


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f".env 配置 {name}={raw!r} 不是数字") from e


def _bool(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f".env 配置 {name}={raw!r} 不是布尔值（用 true/false）")


# ---------------------------------------------------------------- 日志
# 只影响入口（CLI / 服务启动）；库代码只发日志、不配置 handler，见 infra/logging.py
LOG_LEVEL = _str("LOG_LEVEL", "INFO").upper()

# ---------------------------------------------------------------- Qdrant
# Docker 单容器，数据挂在 data/index/qdrant/
# gRPC 比 REST 快约 75%（实测 p50 5.05 → 1.27 ms，p95 24.4 → 1.5 ms），
# 且结果语义一致（序列 40/40 相同，分数差 3e-08 属 float32 精度）
QDRANT_HOST = _str("QDRANT_HOST", "localhost")
QDRANT_PORT = _int("QDRANT_PORT", 6333)  # REST
QDRANT_GRPC_PORT = _int("QDRANT_GRPC_PORT", 6334)  # gRPC（默认走这个）
QDRANT_PREFER_GRPC = _bool("QDRANT_PREFER_GRPC", True)
QDRANT_TIMEOUT = _int("QDRANT_TIMEOUT", 5)

# 集合名。离线建库与在线检索共用，改它必须同步重建索引。
QDRANT_COLLECTION = _str("QDRANT_COLLECTION", "bank_chunks_v1")

# HNSW 生效阈值（单位 KB）。2MB 集合低于 Qdrant 默认 10MB，不显式下调则
# 索引不建、查询走全扫描，exact/ANN 对照失效。实测见 data/eval/reports/qdrant_ef_curve.md。
QDRANT_INDEXING_THRESHOLD_KB = _int("QDRANT_INDEXING_THRESHOLD_KB", 100)
QDRANT_FULL_SCAN_THRESHOLD_KB = _int("QDRANT_FULL_SCAN_THRESHOLD_KB", 100)

# ---------------------------------------------------------------- 向量化常量
# TEI 容器，模型 /data/bge-m3（pooling=cls，dtype=float16）
EMBEDDING_URL = _str("EMBEDDING_URL", "http://localhost:11435")
EMBEDDING_MODEL = _str("EMBEDDING_MODEL", "/data/bge-m3")
EMBEDDING_DIM = _int("EMBEDDING_DIM", 1024)

# TEI 单次请求上限（/info 的 max_client_batch_size）
EMBED_BATCH_SIZE = _int("EMBED_BATCH_SIZE", 32)
EMBED_TIMEOUT = _int("EMBED_TIMEOUT", 60)
EMBED_RETRIES = _int("EMBED_RETRIES", 2)

# ---------------------------------------------------------------- 重排
# TEI rerank，cross-encoder（bge-reranker-v2-m3）
RERANK_URL = _str("RERANK_URL", "http://localhost:11436")
RERANK_TIMEOUT = _int("RERANK_TIMEOUT", 30)
RERANK_BATCH = _int("RERANK_BATCH", 32)

# ---------------------------------------------------------------- 生成侧模型
# provider=stub 不联网：用确定性的假模型跑通图（闸门 2a 用，避免把「图是否正确」
# 和「模型是否好用」两个变量混在一起）。
# 真实模型统一使用 openai 协议；CHANNEL_CONFIGS 按渠道共享连接配置。
# 密钥放 .env.local（不进仓库），不要写进 .env。
LLM_PROVIDER = _str("LLM_PROVIDER", "stub")
LLM_BASE_URL = _str("LLM_BASE_URL", "")
LLM_API_KEY = _str("LLM_API_KEY", "")
LLM_MODEL = _str("LLM_MODEL", "")
LLM_EXTRA_BODY = _str("LLM_EXTRA_BODY", "{}")
# 默认非思考基线温度为 0；思考模式可能忽略此参数。
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.0)
LLM_TIMEOUT = _int("LLM_TIMEOUT", 60)
# 只对 429 / 5xx / 网络错误重试；4xx（含密钥错）不重试，否则一个错 key 要等三倍超时
LLM_RETRIES = _int("LLM_RETRIES", 2)
LLM_RETRY_BACKOFF = _float("LLM_RETRY_BACKOFF", 1.0)


class ModelConfig(TypedDict):
    """模型专属请求参数；未设置时不注入厂商选项。"""

    extra_body: NotRequired[dict[str, object]]


class ChannelConfig(TypedDict):
    """渠道共享连接配置；models 以允许使用的 API 模型名为键。"""

    provider: str
    label: str
    base_url: str
    api_key_env: str
    models: dict[str, ModelConfig]


CHANNEL_CONFIGS: dict[str, ChannelConfig] = {
    "aliyun": {
        "provider": "openai",
        "label": "阿里云百炼",
        "base_url": _str("ALIYUN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key_env": "ALIYUN_API_KEY",
        "models": {
            name.strip(): {} for name in _str("ALIYUN_MODELS", "").split(",") if name.strip()
        },
    },
    "deepseek": {
        "provider": "openai",
        "label": "DeepSeek 官方",
        "base_url": _str("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "api_key_env": "DEEPSEEK_API_KEY",
        "models": {
            name.strip(): {} for name in _str("DEEPSEEK_MODELS", "").split(",") if name.strip()
        },
    },
    "xiaomi": {
        "provider": "openai",
        "label": "小米官方 · MiMo",
        "base_url": _str("XIAOMI_BASE_URL", "https://api.xiaomimimo.com/v1"),
        "api_key_env": "XIAOMI_API_KEY",
        "models": {
            name.strip(): {} for name in _str("XIAOMI_MODELS", "").split(",") if name.strip()
        },
    },
}

# 会话状态的存储后端（U04：先只做短期）。见 infra/checkpointer.py
CHECKPOINTER_KIND = _str("CHECKPOINTER_KIND", "memory")

# ---------------------------------------------------------------- 编排
# 自纠正判据模式。heuristic = 零参数判据、不调模型；llm = ISSUP 式模型评判、
# 每题多一次调用（约 2K token）。默认仍取 heuristic：llm 判据的判别力尚未
# 用留出集验证，未验证的判据不进默认链路（见 data/eval/reports/assess_llm.md）。
ASSESS_MODE = _str("ASSESS_MODE", "heuristic")

# ---------------------------------------------------------------- 实验定稿参数
# 以下**不读 .env**：改动即改变 450 题指标，必须重跑评测并更新报告。
# query 前缀方案。对照实验见 data/eval/reports/vectorization_experiments.md、
# 显著性检验见 data/eval/reports/prefix_significance.md。
QUERY_PREFIX_MODE = "instruction"

QUERY_PREFIXES = {
    "": "",
    "instruction": "为这个句子生成表示以用于检索相关文章：",
    "short": "检索：",
}

# 索引加载时的 L2 范数容差
NORM_TOLERANCE = 1e-5


# ---------------------------------------------------------------- 自检
def _mask(secret: str) -> str:
    """密钥脱敏：只留末 4 位。空值明确显示「未设置」，否则分不清是空还是没读到。"""
    if not secret:
        return "(未设置)"
    return f"***{secret[-4:]}" if len(secret) > 8 else "***"


if __name__ == "__main__":
    # python -m src.infra.settings：打印生效值与来源，排查「改了 .env 没生效」
    _keys = [
        ("LOG_LEVEL", LOG_LEVEL),
        ("QDRANT_HOST", QDRANT_HOST),
        ("QDRANT_PORT", QDRANT_PORT),
        ("QDRANT_GRPC_PORT", QDRANT_GRPC_PORT),
        ("QDRANT_PREFER_GRPC", QDRANT_PREFER_GRPC),
        ("QDRANT_TIMEOUT", QDRANT_TIMEOUT),
        ("QDRANT_COLLECTION", QDRANT_COLLECTION),
        ("QDRANT_INDEXING_THRESHOLD_KB", QDRANT_INDEXING_THRESHOLD_KB),
        ("QDRANT_FULL_SCAN_THRESHOLD_KB", QDRANT_FULL_SCAN_THRESHOLD_KB),
        ("EMBEDDING_URL", EMBEDDING_URL),
        ("EMBEDDING_MODEL", EMBEDDING_MODEL),
        ("EMBEDDING_DIM", EMBEDDING_DIM),
        ("EMBED_BATCH_SIZE", EMBED_BATCH_SIZE),
        ("EMBED_TIMEOUT", EMBED_TIMEOUT),
        ("EMBED_RETRIES", EMBED_RETRIES),
        ("RERANK_URL", RERANK_URL),
        ("RERANK_TIMEOUT", RERANK_TIMEOUT),
        ("RERANK_BATCH", RERANK_BATCH),
        ("LLM_PROVIDER", LLM_PROVIDER),
        ("LLM_BASE_URL", LLM_BASE_URL),
        ("LLM_MODEL", LLM_MODEL),
        # 密钥只显示末 4 位：这条命令会被贴进 issue / 聊天记录
        ("LLM_API_KEY", _mask(LLM_API_KEY)),
        ("LLM_TEMPERATURE", LLM_TEMPERATURE),
        ("LLM_TIMEOUT", LLM_TIMEOUT),
        ("LLM_RETRIES", LLM_RETRIES),
        ("CHECKPOINTER_KIND", CHECKPOINTER_KIND),
        ("ASSESS_MODE", ASSESS_MODE),
    ]
    print(f"ROOT = {ROOT}")
    print(f"{'键':<32}{'生效值':<28}来源")
    print("-" * 74)
    for k, v in _keys:
        src = "shell" if k in _SHELL_ENV else ("env 文件" if k in os.environ else "代码默认")
        print(f"{k:<32}{str(v):<28}{src}")
    print("-" * 74)
    print(f"实验定稿参数（不进 .env）：QUERY_PREFIX_MODE={QUERY_PREFIX_MODE}")
    print("密钥只显示末 4 位，完整值请查 .env.local")
