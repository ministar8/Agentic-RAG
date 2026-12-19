"""全局配置：路径、部署参数与实验定稿常量。

优先级（高 → 低）：进程环境变量 > `.env.local` > `.env` > 代码默认值。
`.env` 只放部署相关参数（端点、端口、超时、批量、集合名、HNSW 阈值）；
会影响 450 题基线的实验定稿参数留在代码里，由标准库解析 `.env` 以保持零新增依赖。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import NotRequired, TypedDict, cast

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

# L2 评测数据层（进仓库：benches/ 存放评测题库，reports/ 存放可重跑覆盖的实验报告）
EVAL_DIR = DATA / "eval"
BENCH_DIR = EVAL_DIR / "benches"
REPORT_DIR = EVAL_DIR / "reports"
BENCH = BENCH_DIR / "bench_450.jsonl"
BENCH_HARD = BENCH_DIR / "bench_hard.jsonl"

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
    """最小 `.env` 解析器：支持 `KEY=VALUE`、`export `、整行 `#` 与成对引号。

    不覆盖 `protected`（shell 环境变量）；不支持行尾注释与多行值，格式非法行跳过。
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
        if not key or not key.isascii() or not key.isidentifier():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env_key = key.upper() if os.name == "nt" else key
        if env_key in protected:
            continue
        if override or env_key not in os.environ:
            os.environ[env_key] = value


_SHELL_ENV = frozenset(os.environ)
_load_dotenv(ROOT / ".env", override=False, protected=_SHELL_ENV)
_load_dotenv(ROOT / ".env.local", override=True, protected=_SHELL_ENV)


def _str(name: str, default: str) -> str:
    """读字符串配置；空值或纯空白等同未设置，回落默认值。"""
    raw = (os.environ.get(name) or "").strip()
    return raw or default


def _int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(f".env 配置 {name}={raw!r} 不是整数") from e
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f".env 配置 {name}={value} 超出允许范围（min={minimum}, max={maximum}）")
    return value


def _float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(f".env 配置 {name}={raw!r} 不是数字") from e
    if (
        not math.isfinite(value)
        or (minimum is not None and value < minimum)
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f".env 配置 {name}={value} 超出允许范围（min={minimum}, max={maximum}）")
    return value


def _json_object(name: str) -> dict[str, object]:
    """读 JSON 对象配置；空值返回空 dict，格式或类型非法直接抛错。"""
    raw = _str(name, "")
    if not raw:
        return {}
    try:
        value: object = json.loads(raw)
    except ValueError as e:
        raise ValueError(f".env 配置 {name} 不是合法 JSON") from e
    if not isinstance(value, dict):
        raise ValueError(f".env 配置 {name} 必须是 JSON 对象")
    return cast(dict[str, object], value)


def _strs(name: str) -> tuple[str, ...]:
    """读逗号分隔的字符串列表；空值返回空元组。"""
    raw = os.environ.get(name) or ""
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _bool(name: str, default: bool) -> bool:
    """读布尔配置（支持 true/false/1/0/yes/no/on/off），非法值直接抛错。"""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f".env 配置 {name}={raw!r} 不是合法布尔值")


# ---------------------------------------------------------------- 日志 / HTTP / 鉴权
LOG_LEVEL = _str("LOG_LEVEL", "INFO").upper()
# 分域部署时填写逗号分隔来源；留空表示同源，不挂 CORS 中间件
CORS_ORIGINS = _strs("CORS_ORIGINS")

# JWT 登录鉴权：默认启用；本地无登录调试可设 AUTH_ENABLED=false 退回 X-User-Id。
AUTH_ENABLED = _bool("AUTH_ENABLED", True)
# 管理员用户名白名单（逗号分隔，忽略大小写）；注册命中或首个注册账号将获得 admin 角色。
AUTH_ADMIN_USERNAMES = tuple(name.lower() for name in _strs("AUTH_ADMIN_USERNAMES"))
# 生产环境建议通过环境变量或 .env.local 注入高熵密钥；留空时由 security.resolve_jwt_secret
# 自动生成并持久化到 data/.jwt_secret。
JWT_SECRET = _str("JWT_SECRET", "")
JWT_ACCESS_TTL_SECONDS = _int("JWT_ACCESS_TTL_SECONDS", 1800, minimum=60, maximum=86400)
JWT_REFRESH_TTL_SECONDS = _int(
    "JWT_REFRESH_TTL_SECONDS", 7 * 86400, minimum=300, maximum=90 * 86400
)
JWT_COOKIE_SECURE = _bool("JWT_COOKIE_SECURE", False)
JWT_SECRET_FILE = DATA / ".jwt_secret"

# ---------------------------------------------------------------- 对话长记忆
# 同会话业务轮次双水位线 Token 预算：
# 未摘要业务轮次累计达到高水位（TRIGGER）时触发一次批量滚动摘要，保留低水位（KEEP）
# 且不少于 MIN_RECENT_TURNS 轮完整原文，更早批次一次性压入 summary；MAX_TURNS 作为极短对话安全帽。
MEMORY_TRIGGER_TOKENS = _int("MEMORY_TRIGGER_TOKENS", 3000, minimum=100, maximum=100000)
MEMORY_KEEP_TOKENS = _int("MEMORY_KEEP_TOKENS", 1500, minimum=50, maximum=100000)
MEMORY_MIN_RECENT_TURNS = _int("MEMORY_MIN_RECENT_TURNS", 2, minimum=0, maximum=20)
MEMORY_MAX_TURNS = _int("MEMORY_MAX_TURNS", 20, minimum=1, maximum=100)
# 意图路由看到的最近历史轮数
MEMORY_ROUTER_TURNS = _int("MEMORY_ROUTER_TURNS", 6, minimum=1, maximum=20)
# 超出高水位的早期轮次是否开启批量滚动摘要（持久化到 checkpoint，零新增表）
MEMORY_SUMMARY_ENABLED = _bool("MEMORY_SUMMARY_ENABLED", True)
# 滚动摘要最大字符数上限，防止长对话摘要自身失控膨胀
MEMORY_SUMMARY_MAX_CHARS = _int("MEMORY_SUMMARY_MAX_CHARS", 800, minimum=100, maximum=4000)

# ---------------------------------------------------------------- Qdrant
# Docker 单容器（数据挂 data/index/qdrant/），固定走 REST（见 infra/vectorstore.py）
QDRANT_HOST = _str("QDRANT_HOST", "localhost")
QDRANT_PORT = _int("QDRANT_PORT", 6333, minimum=1, maximum=65535)
QDRANT_TIMEOUT = _int("QDRANT_TIMEOUT", 5, minimum=1)
QDRANT_COLLECTION = _str("QDRANT_COLLECTION", "bank_chunks_v1")

# 2MB 小集合低于 Qdrant 默认 10MB 阈值会导致不建 HNSW 索引，需显式下调（单位 KB）
QDRANT_INDEXING_THRESHOLD_KB = _int("QDRANT_INDEXING_THRESHOLD_KB", 100, minimum=0)
QDRANT_FULL_SCAN_THRESHOLD_KB = _int("QDRANT_FULL_SCAN_THRESHOLD_KB", 100, minimum=0)

# ---------------------------------------------------------------- 向量化常量
# TEI 容器，模型 /data/bge-m3（pooling=cls，dtype=float16）
EMBEDDING_URL = _str("EMBEDDING_URL", "http://localhost:11435")
EMBEDDING_MODEL = _str("EMBEDDING_MODEL", "/data/bge-m3")
EMBEDDING_DIM = _int("EMBEDDING_DIM", 1024, minimum=1)

# TEI 单次请求上限（/info 的 max_client_batch_size）
EMBED_BATCH_SIZE = _int("EMBED_BATCH_SIZE", 32, minimum=1)
EMBED_TIMEOUT = _int("EMBED_TIMEOUT", 60, minimum=1)
EMBED_RETRIES = _int("EMBED_RETRIES", 2, minimum=0)

# ---------------------------------------------------------------- 重排
# TEI rerank，cross-encoder（bge-reranker-v2-m3）
RERANK_URL = _str("RERANK_URL", "http://localhost:11436")
RERANK_TIMEOUT = _int("RERANK_TIMEOUT", 30, minimum=1)
RERANK_BATCH = _int("RERANK_BATCH", 32, minimum=1)

# ---------------------------------------------------------------- 生成侧模型
# provider=stub 为离线假模型；真实模型统一走 openai 协议，密钥放 .env.local
LLM_PROVIDER = _str("LLM_PROVIDER", "stub")
LLM_BASE_URL = _str("LLM_BASE_URL", "")
LLM_API_KEY = _str("LLM_API_KEY", "")
LLM_MODEL = _str("LLM_MODEL", "")
LLM_EXTRA_BODY = _str("LLM_EXTRA_BODY", "{}")
# 默认温度 0；拒收 temperature 的端点可在 *_EXTRA_BODY 设 {"temperature": null} 表示不发该键
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.0, minimum=0.0, maximum=2.0)
LLM_TIMEOUT = _int("LLM_TIMEOUT", 60, minimum=1)
# 仅对 429 / 5xx / 网络错误重试，4xx 立即失败
LLM_RETRIES = _int("LLM_RETRIES", 2, minimum=0)
LLM_RETRY_BACKOFF = _float("LLM_RETRY_BACKOFF", 1.0, minimum=0.0)


class ModelConfig(TypedDict):
    """模型专属请求参数；仅在有渠道级补充项时携带 `extra_body`。"""

    extra_body: NotRequired[dict[str, object]]


class ChannelConfig(TypedDict):
    """渠道共享连接配置；models 以允许使用的 API 模型名为键。"""

    provider: str
    label: str
    base_url: str
    api_key_env: str
    models: dict[str, ModelConfig]


def _models(names_env: str, extra_env: str) -> dict[str, ModelConfig]:
    """把 `*_MODELS` 白名单解析为模型参数字典，按需注入渠道共用的 `*_EXTRA_BODY`。"""
    extra = _json_object(extra_env)
    return {name: ({"extra_body": dict(extra)} if extra else {}) for name in _strs(names_env)}


CHANNEL_CONFIGS: dict[str, ChannelConfig] = {
    "aliyun": {
        "provider": "openai",
        "label": "阿里云百炼",
        "base_url": _str("ALIYUN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key_env": "ALIYUN_API_KEY",
        "models": _models("ALIYUN_MODELS", "ALIYUN_EXTRA_BODY"),
    },
    "deepseek": {
        "provider": "openai",
        "label": "DeepSeek 官方",
        "base_url": _str("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "api_key_env": "DEEPSEEK_API_KEY",
        "models": _models("DEEPSEEK_MODELS", "DEEPSEEK_EXTRA_BODY"),
    },
    "xiaomi": {
        "provider": "openai",
        "label": "小米官方 · MiMo",
        "base_url": _str("XIAOMI_BASE_URL", "https://api.xiaomimimo.com/v1"),
        "api_key_env": "XIAOMI_API_KEY",
        "models": _models("XIAOMI_MODELS", "XIAOMI_EXTRA_BODY"),
    },
}

# ---------------------------------------------------------------- 实验定稿参数
# 以下不读 .env：改动即改变 450 题基线，须重跑评测并更新报告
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
    """密钥脱敏，仅保留末 4 位。"""
    if not secret:
        return "(未设置)"
    return f"***{secret[-4:]}" if len(secret) > 8 else "***"


if __name__ == "__main__":
    # python -m src.infra.settings：打印生效值与来源，排查「改了 .env 没生效」
    _keys = [
        ("LOG_LEVEL", LOG_LEVEL),
        ("CORS_ORIGINS", ",".join(CORS_ORIGINS) or "(同源，未启用)"),
        ("AUTH_ENABLED", AUTH_ENABLED),
        ("JWT_SECRET", _mask(JWT_SECRET)),
        ("JWT_ACCESS_TTL_SECONDS", JWT_ACCESS_TTL_SECONDS),
        ("JWT_REFRESH_TTL_SECONDS", JWT_REFRESH_TTL_SECONDS),
        ("JWT_COOKIE_SECURE", JWT_COOKIE_SECURE),
        ("MEMORY_TRIGGER_TOKENS", MEMORY_TRIGGER_TOKENS),
        ("MEMORY_KEEP_TOKENS", MEMORY_KEEP_TOKENS),
        ("MEMORY_MIN_RECENT_TURNS", MEMORY_MIN_RECENT_TURNS),
        ("MEMORY_MAX_TURNS", MEMORY_MAX_TURNS),
        ("MEMORY_ROUTER_TURNS", MEMORY_ROUTER_TURNS),
        ("MEMORY_SUMMARY_ENABLED", MEMORY_SUMMARY_ENABLED),
        ("MEMORY_SUMMARY_MAX_CHARS", MEMORY_SUMMARY_MAX_CHARS),
        ("QDRANT_HOST", QDRANT_HOST),
        ("QDRANT_PORT", QDRANT_PORT),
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
        ("LLM_API_KEY", _mask(LLM_API_KEY)),
        ("LLM_EXTRA_BODY", LLM_EXTRA_BODY),
        ("LLM_TEMPERATURE", LLM_TEMPERATURE),
        ("LLM_TIMEOUT", LLM_TIMEOUT),
        ("LLM_RETRIES", LLM_RETRIES),
        ("LLM_RETRY_BACKOFF", LLM_RETRY_BACKOFF),
    ]
    print(f"ROOT = {ROOT}")
    print(f"{'键':<32}{'生效值':<28}来源")
    print("-" * 74)
    for k, v in _keys:
        has_val = bool((os.environ.get(k) or "").strip())
        src = "shell" if (has_val and k in _SHELL_ENV) else ("env 文件" if has_val else "代码默认")
        print(f"{k:<32}{str(v):<28}{src}")
    print("-" * 74)
    print("模型渠道（CHANNEL_CONFIGS）：")
    for cid, cfg in CHANNEL_CONFIGS.items():
        key_env = cfg["api_key_env"]
        key_val = _mask((os.environ.get(key_env) or "").strip())
        models_txt = ", ".join(cfg["models"]) or "(未启用)"
        print(f"  {cid:<10} base={cfg['base_url']}  key={key_val}  models={models_txt}")
    print("-" * 74)
    print(f"实验定稿参数（不进 .env）：QUERY_PREFIX_MODE={QUERY_PREFIX_MODE}")
    print("密钥只显示末 4 位，完整值请查 .env.local")
