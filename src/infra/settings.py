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
    让整个进程起不来；但类型转换错误（见 `_int/_float/_json_object`）会直接抛错。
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
    """读字符串配置；**空值等同未设置**，一律回落默认值。

    `.env` 里写 `QDRANT_HOST=` 与不写等价——这是刻意的取舍：允许空字符串会让
    「忘了填」与「明确要空」在运行期不可区分，而这两者在本项目里从未需要区分。
    需要「不发送某字段」的语义时用 JSON 里的 `null`（见 `CHANNEL_CONFIGS`）。
    """
    return os.environ.get(name) or default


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
    """读一个 JSON 对象配置；空值返回空 dict，格式错误直接抛错。

    抛错而不是跳过：这是「参数写错」而不是「运维文件少一行」，静默吞掉会让
    一个本该生效的 vendor 选项消失，而现象是「模型行为变了」——极难归因。
    """
    raw = _str(name, "").strip()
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
    """读逗号分隔的字符串列表；空值返回空元组（= 该能力未启用）。

    与 `_str` 同一套「空等同未设置」的取舍：`CORS_ORIGINS=` 与不写等价，
    都表示「同源部署，不需要 CORS」。
    """
    raw = os.environ.get(name) or ""
    return tuple(part.strip() for part in raw.split(",") if part.strip())


# ---------------------------------------------------------------- 日志
# 只影响入口（CLI / 服务启动）；库代码只发日志、不配置 handler，见 infra/logging.py
LOG_LEVEL = _str("LOG_LEVEL", "INFO").upper()

# ---------------------------------------------------------------- HTTP
# 前后端分域部署时才需要；留空表示同源（`main.create_app` 不挂 CORS 中间件）。
# 例：CORS_ORIGINS=https://rag.example.com,https://www.rag.example.com
CORS_ORIGINS = _strs("CORS_ORIGINS")

# ---------------------------------------------------------------- Qdrant
# Docker 单容器，数据挂在 data/index/qdrant/
# 传输层固定 REST：异步客户端下 grpc.aio 通道与事件循环的绑定在多 loop
# （测试、CLI、uvicorn reload）场景里不稳定，而 491 点 exact 检索下两者延迟
# 相当（见 infra/vectorstore 模块头）。早期同步客户端的 gRPC 端口与
# `QDRANT_PREFER_GRPC` 开关已随同步实现一并移除——留着它们只会让人以为
# 「改 .env 就能换传输层」。
QDRANT_HOST = _str("QDRANT_HOST", "localhost")
QDRANT_PORT = _int("QDRANT_PORT", 6333, minimum=1, maximum=65535)
QDRANT_TIMEOUT = _int("QDRANT_TIMEOUT", 5, minimum=1)

# 集合名。离线建库与在线检索共用，改它必须同步重建索引。
QDRANT_COLLECTION = _str("QDRANT_COLLECTION", "bank_chunks_v1")

# HNSW 生效阈值（单位 KB）。2MB 集合低于 Qdrant 默认 10MB，不显式下调则
# 索引不建、查询走全扫描，exact/ANN 对照失效。实测见 data/eval/reports/qdrant_ef_curve.md。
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
# provider=stub 不联网：用确定性的假模型跑通图（闸门 2a 用，避免把「图是否正确」
# 和「模型是否好用」两个变量混在一起）。
# 真实模型统一使用 openai 协议；CHANNEL_CONFIGS 按渠道共享连接配置。
# 密钥放 .env.local（不进仓库），不要写进 .env。
LLM_PROVIDER = _str("LLM_PROVIDER", "stub")
LLM_BASE_URL = _str("LLM_BASE_URL", "")
LLM_API_KEY = _str("LLM_API_KEY", "")
LLM_MODEL = _str("LLM_MODEL", "")
LLM_EXTRA_BODY = _str("LLM_EXTRA_BODY", "{}")
# 默认非思考基线温度为 0。注意「忽略」和「拒收」是两件事：部分思考模式端点
# 对 temperature 直接返回 400，此时用 *_EXTRA_BODY 的 `{"temperature": null}`
# 让请求体不出现该字段（见 llm.build_chat_model 的校验）。
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.0, minimum=0.0, maximum=2.0)
LLM_TIMEOUT = _int("LLM_TIMEOUT", 60, minimum=1)
# 只对 429 / 5xx / 网络错误重试；4xx（含密钥错）不重试，否则一个错 key 要等三倍超时
LLM_RETRIES = _int("LLM_RETRIES", 2, minimum=0)
LLM_RETRY_BACKOFF = _float("LLM_RETRY_BACKOFF", 1.0, minimum=0.0)


class ModelConfig(TypedDict):
    """模型专属请求参数；未设置时不注入厂商选项。

    目前只承载 `extra_body`，且内容按渠道共用（同一个渠道的模型共享一份连接，
    参数也按连接粒度配置）。`{"temperature": null}` 是唯一带语义的哨兵值：
    表示请求体不发送 temperature。
    """

    extra_body: NotRequired[dict[str, object]]


class ChannelConfig(TypedDict):
    """渠道共享连接配置；models 以允许使用的 API 模型名为键。"""

    provider: str
    label: str
    base_url: str
    api_key_env: str
    models: dict[str, ModelConfig]


def _models(names_env: str, extra_env: str) -> dict[str, ModelConfig]:
    """渠道白名单：`*_MODELS` 的逗号分隔名 → 该渠道共用的模型参数条目。

    同名重复自动去掉（dict 键唯一，保留首次出现的位置）。`extra_body` 来自
    `*_EXTRA_BODY`（JSON 对象），只放**该渠道所有模型共用**的请求体补充项，
    例如 `{"temperature": null}` 表示端点不接受该参数、请求体里干脆不发。
    没有补充项时条目保持空 dict——目录本身就是「启用白名单」，不含任何默认参数。
    """
    extra = _json_object(extra_env)
    return {
        name.strip(): ({"extra_body": dict(extra)} if extra else {})
        for name in _str(names_env, "").split(",")
        if name.strip()
    }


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

# 服务会话状态统一持久化到 SQLite；memory 仅由测试显式创建。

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
        ("CORS_ORIGINS", ",".join(CORS_ORIGINS) or "(同源，未启用)"),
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
        # 密钥只显示末 4 位：这条命令会被贴进 issue / 聊天记录
        ("LLM_API_KEY", _mask(LLM_API_KEY)),
        ("LLM_TEMPERATURE", LLM_TEMPERATURE),
        ("LLM_TIMEOUT", LLM_TIMEOUT),
        ("LLM_RETRIES", LLM_RETRIES),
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
