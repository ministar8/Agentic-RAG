"""TEI 向量化客户端：批量编码文本、编码查询、探测服务端范数。

只负责传输。编码失败抛 `EmbeddingError`，不会返回零向量——脏向量比报错更难查。

**只有 httpx 异步传输**：`aembed_texts` / `aembed_query` 供建库、评测与在线链
共用，退避用 `asyncio.sleep` 不阻塞事件循环。返回体校验（`_parse_rows`）、
`_to_matrix`、`_check_dim`、`_plan_batches`、`l2_normalize` 是单点实现，
传输层之外的口径不存在第二份。

代理属于部署问题（`NO_PROXY`），不写进代码：shell 里设了 `HTTP_PROXY` 又没排除
localhost，TEI 调用失败是环境配置，不是这里的 bug。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import cast

import httpx
import numpy as np

from src.infra import settings as C

# 库代码只写日志，不 print：`aembed_query` 在在线链里每条查询都会被调用一次，
# 用 print 会让服务日志每查一条就多一行。离线批量编码的进度由调用方
# （src.ingestion.indexer 的 CLI）配置 logging 后照常可见。
_log = logging.getLogger(__name__)

# 退避与进度密度放模块常量而非 .env：它们只影响失败时的等待和日志条数，不改
# 450 题指标。线性退避（第 n 次重试等 n × 基数）与 `infra/llm.py` 同形。
_BACKOFF_BASE = 1.5
_PROGRESS_EVERY = 5


class EmbeddingError(RuntimeError):
    """编码失败。宁可让流程停下，也不要写入脏向量。"""


class _Transient(Exception):
    """可重试的失败：429 / 5xx / 网络与读超时。

    4xx（请求体非法、模型名错）与返回结构异常**不在此列**——重试它们只是把
    同一个错误等三倍超时。与 `infra/llm.py` 同一套分类惯例。
    编码是幂等 POST，读超时重试安全（不像流式生成会重复输出）。
    """


def _parse_rows(data: object, expected: int) -> list[list[float]]:
    """校验 TEI `/embed` 返回体：条数、行形状、行长一致。

    只有这一处校验，放宽任何一条都会让脏向量进索引。元素是否为数值交给
    `_to_matrix` 兜底，省掉每批 32 × 1024 次 `isinstance`。
    """
    if not isinstance(data, list) or len(data) != expected:
        raise EmbeddingError(
            f"返回条数不符：期望 {expected}，"
            f"得到 {len(data) if isinstance(data, list) else type(data)}"
        )
    if not data:
        return []
    if not all(isinstance(row, list) for row in data):
        raise EmbeddingError("返回行不是数组（期望二维浮点数组）")
    widths = {len(row) for row in data}
    if len(widths) != 1:
        raise EmbeddingError(f"返回行长不齐: {sorted(widths)}")
    return cast(list[list[float]], data)


def _to_matrix(vectors: list[list[float]]) -> np.ndarray:
    """把校验过的行转成 float32 矩阵，脏值一律收进本模块的错误契约。

    `None` 会被 numpy 静默转成 NaN，范数归一化拦不住它——不在这里拦住，
    索引里就多一条永远匹配不上的脏向量。
    """
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as e:
        raise EmbeddingError(f"返回含非数值元素: {e}") from e
    if not np.isfinite(matrix).all():
        raise EmbeddingError("返回含 NaN/Inf 元素")
    return matrix


def _check_dim(matrix: np.ndarray) -> np.ndarray:
    """校验矩阵形状，返回原矩阵供链式调用。"""
    if matrix.ndim != 2 or matrix.shape[1] != C.EMBEDDING_DIM:
        raise EmbeddingError(f"维度不符：期望 (n, {C.EMBEDDING_DIM})，实际 {matrix.shape}")
    return matrix


def _plan_batches(texts: list[str], batch_size: int) -> tuple[list[tuple[int, list[str]]], int]:
    """切批并返回 (批次, 总批数)；`batch_size` 由调用方校验，避免同一份校验写两处。"""
    starts = range(0, len(texts), batch_size)
    batches = [(start, texts[start : start + batch_size]) for start in starts]
    return batches, math.ceil(len(texts) / batch_size)


def _log_progress(bi: int, done: int, n_texts: int, total: int, batch_size: int) -> None:
    """按批打进度；单条查询不该在服务日志里留「编码 1/1」这种行。"""
    if n_texts > batch_size and (bi % _PROGRESS_EVERY == 0 or bi == total):
        _log.info("编码 %d/%d", done, n_texts)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化。零范数直接报错——那说明文本是空的。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    zero_rows = np.where(norms.ravel() == 0)[0]
    if zero_rows.size:
        raise EmbeddingError(f"第 {zero_rows[:5].tolist()} 行范数为 0（文本为空？）")
    return cast(np.ndarray, (matrix / norms).astype(np.float32))


# ───────────────────── 传输层与入口 ─────────────────────
#
# 退避改用 asyncio.sleep：等待重试时不阻塞事件循环，并发编码多批时其他协程
# 照常推进。分批、退避倍数、返回体校验、维度校验、前缀方案、归一化全部共用
# 上面那一份实现。
async def _apost(client: httpx.AsyncClient, batch: list[str]) -> list[list[float]]:
    """发一次 `/embed`，错误按 `_Transient` / `EmbeddingError` 分类。"""
    try:
        resp = await client.post("/embed", json={"inputs": batch})
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise _Transient(f"连接失败（TEI 是否在 {C.EMBEDDING_URL}？）: {e}") from e

    if resp.status_code >= 400:
        detail = resp.text[:200]
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            raise _Transient(f"HTTP {resp.status_code}: {detail}")
        raise EmbeddingError(f"HTTP {resp.status_code}: {detail}")

    try:
        data = resp.json()
    except (json.JSONDecodeError, ValueError) as e:
        raise EmbeddingError(f"返回不是 JSON: {resp.content[:120]!r}") from e
    return _parse_rows(data, len(batch))


async def aembed_texts(
    texts: list[str],
    batch_size: int | None = None,
    retries: int | None = None,
) -> np.ndarray:
    """把一批文本编码成 (n, dim) 的归一化向量；任一批重试耗尽即整体失败。

    分批、退避倍数、维度校验、L2 归一都是共享实现，传输层是 httpx 异步客户端。

    Args:
        texts: 待编码文本；空列表直接返回 (0, EMBEDDING_DIM) 空矩阵，不发请求。
        batch_size: 每批条数，必须为正；None 取 `settings.EMBED_BATCH_SIZE`。
        retries: 仅对 429 / 5xx / 网络错误生效，必须非负；None 取 `EMBED_RETRIES`。

    默认值在**调用时**才从 settings 取：写进函数签名会在 import 时冻结，
    改 `.env` 或测试里 patch `C.EMBED_BATCH_SIZE` 都会静默不生效。

    Raises:
        ValueError: `batch_size` 或 `retries` 越界（配置写错，不是运行时故障）。
        EmbeddingError: 任一批重试耗尽，或返回体不合契约。
    """
    size = C.EMBED_BATCH_SIZE if batch_size is None else batch_size
    tries = C.EMBED_RETRIES if retries is None else retries
    if size <= 0:
        raise ValueError(f"batch_size 必须为正：{size}")
    if tries < 0:
        raise ValueError(f"retries 必须非负：{tries}")
    if not texts:
        return np.zeros((0, C.EMBEDDING_DIM), dtype=np.float32)

    plan, total = _plan_batches(texts, size)
    vectors: list[list[float]] = []

    # trust_env=False：在线链只连本机 TEI，不读 shell 的 HTTP_PROXY。
    async with httpx.AsyncClient(
        base_url=C.EMBEDDING_URL, timeout=C.EMBED_TIMEOUT, trust_env=False
    ) as client:
        for bi, (start, batch) in enumerate(plan, start=1):
            last_err: Exception | None = None
            for attempt in range(tries + 1):
                try:
                    vectors.extend(await _apost(client, batch))
                    break
                except _Transient as e:
                    last_err = e
                    if attempt < tries:
                        await asyncio.sleep(_BACKOFF_BASE * (attempt + 1))
            else:
                raise EmbeddingError(
                    f"第 {bi}/{total} 批（{len(batch)} 条）重试 {tries} 次仍失败：{last_err}"
                )

            _log_progress(bi, min(start + size, len(texts)), len(texts), total, size)

    return l2_normalize(_check_dim(_to_matrix(vectors)))


async def aembed_query(query: str, mode: str | None = None) -> np.ndarray:
    """编码单条查询，按 mode 加前缀；mode 不在 `C.QUERY_PREFIXES` 里时抛 ValueError。

    `mode=None` 取 `settings.QUERY_PREFIX_MODE`（同样在调用时解析，理由见
    `aembed_texts`）。
    """
    mode = C.QUERY_PREFIX_MODE if mode is None else mode
    if mode not in C.QUERY_PREFIXES:
        raise ValueError(f"未知前缀方案 {mode!r}，可选 {list(C.QUERY_PREFIXES)}")
    return cast(np.ndarray, (await aembed_texts([C.QUERY_PREFIXES[mode] + query]))[0])


async def aserved_norm_probe(n: int = 3) -> float:
    """探测服务端返回向量的 L2 范数；建库报告用。n 必须为正，探针失败不重试。"""
    if n <= 0:
        raise ValueError(f"n 必须为正：{n}")
    probes = ["范数探针：制度类知识库检索。"] * n
    async with httpx.AsyncClient(
        base_url=C.EMBEDDING_URL, timeout=C.EMBED_TIMEOUT, trust_env=False
    ) as client:
        try:
            rows = await _apost(client, probes)
        except _Transient as e:
            raise EmbeddingError(f"范数探针失败：{e}") from e
    vecs = _check_dim(_to_matrix(rows))
    return float(np.linalg.norm(vecs, axis=1).mean())
