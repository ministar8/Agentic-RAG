"""TEI 向量化客户端：批量编码文本、编码查询与服务端范数探针。

仅提供基于 `httpx.AsyncClient` 的异步传输，供建库、评测与在线检索共用。
失败统一抛 `EmbeddingError`（不返回零向量）；客户端显式 `trust_env=False`，
避免本机 TEI 请求被环境变量代理转发。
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

_log = logging.getLogger(__name__)

# 本机 TEI 重试采用线性退避（n × _BACKOFF_BASE），每 _PROGRESS_EVERY 批打一次进度
_BACKOFF_BASE = 1.5
_PROGRESS_EVERY = 5


class EmbeddingError(RuntimeError):
    """向量编码失败或返回体违反契约。"""


class _Transient(Exception):
    """可重试的瞬时失败：429 / 5xx / 网络与读超时（4xx 与结构异常不重试）。"""


def _parse_rows(data: object, expected: int) -> list[list[float]]:
    """校验 TEI `/embed` 返回条数与二维行长一致性；元素数值校验交由 `_to_matrix`。"""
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
    """将向量行转为 float32 矩阵，拦截非数值及 NaN/Inf（含 numpy 静默转换的 None）。"""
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
    """按 `batch_size` 切批，返回 `(批次列表, 总批数)`。"""
    starts = range(0, len(texts), batch_size)
    batches = [(start, texts[start : start + batch_size]) for start in starts]
    return batches, math.ceil(len(texts) / batch_size)


def _log_progress(bi: int, done: int, n_texts: int, total: int, batch_size: int) -> None:
    """仅在多批编码时按间隔输出进度，避免单条在线查询刷屏。"""
    if n_texts > batch_size and (bi % _PROGRESS_EVERY == 0 or bi == total):
        _log.info("编码 %d/%d", done, n_texts)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化；若出现零范数行直接抛 `EmbeddingError`。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    zero_rows = np.where(norms.ravel() == 0)[0]
    if zero_rows.size:
        raise EmbeddingError(f"第 {zero_rows[:5].tolist()} 行范数为 0（文本为空？）")
    return cast(np.ndarray, (matrix / norms).astype(np.float32))


# ---------------------------------------------------------------- 传输与入口
async def _apost(client: httpx.AsyncClient, batch: list[str]) -> list[list[float]]:
    """调用一次 `/embed`，按瞬时/永久错误分类抛出 `_Transient` 或 `EmbeddingError`。"""
    try:
        resp = await client.post("/embed", json={"inputs": batch})
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise _Transient(f"连接失败（TEI 是否在 {C.EMBEDDING_URL}？）: {e}") from e
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise EmbeddingError(f"HTTP 请求异常（{C.EMBEDDING_URL}）: {e}") from e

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
    """批量编码文本为 `(n, dim)` 的 L2 归一化 float32 矩阵；任一批失败即整体失败。

    Args:
        texts: 待编码文本；空列表直接返回 `(0, EMBEDDING_DIM)` 空矩阵。
        batch_size: 每批条数（须 > 0）；None 时在调用期读取 `settings.EMBED_BATCH_SIZE`。
        retries: 瞬时错误重试次数（须 >= 0）；None 时在调用期读取 `settings.EMBED_RETRIES`。

    Raises:
        ValueError: `batch_size` 或 `retries` 越界。
        EmbeddingError: 重试耗尽、HTTP 4xx 或返回体不合契约。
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
    """按前缀方案编码单条查询；`mode=None` 时在调用期读取 `settings.QUERY_PREFIX_MODE`。"""
    mode = C.QUERY_PREFIX_MODE if mode is None else mode
    if mode not in C.QUERY_PREFIXES:
        raise ValueError(f"未知前缀方案 {mode!r}，可选 {list(C.QUERY_PREFIXES)}")
    return cast(np.ndarray, (await aembed_texts([C.QUERY_PREFIXES[mode] + query]))[0])


async def aserved_norm_probe(n: int = 3) -> float:
    """探测服务端返回向量的平均 L2 范数（建库报告用，不重试）。"""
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
