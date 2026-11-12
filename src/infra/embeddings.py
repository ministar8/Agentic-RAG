"""TEI 向量化客户端：批量编码文本、编码查询、探测服务端范数。

只负责传输。编码失败抛 `EmbeddingError`，不会返回零向量——脏向量比报错更难查。

**代理由运行环境处理**（`NO_PROXY`），项目不介入：本机服务是否走代理属于部署问题，
不写进代码。若 shell 里设了 `HTTP_PROXY` 而没把 `localhost` 排除，TEI 调用会失败，
那是环境配置问题，不是这里的 bug。
"""

from __future__ import annotations

import http.client
import json
import logging
import time
import urllib.error
import urllib.request

import numpy as np

from src.infra import settings as C

# 库代码只写日志，不 print：embed_texts 在在线链里每条查询都会被调用一次，
# 用 print 会让服务日志每查一条就多一行。离线批量编码的进度由调用方
# （src.ingestion.indexer 的 CLI）配置 logging 后照常可见。
_log = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """编码失败。宁可让流程停下，也不要写入脏向量。"""


class _Transient(Exception):
    """可重试的失败：429 / 5xx / 网络与读超时。

    4xx（请求体非法、模型名错）与返回结构异常**不在此列**——重试它们只是把
    同一个错误等三倍超时。与 `infra/llm.py` 同一套分类惯例。
    编码是幂等 POST，读超时重试安全（不像流式生成会重复输出）。
    """


def _post(batch: list[str], timeout: int) -> list[list[float]]:
    payload = json.dumps({"inputs": batch}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{C.EMBEDDING_URL}/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        if e.code == 429 or 500 <= e.code < 600:
            raise _Transient(f"HTTP {e.code}: {detail}") from e
        raise EmbeddingError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise _Transient(
            f"连接失败（TEI 是否在 {C.EMBEDDING_URL}？）: {getattr(e, 'reason', e)}"
        ) from e
    except (OSError, http.client.HTTPException) as e:
        raise EmbeddingError("读取向量化响应失败") from e

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise EmbeddingError(f"返回不是 JSON: {raw[:120]!r}") from e
    if not isinstance(data, list) or len(data) != len(batch):
        raise EmbeddingError(
            f"返回条数不符：期望 {len(batch)}，"
            f"得到 {len(data) if isinstance(data, list) else type(data)}"
        )
    if not all(isinstance(row, list) for row in data):
        raise EmbeddingError("返回行不是数组（期望二维浮点数组）")
    widths = {len(row) for row in data}
    if len(widths) != 1:
        raise EmbeddingError(f"返回行长不齐: {sorted(widths)}")
    return data


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化。零范数直接报错——那说明文本是空的。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    zero_rows = np.where(norms.ravel() == 0)[0]
    if zero_rows.size:
        raise EmbeddingError(f"第 {zero_rows[:5].tolist()} 行范数为 0（文本为空？）")
    return (matrix / norms).astype(np.float32)


def embed_texts(
    texts: list[str],
    batch_size: int = C.EMBED_BATCH_SIZE,
    retries: int = C.EMBED_RETRIES,
) -> np.ndarray:
    """把一批文本编码成 (n, dim) 的归一化向量。任一批失败则整体失败。"""
    if not texts:
        return np.zeros((0, C.EMBEDDING_DIM), dtype=np.float32)

    chunks: list[list[float]] = []
    total = (len(texts) + batch_size - 1) // batch_size

    for bi, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                chunks.extend(_post(batch, C.EMBED_TIMEOUT))
                break
            except _Transient as e:
                last_err = e
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        else:
            raise EmbeddingError(
                f"第 {bi}/{total} 批（{len(batch)} 条）重试 {retries} 次仍失败：{last_err}"
            )

        # 只在批量作业时打进度：单条查询不该在服务日志里留「编码 1/1」这种行
        if len(texts) > batch_size and (bi % 5 == 0 or bi == total):
            _log.info("编码 %d/%d", min(start + batch_size, len(texts)), len(texts))

    matrix = np.asarray(chunks, dtype=np.float32)
    if matrix.shape[1] != C.EMBEDDING_DIM:
        raise EmbeddingError(f"维度不符：期望 {C.EMBEDDING_DIM}，实际 {matrix.shape[1]}")

    return l2_normalize(matrix)


def embed_query(query: str, mode: str = C.QUERY_PREFIX_MODE) -> np.ndarray:
    """编码单条查询，按 mode 加前缀。"""
    if mode not in C.QUERY_PREFIXES:
        raise ValueError(f"未知前缀方案 {mode!r}，可选 {list(C.QUERY_PREFIXES)}")
    return embed_texts([C.QUERY_PREFIXES[mode] + query])[0]


def served_norm_probe(n: int = 3) -> float:
    """探测服务端返回向量的 L2 范数。"""
    probes = ["范数探针：制度类知识库检索。"] * n
    try:
        rows = _post(probes, C.EMBED_TIMEOUT)
    except _Transient as e:
        # 探针不重试，但对外仍只抛 EmbeddingError（本模块的错误契约）
        raise EmbeddingError(f"范数探针失败：{e}") from e
    vecs = np.asarray(rows, dtype=np.float32)
    return float(np.linalg.norm(vecs, axis=1).mean())
