"""Embedding 客户端：调本机 TEI 容器，返回 L2 归一化的 float32 矩阵。

设计要点（详见 docs/08-向量化与索引设计.md 第 2 节）：

- **归一化做两遍**：服务端已归一化（实测范数 1.000000），客户端再做一次是幂等
  的，目的是防"将来换了模型或服务端配置却没归一化"这类静默错误。
- **失败必须抛，不许填零向量**：零向量永远检索不到，而指标上只表现为"召回率
  低一点"，查不出来。
- 只用标准库 urllib，不引入 requests——这个项目不需要它。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

import numpy as np

from src.core import config as C


class EmbeddingError(RuntimeError):
    """编码失败。宁可让流程停下，也不要写入脏向量。"""


# 本机 TEI 绝不能走系统代理：urllib 默认会读 HTTPS_PROXY，
# 把 localhost 请求也转发出去，结果是一个莫名其妙的连接失败。
# 显式传空 ProxyHandler，只对这一段生效，不影响其他代码。
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(batch: list[str], timeout: int) -> list[list[float]]:
    payload = json.dumps({"inputs": batch}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{C.EMBEDDING_URL}/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise EmbeddingError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise EmbeddingError(f"连接失败（TEI 是否在 {C.EMBEDDING_URL}？）: {e.reason}") from e

    data = json.loads(raw)
    if not isinstance(data, list) or len(data) != len(batch):
        raise EmbeddingError(f"返回条数不符：期望 {len(batch)}，得到 {len(data) if isinstance(data, list) else type(data)}")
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
            except EmbeddingError as e:
                last_err = e
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        else:
            raise EmbeddingError(f"第 {bi}/{total} 批（{len(batch)} 条）重试 {retries} 次仍失败：{last_err}")

        if bi % 5 == 0 or bi == total:
            print(f"  编码 {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)

    matrix = np.asarray(chunks, dtype=np.float32)
    if matrix.shape[1] != C.EMBEDDING_DIM:
        raise EmbeddingError(f"维度不符：期望 {C.EMBEDDING_DIM}，实际 {matrix.shape[1]}")

    return l2_normalize(matrix)


def embed_query(query: str, mode: str = C.QUERY_PREFIX_MODE) -> np.ndarray:
    """编码单条查询，按 mode 加前缀。

    前缀方案由 V3 对照实验确定（docs/08 第 3 节）。索引只建一次，query 侧换前缀
    不触发重建——这正是三组对照能共享同一索引的原因。
    """
    if mode not in C.QUERY_PREFIXES:
        raise ValueError(f"未知前缀方案 {mode!r}，可选 {list(C.QUERY_PREFIXES)}")
    prefixed = C.QUERY_PREFIXES[mode] + query
    return embed_texts([prefixed])[0]


def served_norm_probe(n: int = 3) -> float:
    """实测服务端返回向量的范数，用于写进 index_meta.json。

    这个值不是"我们做了什么"，而是"服务端当时是什么状态"。两个都要记。
    """
    probes = ["范数探针：制度类知识库检索。"] * n
    vecs = np.asarray(_post(probes, C.EMBED_TIMEOUT), dtype=np.float32)
    return float(np.linalg.norm(vecs, axis=1).mean())


if __name__ == "__main__":
    v = embed_texts(["全国工程款专用账户的单笔支付限额是多少"])
    print(f"shape={v.shape}  dtype={v.dtype}  范数={np.linalg.norm(v[0]):.6f}")
    print(f"服务端范数探针：{served_norm_probe():.6f}")
