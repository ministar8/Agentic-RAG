"""TEI 重排客户端（cross-encoder）：仅负责异步传输与返回校验，不含排序策略。

调用 TEI `/rerank` 逐对打分；失败直接抛 `RerankError`（不重试、不静默降级）。
混合权重与重排策略留在 `retrieval/fuse.py`；客户端显式 `trust_env=False`，
避免本机 TEI 请求被环境变量代理转发。
"""

from __future__ import annotations

import json
import math

import httpx

from src.infra import settings as C


class RerankError(RuntimeError):
    """重排调用失败或返回体违反契约。"""


def _scores_from_items(data: object, batch_size: int) -> list[float]:
    """将 TEI 返回项还原为与输入同序的分数列表。

    严格校验 `index` 构成 `0..batch_size-1` 完整排列（拦截负索引、bool、浮点、重复）
    且 `score` 为有限值，防止静默污染排序。
    """
    if not isinstance(data, list) or len(data) != batch_size:
        got = len(data) if isinstance(data, list) else type(data)
        raise RerankError(f"返回条数不符：期望 {batch_size}，得到 {got}")

    scores = [0.0] * batch_size
    seen: set[int] = set()
    for item in data:
        try:
            idx, raw_score = item["index"], item["score"]
        except (KeyError, TypeError) as e:
            raise RerankError(f"返回项格式异常: {item!r}") from e
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < batch_size:
            raise RerankError(f"返回 index 非整数或越界: {item!r}")
        if idx in seen:
            raise RerankError(f"返回 index 重复: {idx}")
        if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
            raise RerankError(f"返回 score 非数值: {item!r}")
        score = float(raw_score)
        if not math.isfinite(score):
            raise RerankError(f"返回 score 非有限值: {item!r}")
        seen.add(idx)
        scores[idx] = score
    return scores


async def arerank_scores(query: str, texts: list[str]) -> list[float]:
    """分批调用 `/rerank` 打分，返回与 `texts` 等长且同序的分数列表（不重试）。

    Args:
        query: 用户原始查询。
        texts: 候选块正文列表；空输入返回空列表。

    Raises:
        ValueError: `RERANK_BATCH` 不为正。
        RerankError: 网络/HTTP 错误或返回体不合契约。
    """
    batch_size = C.RERANK_BATCH
    if batch_size <= 0:
        raise ValueError(f"RERANK_BATCH 必须为正：{batch_size}")
    if not texts:
        return []
    out: list[float] = []
    async with httpx.AsyncClient(
        base_url=C.RERANK_URL, timeout=C.RERANK_TIMEOUT, trust_env=False
    ) as client:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            try:
                resp = await client.post(
                    "/rerank", json={"query": query, "texts": batch, "truncate": True}
                )
            except (httpx.HTTPError, httpx.InvalidURL) as e:
                raise RerankError(f"连接失败（TEI rerank 是否在 {C.RERANK_URL}？）: {e}") from e
            if resp.status_code >= 400:
                raise RerankError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            try:
                data = resp.json()
            except (json.JSONDecodeError, ValueError) as e:
                raise RerankError(f"返回不是 JSON: {resp.content[:120]!r}") from e
            out.extend(_scores_from_items(data, len(batch)))
    return out
