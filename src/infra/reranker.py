"""TEI 重排客户端（cross-encoder）：**只负责传输，不含排序策略**。

调 TEI `/rerank` 逐对打分。失败抛 `RerankError`，不返回零分、不静默降级——
重排是排序层，静默出错会直接污染指标。

与检索层的分工：
- 本模块（infra）：HTTP、分批、顺序保持、错误翻译；
- `retrieval/fuse.py` 的 `arerank_stage()`：混合 α、池大小、min-max 归一、
  确定性排序——**策略留在检索链里**，因为它属于本文研究的检索策略。

**只有 httpx 异步传输**：index 排列校验抽成 `_scores_from_items` 单点实现——
那段校验是防「静默污染排序」的唯一闸门，复制一份就等于给它开了后门。

排序纪律：调用方按 (-score, chunk_id) 排；阈值至少保留 1 条（pipeline 层）。
代理由运行环境处理（`NO_PROXY`），项目不介入；客户端显式 `trust_env=False`。
"""

from __future__ import annotations

import json
import math

import httpx

from src.infra import settings as C


class RerankError(RuntimeError):
    """重排失败。宁可停下，也不要带着假分数继续排。"""


def _scores_from_items(data: object, batch_size: int) -> list[float]:
    """把 TEI 返回项还原成与请求同序的分数列表。

    index 必须是 0..n-1 的排列：负数会走 Python 负索引写错槽，重复/缺失会留
    默认 0.0，浮点会被 int() 截断——都静默污染排序。条数已校验相等，故
    「不越界 + 不重复」即等价于完整排列。
    """
    if not isinstance(data, list) or len(data) != batch_size:
        got = len(data) if isinstance(data, list) else type(data)
        raise RerankError(f"返回条数不符：期望 {batch_size}，得到 {got}")

    scores = [0.0] * batch_size
    seen: set[int] = set()
    for item in data:
        try:
            idx, score = item["index"], float(item["score"])
        except (KeyError, TypeError, ValueError) as e:
            raise RerankError(f"返回项格式异常: {item!r}") from e
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < batch_size:
            raise RerankError(f"返回 index 非整数或越界: {item!r}")
        if idx in seen:
            raise RerankError(f"返回 index 重复: {idx}")
        if not math.isfinite(score):
            raise RerankError(f"返回 score 非有限值: {item!r}")
        seen.add(idx)
        scores[idx] = score
    return scores


async def arerank_scores(query: str, texts: list[str]) -> list[float]:
    """重排打分：返回与 texts 等长的分数列表（越大越相关）。分批调用，顺序保持。

    **不重试**：重排是排序层，重试会掩盖服务端不稳定；失败就抛 `RerankError`，
    由上层决定降级还是报错。

    Args:
        query: 用户原始查询（不是归一文本，口径见 `arerank_stage`）。
        texts: 候选块正文，顺序即返回分数的顺序。

    Returns:
        与 texts 等长的分数列表。空输入返回空列表。

    Raises:
        ValueError: `RERANK_BATCH` 不为正（配置写错，在发请求前就失败）。
        RerankError: HTTP 错误、连接失败或返回体不合契约。
    """
    if C.RERANK_BATCH <= 0:
        raise ValueError(f"RERANK_BATCH 必须为正：{C.RERANK_BATCH}")
    if not texts:
        return []
    out: list[float] = []
    async with httpx.AsyncClient(
        base_url=C.RERANK_URL, timeout=C.RERANK_TIMEOUT, trust_env=False
    ) as client:
        for start in range(0, len(texts), C.RERANK_BATCH):
            batch = texts[start : start + C.RERANK_BATCH]
            try:
                resp = await client.post(
                    "/rerank", json={"query": query, "texts": batch, "truncate": True}
                )
            except (httpx.TimeoutException, httpx.TransportError) as e:
                raise RerankError(f"连接失败（TEI rerank 是否在 {C.RERANK_URL}？）: {e}") from e
            if resp.status_code >= 400:
                raise RerankError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            try:
                data = resp.json()
            except (json.JSONDecodeError, ValueError) as e:
                raise RerankError(f"返回不是 JSON: {resp.content[:120]!r}") from e
            out.extend(_scores_from_items(data, len(batch)))
    return out
