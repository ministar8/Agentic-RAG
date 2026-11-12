"""TEI 重排客户端（cross-encoder）：**只负责传输，不含排序策略**。

调 TEI `/rerank` 逐对打分。失败抛 `RerankError`，不返回零分、不静默降级——
重排是排序层，静默出错会直接污染指标。

与检索层的分工：
- 本模块（infra）：HTTP、分批、顺序保持、错误翻译；
- `retrieval/pipeline.py` 的 `rerank_stage()`：混合 α、池大小、min-max 归一、
  确定性排序——**策略留在检索链里**，因为它属于本文研究的检索策略。

排序纪律：调用方按 (-score, chunk_id) 排；阈值至少保留 1 条（pipeline 层）。
代理由运行环境处理（`NO_PROXY`），项目不介入。
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request

from src.infra import settings as C


class RerankError(RuntimeError):
    """重排失败。宁可停下，也不要带着假分数继续排。"""


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    """返回与 texts 等长的分数列表（越大越相关）。分批调用，顺序保持。"""
    if not texts:
        return []
    out: list[float] = []
    for start in range(0, len(texts), C.RERANK_BATCH):
        batch = texts[start : start + C.RERANK_BATCH]
        payload = json.dumps(
            {"query": query, "texts": batch, "truncate": True}, ensure_ascii=False
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{C.RERANK_URL}/rerank",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=C.RERANK_TIMEOUT) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            raise RerankError(f"HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RerankError(f"连接失败（TEI rerank 是否在 {C.RERANK_URL}？）: {e.reason}") from e

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RerankError(f"返回不是 JSON: {raw[:120]!r}") from e
        if not isinstance(data, list) or len(data) != len(batch):
            got = len(data) if isinstance(data, list) else type(data)
            raise RerankError(f"返回条数不符：期望 {len(batch)}，得到 {got}")

        batch_scores = [0.0] * len(batch)
        seen: set[int] = set()
        for item in data:
            try:
                idx, score = item["index"], float(item["score"])
            except (KeyError, TypeError, ValueError) as e:
                raise RerankError(f"返回项格式异常: {item!r}") from e
            # index 必须是 0..n-1 的排列：负数会走 Python 负索引写错槽，
            # 重复/缺失会留默认 0.0，浮点会被 int() 截断——都静默污染排序。
            # 条数已校验相等，故「不越界 + 不重复」即等价于完整排列。
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < len(batch):
                raise RerankError(f"返回 index 非整数或越界: {item!r}")
            if idx in seen:
                raise RerankError(f"返回 index 重复: {idx}")
            if not math.isfinite(score):
                raise RerankError(f"返回 score 非有限值: {item!r}")
            seen.add(idx)
            batch_scores[idx] = score
        out.extend(batch_scores)
    return out
