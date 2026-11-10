"""评测指标：文档级召回、完全命中、MRR。"""

from __future__ import annotations

import numpy as np

EVAL_K = 5  # 评测截断位置，等于最终证据包条数


def score_case(
    order: np.ndarray, chunks: list[dict], case: dict, k: int = EVAL_K
) -> tuple[float, int, float]:
    """返回 (doc_recall@k, strict_hit@k, mrr@k)。

    用文档级召回而不是命中率：多数案例是多目标（应命中 1–4 份），
    用 hit@k 会把多跳题的结论吃掉。
    """
    expected = set(case["expected_doc_ids"])
    top = order[:k]

    got: list[str] = []
    for i in top:
        d = chunks[i]["doc_id"]
        if d not in got:
            got.append(d)

    recall = len(expected & set(got)) / len(expected) if expected else 0.0
    strict = 1 if expected <= set(got) else 0

    mrr = 0.0
    for rank, i in enumerate(top, 1):
        if chunks[i]["doc_id"] in expected:
            mrr = 1.0 / rank
            break

    return recall, strict, mrr
