"""评测指标：文档级召回、完全命中、MRR，以及统一的聚合口径。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

EVAL_K = 5  # 评测截断位置，等于最终证据包条数


def score_case(
    order: np.ndarray,
    chunks: Sequence[Mapping[str, Any]],
    case: Mapping[str, Any],
    k: int = EVAL_K,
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


def aggregate(
    rows: list[tuple[float, int, float]],
    by_type: dict[str, list[tuple[float, int, float]]] | None = None,
) -> dict[str, Any]:
    """汇总逐题结果；by_type 传分类型明细时一并返回。

    所有评测脚本共用这一份口径，避免同一指标在不同报告里算法不同。
    """

    def agg(items: list[tuple[float, int, float]]) -> dict[str, Any]:
        return {
            "n": len(items),
            "recall": sum(x[0] for x in items) / len(items) if items else float("nan"),
            "strict": sum(x[1] for x in items) / len(items) if items else float("nan"),
            "mrr": sum(x[2] for x in items) / len(items) if items else float("nan"),
        }

    out = agg(rows)
    if by_type is not None:
        out["by_type"] = {t: agg(v) for t, v in by_type.items()}
    return out


def aggregate_cases(
    orders_and_cases: Iterable[tuple[np.ndarray, Mapping[str, Any], Sequence[Mapping[str, Any]]]],
    k: int = EVAL_K,
) -> dict[str, Any]:
    """从 (排序, 案例, 块列表) 序列直接算指标并按问题类型分组。"""
    per_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for order, case, chunks in orders_and_cases:
        per_type[case["qtype"]].append(score_case(order, chunks, case, k))
    rows = [x for v in per_type.values() for x in v]
    return aggregate(rows, per_type)
