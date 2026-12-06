"""多意图 / 多地域查询拆分与证据轮转合并（纯规则检索策略）。

由产品入口 `aretrieve()` 内部调用（不作为编排图节点，保证单次工具调用仍计为一次检索）：
- `split_intents`: 按「子句边界 + 通用多意图连词」或「>= 2 个显式地域词」切分子查询；
- `merge_evidence`: 按轮转顺序合并各子查询证据、按 `chunk_id` 去重并重编 `rank`
  （跨子查询的池内归一化分数不可比，不按分数混排，避免首子查询占满槽位或模板块被重复强化）。
"""

from __future__ import annotations

import re

from src.retrieval.contracts import EvidenceItem, EvidencePack
from src.retrieval.normalize import explicit_regions

# 子句边界 + 通用多意图连接词。
_INTENT_RE = re.compile(r"[，；,;]\s*(?:另外|还有|以及|同时|顺带)")


def split_intents(query: str) -> list[str]:
    """按多意图连词标记或显式多地域词切分查询；切不出两段则原样返回。

    Args:
        query: 用户原始或改写后的查询。

    Returns:
        拆分后的子查询列表；未触发拆分时返回仅含原查询的单元素列表。
    """
    parts = [p.strip() for p in _INTENT_RE.split(query or "") if p.strip()]
    if len(parts) >= 2:
        return parts
    regions = explicit_regions(query or "")
    if len(regions) >= 2:
        regional = []
        for keep in regions:
            text = query
            for other in regions:
                if other != keep:
                    text = text.replace(other, "")
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"([、,，;；])\1+", r"\1", text)
            text = re.sub(r"[、,，;；]\s*(?=的)", "", text).strip(" 、,，;；")
            if text:
                regional.append(text)
        if len(regional) >= 2:
            return regional
    return [query]


def merge_evidence(packs: list[EvidencePack], top_k: int) -> list[EvidenceItem]:
    """轮转合并各子查询的证据，按 `chunk_id` 去重并重编 `rank`，总数不超过 `top_k`。

    轮转取块可避免首子查询占满预算；去重后候选不足时返回实际可用条数。

    Args:
        packs: 各子查询返回的证据包列表（按子查询原序排列）。
        top_k: 合并后的证据条数上限。

    Returns:
        去重并重新编排 `rank` 后的 `EvidenceItem` 列表。
    """
    if top_k <= 0:
        return []
    lists = [p.get("evidence") or [] for p in packs]
    picked: list[EvidenceItem] = []
    seen: set[str] = set()
    depth = max((len(x) for x in lists), default=0)
    for i in range(depth):
        for lst in lists:
            if i >= len(lst):
                continue
            e = lst[i]
            cid = e.get("chunk_id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            picked.append(e)
            if len(picked) >= top_k:
                return _renumber(picked)
    return _renumber(picked)


def _renumber(evidence: list[EvidenceItem]) -> list[EvidenceItem]:
    """重编 rank：合并后的名次是新的，不能沿用各子查询内的旧 rank。"""
    out: list[EvidenceItem] = [{**e, "rank": i} for i, e in enumerate(evidence, start=1)]
    return out
