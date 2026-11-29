"""降权、截断与装包：单包预算、top_k 配额、文档分组展开。

纯 CPU 阶段，全部同步。450 题基线依赖的打包口径（保底块、单文档上限、
预算随份数缩放、确定性排序）只在这里实现一份，改造别处不应悄悄改掉它。
"""

from __future__ import annotations

import re

from src.retrieval.contracts import EvidenceItem, EvidencePack, EvidenceSeed, FusedCandidate
from src.retrieval.corpus import CorpusStore, det_sort, est_tokens

PACK_BUDGET_TOKENS = 3000  # 证据包 token 预算

# U05 模板/近重复降权：dup_group 非空的块 score × (1−λ)。
# 系数由 450 题扫描定（λ 0.6–0.8 平台取中值 0.7）；只降权不删除（D25）。
# is_template 是 dup_group 的真子集，故只用 dup_group 一个标记。
DOWNWEIGHT_LAM = 0.7

# 全局块排序会被模板段挤占，故按文档分组展开。M=4 由 50 题 MiMo 答案质量 A/B
# 标定（group4 优于 group2）；装包用「每文档保底 1 块 + 单文档上限」，450 题覆盖
# 扫描确认 group4 为拐点（见 group_docs_scan.md / pack_budget_scan.md）。
# 默认份数与预算锚点分开，见 `_budget_for`。
GROUP_DOC_LIMIT = 4

# 预算锚点：M=2 对应 `PACK_BUDGET_TOKENS`，M=4 对应 6000；不随默认份数漂移。
PACK_BUDGET_BASE_DOCS = 2

# 单文档 token 上限：6000 总预算 / 4 份文档 = 1500，防止高分文档吃光预算。
PER_DOC_CAP_TOKENS = 1500

_SUPPLEMENT_PRIMARY_RE = re.compile(r"(?:只|仅)补充\s*(A\d{2,3})")


def _with_referenced_primaries(
    docs: list[str], evidence: list[EvidenceItem], *, store: CorpusStore
) -> list[str]:
    """补充通知入选时，把其声明的主规程插到自身后面。"""
    meta = store.metadata()
    available = {row["doc_id"] for row in meta.values()}
    referenced: dict[str, list[str]] = {}
    for item in evidence:
        doc_id = item["doc_id"]
        if doc_id in referenced:
            continue
        row = meta[item["chunk_id"]]
        if "补充通知" not in row["doc_title"]:
            continue
        match = _SUPPLEMENT_PRIMARY_RE.search(row["text"])
        if match and match.group(1) in available:
            referenced[doc_id] = [match.group(1)]
    out: list[str] = []
    for doc_id in docs:
        if doc_id not in out:
            out.append(doc_id)
        for primary in referenced.get(doc_id, []):
            if primary not in out:
                out.append(primary)
    return out


def downweight(
    items: list[FusedCandidate], lam: float = DOWNWEIGHT_LAM, *, store: CorpusStore
) -> list[FusedCandidate]:
    """U05 模板/近重复降权：dup_group 非空的块 score × (1−lam)，再确定性重排。

    只降权、不删除（D25：一刀切过滤/去重实测有害）。返回新列表不改入参
    （入参可能是缓存共享的 dict）。
    """
    if lam <= 0 or not items:
        return det_sort(items)
    meta = store.metadata()
    out = []
    for it in items:
        it2 = it.copy()
        if meta[it2["chunk_id"]].get("dup_group"):
            it2["score"] = it2["score"] * (1 - lam)
        out.append(it2)
    return det_sort(out)


def _select_top_k(
    ranked: list[FusedCandidate], top_k: int, max_per_doc: int | None = None
) -> list[FusedCandidate]:
    """按分数取 top_k；可选每文档块数上限，限额不足时用被跳过的块补齐。"""
    if max_per_doc is None or max_per_doc <= 0:
        return ranked[:top_k]
    selected: list[FusedCandidate] = []
    skipped: list[FusedCandidate] = []
    counts: dict[str, int] = {}
    for item in ranked:
        doc = item["doc_id"]
        if counts.get(doc, 0) >= max_per_doc:
            skipped.append(item)
            continue
        selected.append(item)
        counts[doc] = counts.get(doc, 0) + 1
        if len(selected) == top_k:
            break
    if len(selected) < top_k:
        selected.extend(skipped[: top_k - len(selected)])
    return selected


def pack(
    ranked: list[FusedCandidate], *, budget: int = PACK_BUDGET_TOKENS, store: CorpusStore
) -> list[FusedCandidate]:
    """按 token 预算整块装包：装得下就装整块，不切半块；首块超预算也保留。

    入参已由调用方按 top_k 截断，所以证据条数上限是 top_k；预算不足或某块
    超预算被跳过时，实际条数会少于 top_k（本语料单块最大 583 token，
    top_k=5 时预算恒不生效，条数必为 5）。
    """
    meta = store.metadata()
    out: list[FusedCandidate] = []
    used = 0
    for item in ranked:
        row = meta[item["chunk_id"]]
        cost = est_tokens(row["text"])
        if out and used + cost > budget:
            continue
        out.append(item)
        used += cost
        if used >= budget:
            break
    return out


def _budget_for(limit: int) -> int:
    """分组证据包的 token 预算，随文档份数线性缩放。

    M=2 → 3000（锚点，与 `PACK_BUDGET_TOKENS` 一致）；M=4 → 6000。
    预算锚点不跟随 `GROUP_DOC_LIMIT`：默认份数改为 4 后，M=4 仍应拿 6000。

    **为什么不固定 3000**：M=4 时单文档上限 1500，4 份满配需 6000；预算不放大
    则保底块之后无空间填相邻块，答案若在文档中部仍被挡掉，扩覆盖会**自我抵消**
    （判据判「不足」、图也扩了，证据却无实质变化）。预算与份数绑定后干预才名副其实；
    代价只落在被判不足的那部分查询上。

    Args:
        limit: 证据展开的文档份数。

    Returns:
        该份数对应的 token 预算。
    """
    return int(
        round(PACK_BUDGET_TOKENS * max(limit, PACK_BUDGET_BASE_DOCS) / PACK_BUDGET_BASE_DOCS)
    )


def _ordered_cids_for_doc(all_cids: list[str], hit_cids: set[str]) -> list[str]:
    """同一文档内的块排序：命中块 → 相邻块 → 其他块，每类内部按文档位置升序。

    命中块（Stage 1 score > 0）优先，其次是与命中块物理相邻（±1）的块（提供上下文），
    最后是文档内其余块。若文档无命中块则退化为原始位置顺序（与改动前行为一致）。

    Args:
        all_cids: 该文档所有 chunk_id，按 chunk_id 升序（即文档顺序）。
        hit_cids: 本次召回中 score > 0 且属于该文档的 chunk_id 集合。

    Returns:
        重排后的 chunk_id 列表，长度与 all_cids 相同。
    """
    if not hit_cids:
        return list(all_cids)

    n = len(all_cids)
    pos = {cid: i for i, cid in enumerate(all_cids)}

    hit_pos = {pos[cid] for cid in hit_cids if cid in pos}

    adj_pos: set[int] = set()
    for i in hit_pos:
        if i > 0:
            adj_pos.add(i - 1)
        if i < n - 1:
            adj_pos.add(i + 1)
    adj_pos -= hit_pos

    other_pos = set(range(n)) - hit_pos - adj_pos

    return (
        [all_cids[i] for i in sorted(hit_pos)]
        + [all_cids[i] for i in sorted(adj_pos)]
        + [all_cids[i] for i in sorted(other_pos)]
    )


def _group_by_docs(
    pack: EvidencePack,
    limit: int,
    *,
    budget: int | None = None,
    per_doc_cap: int | None = None,
    store: CorpusStore,
) -> EvidencePack:
    """把 Stage 1 的 top-k 证据展开成「文档分组证据包」。

    **块内排序**：命中块（score > 0）→ 相邻块（±1 位置）→ 其他块；
    每类内部按文档位置升序。若文档无命中块则退化为位置顺序。

    **装包策略**：先给每份文档保底一个最早候选块，再在单文档上限内填块。
    保底块防止硬预算把后续文档整份挤掉；单文档上限防止高分文档吃光预算。
    任何块都不得让 `used + cost > budget`，`stats.pack_tokens` 不会超过 budget。

    **`hit_by` 必须区分两种来源**：Stage 1 命中的块保留原召回路由（`semantic` /
    `keyword`），只有为补齐文档而展开的块才标 `grouped`。早期实现把全部块统一标成
    `grouped`，导致 `assess._signals` 的 `semantic_hit` 恒为 0——产品链路上
    「零参数判据」从「永不触发」翻转成「每题都触发」，改写被无条件执行。
    「命中路由」与「块从哪来」是两个维度，不能合并成一个字段。

    Args:
        pack: Stage 1 的 EvidencePack。
        limit: 直接召回文档份数；补充通知声明的主规程作为额外溯源文档补齐。
        budget: 证据包 token 预算；None 时按 `_budget_for(limit)` 随份数缩放。
        per_doc_cap: 单文档 token 上限；None 时取 `PER_DOC_CAP_TOKENS`。保底块优先于上限。
        store: 提供文档元数据与证据投影的语料存储。

    Returns:
        字段契约与原 pack 一致，额外带 `query.group_docs` 与 `stats.grouped_docs`。
    """
    if limit <= 0 or pack.get("query_status") != "ok" or not pack.get("evidence"):
        return pack
    if budget is None:
        budget = _budget_for(limit)
    if per_doc_cap is None:
        per_doc_cap = PER_DOC_CAP_TOKENS

    candidate_docs = list(dict.fromkeys(e["doc_id"] for e in pack["evidence"]))
    docs = _with_referenced_primaries(candidate_docs[:limit], pack["evidence"], store=store)
    meta = store.metadata()
    by_doc: dict[str, list[str]] = {}
    for cid, row in meta.items():
        by_doc.setdefault(row["doc_id"], []).append(cid)
    for v in by_doc.values():
        v.sort()

    stage_scores = {e["chunk_id"]: e["score"] for e in pack["evidence"]}
    stage_routes = {e["chunk_id"]: list(e.get("hit_by") or []) for e in pack["evidence"]}

    ordered_by_doc: dict[str, list[str]] = {}
    items_by_doc: dict[str, list[EvidenceSeed]] = {}
    doc_used: dict[str, int] = {}
    for d in docs:
        all_cids = by_doc.get(d, [])
        hit_cids = {e["chunk_id"] for e in pack["evidence"] if e["doc_id"] == d and e["score"] > 0}
        ordered_by_doc[d] = _ordered_cids_for_doc(all_cids, hit_cids)
        items_by_doc[d] = []
        doc_used[d] = 0

    used = 0
    floor_docs = 0
    for d in docs:
        ordered = ordered_by_doc[d]
        if not ordered:
            continue
        cid = ordered[0]
        cost = est_tokens(meta[cid]["text"])
        if used + cost > budget:
            continue
        items_by_doc[d].append(
            {
                "chunk_id": cid,
                "score": stage_scores.get(cid, 0.0),
                "hit_by": stage_routes.get(cid) or ["grouped"],
            }
        )
        used += cost
        doc_used[d] = cost
        floor_docs += 1

    for d in docs:
        for cid in ordered_by_doc[d][1:]:
            cost = est_tokens(meta[cid]["text"])
            if doc_used[d] + cost > per_doc_cap or used + cost > budget:
                continue
            items_by_doc[d].append(
                {
                    "chunk_id": cid,
                    "score": stage_scores.get(cid, 0.0),
                    "hit_by": stage_routes.get(cid) or ["grouped"],
                }
            )
            used += cost
            doc_used[d] += cost

    items = [it for d in docs for it in items_by_doc[d]]
    evidence: list[EvidenceItem] = [
        store.evidence_row(it, i) for i, it in enumerate(items, start=1)
    ]
    out: EvidencePack = {**pack}
    out["query"] = {**pack["query"], "group_docs": limit}
    out["evidence"] = evidence
    out["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    out["stats"] = {
        **pack["stats"],
        "n_evidence": len(evidence),
        "grouped_docs": docs,
        "docs_with_floor": floor_docs,
        "pack_tokens": used,
        "budget_tokens": budget,
        "per_doc_cap": per_doc_cap,
        "top_score": max((e["score"] for e in evidence), default=None),
    }
    return out
