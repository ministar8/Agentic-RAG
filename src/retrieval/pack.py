"""候选降权、截断与证据装包（纯 CPU 同步阶段）。

包含四个核心步骤：
- `downweight`: 对近重复组内的块按系数降权并确定性重排（只降不删）；
- `_select_top_k`: 截取前 `top_k` 条候选，可选单文档块数配额；
- `pack`: 按单包 token 预算整块装包；
- `_group_by_docs`: 将 Stage 1 命中结果按文档分组展开为结构化证据包。
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from src.retrieval.contracts import EvidenceItem, EvidencePack, EvidenceSeed, FusedCandidate
from src.retrieval.corpus import CorpusStore, det_sort, est_tokens

# 单包默认 token 预算（也作为分组预算线性缩放的基准值）。
PACK_BUDGET_TOKENS = 3000

# 近重复块降权系数：`dup_group` 非空的块执行 score * (1 - DOWNWEIGHT_LAM)。
DOWNWEIGHT_LAM = 0.7

# 文档分组展开的默认文档份数。
GROUP_DOC_LIMIT = 4

# 分组预算的基准文档份数（与默认份数解耦：2 份对应 PACK_BUDGET_TOKENS，4 份对应 6000）。
PACK_BUDGET_BASE_DOCS = 2

# 分组展开时的单文档 token 上限，避免单份高分文档耗尽总预算。
PER_DOC_CAP_TOKENS = 1500

# 从补充通知正文中提取其声明补充的主规程编号（如「仅补充 A02」）。
_SUPPLEMENT_PRIMARY_RE = re.compile(r"(?:只|仅)补充\s*(A\d{2,3})")

# 触发补入全局版本管理通告的时间意图集合（版本冲突辨析 / 历史规则衔接）。
_VERSION_META_TIME_MODES = frozenset({"version_conflict", "historical"})


def _with_referenced_primaries(docs: list[str], *, store: CorpusStore) -> list[str]:
    """当补充通知入选时，将其全篇正文声明的主规程 `doc_id` 紧随其后补入文档列表。

    遍历入选补充通知在语料中的全部块（而非仅 Stage 1 命中的单块），避免命中非首块
    细则时漏掉开篇的主规程声明。

    Args:
        docs: Stage 1 选出的文档 ID 列表。
        store: 已预热的语料存储，用于扫描补充通知全篇并校验主规程是否存在。

    Returns:
        去重并补入关联主规程后的文档 ID 列表（保持原有相对顺序）。
    """
    meta = store.metadata()
    target_docs = set(docs)
    available: set[str] = set()
    rows_by_doc: dict[str, list[tuple[str, str, str]]] = {}
    for cid, row in meta.items():
        doc_id = row["doc_id"]
        available.add(doc_id)
        if doc_id in target_docs:
            rows_by_doc.setdefault(doc_id, []).append((cid, row["doc_title"], row["text"]))

    referenced: dict[str, list[str]] = {}
    for doc_id in docs:
        if doc_id in referenced:
            continue
        doc_rows = rows_by_doc.get(doc_id)
        if not doc_rows:
            continue
        doc_rows.sort(key=lambda item: item[0])
        if not any("补充通知" in title for _, title, _ in doc_rows):
            continue
        primaries: list[str] = []
        for _, _, text in doc_rows:
            for match in _SUPPLEMENT_PRIMARY_RE.finditer(text):
                primary = match.group(1)
                if primary != doc_id and primary in available and primary not in primaries:
                    primaries.append(primary)
        if primaries:
            referenced[doc_id] = primaries

    out: list[str] = []
    for doc_id in docs:
        if doc_id not in out:
            out.append(doc_id)
        for primary in referenced.get(doc_id, []):
            if primary not in out:
                out.append(primary)
    return out


def _with_family_siblings(
    docs: list[str],
    *,
    filters_applied: Mapping[str, str],
    store: CorpusStore,
) -> list[str]:
    """当命中版本族（`family` 非空）文档时，紧随其后补入同族兄弟文档。

    严格遵守本轮查询的 `filters_applied`：
    - 若已施加 `status` 过滤（如 `current` 时的 `status="现行有效"`），仅补入满足同一
      `status` 的现行兄弟文档，绝不将 `已废止` 旧版本混入现行制度查询；
    - 若未施加 `status` 过滤（如 `historical` / `version_conflict`），补入同族全部版本
      （含 `已废止` 历史版本），支撑跨版本对照回答。

    Args:
        docs: Stage 1 选出（含补充通知主规程）的文档 ID 列表。
        filters_applied: 本轮检索实际生效的元数据过滤条件。
        store: 已预热的语料存储，提供各文档的 `family` 与 `status`。

    Returns:
        去重并补入同族兄弟文档后的文档 ID 列表（保持原有相对顺序，同族兄弟按 `doc_id` 升序）。
    """
    meta = store.metadata()
    doc_family: dict[str, str] = {}
    doc_status: dict[str, str] = {}
    family_members: dict[str, list[str]] = {}
    for row in meta.values():
        doc_id = row["doc_id"]
        doc_status.setdefault(doc_id, str(row.get("status") or ""))
        fam = str(row.get("family") or "").strip()
        if fam:
            doc_family[doc_id] = fam
            members = family_members.setdefault(fam, [])
            if doc_id not in members:
                members.append(doc_id)
    for members in family_members.values():
        members.sort()

    required_status = (filters_applied.get("status") or "").strip()
    out: list[str] = []
    for doc_id in docs:
        if doc_id not in out:
            out.append(doc_id)
        doc_fam = doc_family.get(doc_id)
        if not doc_fam:
            continue
        for sibling in family_members.get(doc_fam, ()):
            if required_status and doc_status.get(sibling) != required_status:
                continue
            if sibling not in out:
                out.append(sibling)
    return out


def _with_version_meta_notices(
    docs: list[str],
    *,
    time_mode: str,
    store: CorpusStore,
) -> list[str]:
    """当查询涉及版本冲突或历史规则衔接时，在文档列表末尾补入现行全局版本管理通告。

    通过语料元数据动态发现（`status == "现行有效"` 且 `doc_title` 同时含 `"版本"` 与
    `"通告"`），不硬编码文档编号；追加在列表末尾，避免抢占 Stage 1 核心命中文档的
    展开优先级与第二轮预算配额。

    Args:
        docs: 已展开（含补充通知主规程与同族兄弟）的文档 ID 列表。
        time_mode: 查询归一化产出的时间意图（`current` / `historical` / `version_conflict`）。
        store: 已预热的语料存储，提供各文档的 `doc_title` 与 `status`。

    Returns:
        去重并按需在末尾补入全局版本管理通告后的文档 ID 列表。
    """
    if time_mode not in _VERSION_META_TIME_MODES:
        return list(docs)
    meta = store.metadata()
    notices = sorted(
        {
            row["doc_id"]
            for row in meta.values()
            if str(row.get("status") or "") == "现行有效"
            and "版本" in str(row.get("doc_title") or "")
            and "通告" in str(row.get("doc_title") or "")
        }
    )
    out = list(docs)
    for notice_id in notices:
        if notice_id not in out:
            out.append(notice_id)
    return out


def downweight(
    items: list[FusedCandidate], lam: float = DOWNWEIGHT_LAM, *, store: CorpusStore
) -> list[FusedCandidate]:
    """对 `dup_group` 非空的近重复候选按 `1 - lam` 降权并确定性重排。

    仅降权不删除，且返回新列表，不原地修改入参中的缓存字典。

    Args:
        items: 待降权的融合或重排候选列表。
        lam: 降权系数；`<= 0` 时跳过降权，仅执行确定性排序。
        store: 提供块元数据（`dup_group`）的已预热语料存储。

    Returns:
        降权并按 `(-score, chunk_id)` 排序后的新候选列表。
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
    """按排序结果取前 `top_k` 条；可选单文档块数配额，不足时用被跳过的块按原序补齐。

    Args:
        ranked: 已按分数降序排列的候选列表。
        top_k: 目标截取条数上限。
        max_per_doc: 单文档最多入选块数；None 或 `<= 0` 表示不限制。

    Returns:
        截取后的候选列表（长度不超过 `top_k`）。
    """
    if top_k <= 0:
        return []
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
    """按 token 预算整块装包，不切分块；首块即使超出预算也予以保留。

    Args:
        ranked: 已截取并排序的候选列表。
        budget: 证据包总 token 预算上限。
        store: 提供块正文用于 token 估算的已预热语料存储。

    Returns:
        装入预算内的候选子列表（保持输入顺序）。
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
    """按文档份数线性缩放分组证据包的 token 预算。

    以 `PACK_BUDGET_BASE_DOCS` 为缩放基准（下限不低于基准值），保证文档数增加时
    每份文档仍有空间装入命中块及其相邻上下文块。

    Args:
        limit: 证据展开的文档份数。

    Returns:
        该份数对应的总 token 预算。
    """
    return int(
        round(PACK_BUDGET_TOKENS * max(limit, PACK_BUDGET_BASE_DOCS) / PACK_BUDGET_BASE_DOCS)
    )


def _ordered_cids_for_doc(
    all_cids: list[str], hit_cids: set[str], *, include_other: bool = True
) -> list[str]:
    """计算单份文档内块的装包优先级：命中块 -> 相邻块（±1） -> 其余块。

    各类内部按文档原始顺序升序排列；`include_other=False` 时仅保留命中块及前后相邻块
    （无命中块的关联/同族文档仅取前 2 块），用于 Agent 在线检索降噪。
    """
    if not hit_cids:
        return list(all_cids) if include_other else list(all_cids[:2])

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

    selected = [all_cids[i] for i in sorted(hit_pos)] + [all_cids[i] for i in sorted(adj_pos)]
    if not include_other:
        return selected

    other_pos = set(range(n)) - hit_pos - adj_pos
    return selected + [all_cids[i] for i in sorted(other_pos)]


def _group_by_docs(
    pack: EvidencePack,
    limit: int,
    *,
    budget: int | None = None,
    per_doc_cap: int | None = None,
    expand_family: bool = True,
    expand_version_meta: bool = True,
    include_other_chunks: bool = True,
    store: CorpusStore,
) -> EvidencePack:
    """将 Stage 1 证据按文档分组展开，生成受总预算与单文档上限约束的证据包。

    装包分为两轮：先为每份文档保底装入首个高优先级块，再在 `per_doc_cap` 与
    总 `budget` 硬上限内填充其余块。Stage 1 命中块保留原召回路由（`semantic` /
    `keyword`），仅展开补齐的块标记为 `grouped`，以保证下游路由信号准确。

    Args:
        pack: Stage 1 产出的 `EvidencePack`。
        limit: 直接展开的文档份数上限（`<= 0` 时原样返回）；补充通知关联主规程与同族兄弟会额外补齐。
        budget: 总 token 预算硬上限；None 时按 `_budget_for(limit)` 计算。
        per_doc_cap: 单文档 token 上限；None 时取 `PER_DOC_CAP_TOKENS`（保底块不受此限）。
        expand_family: True 时对命中版本族的文档按 `filters_applied` 补入同族兄弟文档。
        expand_version_meta: True 时对 `version_conflict` / `historical` 查询在末尾补入
            现行全局版本管理通告。
        include_other_chunks: True 展开文档其余块（默认）；False 仅保留命中块与相邻块（±1）。
        store: 提供文档元数据与证据投影的已预热语料存储。

    Returns:
        结构与原证据包兼容的新 `EvidencePack`，附带 `query.group_docs` 及分组统计字段。
    """
    if limit <= 0 or pack.get("query_status") != "ok" or not pack.get("evidence"):
        return pack
    if budget is None:
        budget = _budget_for(limit)
    if per_doc_cap is None:
        per_doc_cap = PER_DOC_CAP_TOKENS

    # 1. 选取待展开文档（含补充通知关联主规程与版本族兄弟文档），并按文档聚合块序
    candidate_docs = list(dict.fromkeys(e["doc_id"] for e in pack["evidence"]))
    docs = _with_referenced_primaries(candidate_docs[:limit], store=store)
    if expand_family:
        docs = _with_family_siblings(
            docs,
            filters_applied=pack["query"].get("filters_applied") or {},
            store=store,
        )
    if expand_version_meta:
        clues = pack["query"].get("clues") or {}
        docs = _with_version_meta_notices(
            docs,
            time_mode=str(clues.get("time_mode") or ""),
            store=store,
        )
    meta = store.metadata()
    by_doc: dict[str, list[str]] = {}
    doc_titles: dict[str, str] = {}
    for cid, row in meta.items():
        did = row["doc_id"]
        by_doc.setdefault(did, []).append(cid)
        doc_titles.setdefault(did, str(row.get("doc_title") or ""))
    for v in by_doc.values():
        v.sort()

    expanded_set = set(docs)
    other_candidates = [
        f"{did}《{doc_titles[did]}》" if doc_titles.get(did) else did
        for did in candidate_docs
        if did not in expanded_set
    ][:4]

    stage_scores = {e["chunk_id"]: e["score"] for e in pack["evidence"]}
    stage_routes = {e["chunk_id"]: list(e.get("hit_by") or []) for e in pack["evidence"]}

    ordered_by_doc: dict[str, list[str]] = {}
    items_by_doc: dict[str, list[EvidenceSeed]] = {}
    doc_used: dict[str, int] = {}
    for d in docs:
        all_cids = by_doc.get(d, [])
        hit_cids = {
            e["chunk_id"]
            for e in pack["evidence"]
            if e["doc_id"] == d and e.get("hit_by") != ["grouped"]
        }
        ordered_by_doc[d] = _ordered_cids_for_doc(
            all_cids, hit_cids, include_other=include_other_chunks
        )
        items_by_doc[d] = []
        doc_used[d] = 0

    # 2. 第一轮（保底）：每份文档先尝试装入优先级最高的 1 块，防止后续文档被整份挤掉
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

    # 3. 第二轮（补齐）：在单文档上限与总预算内依次装入文档其余块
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

    # 4. 投影为对外证据行并回填分组统计字段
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
    if other_candidates:
        out["stats"]["other_candidate_docs"] = other_candidates
    return out
