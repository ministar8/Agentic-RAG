"""在线检索链六步：归一 → 双路召回 → RRF 融合 → 混合重排 → 模板降权 → 打包。

对上层只暴露 `retrieve(query) -> EvidencePack`（dict）。包的 `query_status`
为 `ok` / `empty_query`（归一后无检索价值，返回空包不检索），与
`evidence[].status`（文档效力）分属两个层级。
零框架依赖（R20）：只 import infra/（不含 infra.llm / checkpointer）、
qdrant-client、numpy、标准库。

分档（每档只多开一个开关，R02）：
    1 归一 + 语义路 + 打包
    2 + 关键词路 + RRF 融合
    3 + 混合重排
    4 + 条件化版本过滤（仅查询问现行时，D25）
    产品配置 = 档 4 + 模板降权（U05）

**关于「增强 / 查询改写」**：早期设计把它列为链内第 ② 步（tier 5），现该档位
保留为 `NotImplementedError` 的设计位，**永不执行**。改写已上移到编排层
（`workflow/nodes/rewrite.py`，由 assess 判定后触发），因为「是否重试」属于
图的决策而非检索策略。故实际执行的六步不含增强、含降权。

确定性排序（硬性）：所有排序按 (-score, chunk_id)，并列不依赖输入顺序。
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
from qdrant_client import models

from src.infra import vectorstore as vs
from src.infra.embeddings import embed_query
from src.infra.reranker import rerank_scores
from src.retrieval.bm25 import BM25Index
from src.retrieval.decompose import merge_evidence, split_intents
from src.retrieval.normalize import has_content, normalize

RECALL_K = 20  # 每路召回条数；放宽实测为负，见 recall_pool_scan.md
RRF_K = 60  # RRF 常数
# 不要放大：50/50 实测产品 −1.77pp，见 recall_pool_scan.md。
RERANK_POOL = 20
PACK_BUDGET_TOKENS = 3000  # 证据包 token 预算

# U05 模板/近重复降权：dup_group 非空的块 score × (1−λ)。
# 系数由 450 题扫描定（λ 0.6–0.8 平台取中值 0.7）；只降权不删除（D25）。
# is_template 是 dup_group 的真子集，故只用 dup_group 一个标记。
DOWNWEIGHT_LAM = 0.7

# 重排分数混合（U02 定稿）：score = α·重排分 + (1−α)·融合分（池内 min-max 归一）。
# 实测：纯重排接管排序 −0.4pp、加相对阈值 −3.9pp（正确块被砍，档 3 的元凶）；
# 混合优于纯融合。设计当时档2→3 +1.32pp、叠加降权 0.7867→0.8056；
# 当前报告（H1 确定性修复后）档2→3 +0.91pp、降权 0.8003→0.8067。
# 数字随重排服务端抖动与排序口径变化，**以 data/eval/reports/retrieval_eval.md 为准**。
RERANK_BLEND_ALPHA = 0.6

# 产品入口使用的档位。提为常量供编排层写进 meta.retrieval_tier，
# 使「这个答案用的哪档检索」可追溯，避免两处各写一个 4 而漂移。
PRODUCT_TIER = 4

# 全局块排序会被 63% 模板段挤占；M=2 由 100 题离线标定，见 grouped_evidence_design.md。
GROUP_DOC_LIMIT = 2

TIER_FEATURES = {
    1: {"use_keyword": False, "use_rerank": False, "use_version_filter": False},
    2: {"use_keyword": True, "use_rerank": False, "use_version_filter": False},
    3: {"use_keyword": True, "use_rerank": True, "use_version_filter": False},
    4: {"use_keyword": True, "use_rerank": True, "use_version_filter": True},
}

_corpus_cache: list[dict] | None = None
_bm25_cache: BM25Index | None = None
_by_id_cache: dict[str, dict] | None = None


def _corpus() -> list[dict]:
    """运行时语料：从 Qdrant 全量扫描，按 chunk_id 升序。不读 chunks.jsonl。"""
    global _corpus_cache
    if _corpus_cache is None:
        _corpus_cache = vs.scan_points()
    return _corpus_cache


def _by_id() -> dict[str, dict]:
    global _by_id_cache
    if _by_id_cache is None:
        _by_id_cache = {r["chunk_id"]: r for r in _corpus()}
    return _by_id_cache


def _bm25() -> BM25Index:
    global _bm25_cache
    if _bm25_cache is None:
        _bm25_cache = BM25Index([(r["chunk_id"], r["text"]) for r in _corpus()])
    return _bm25_cache


def warmup() -> dict:
    """预热：提前完成语料扫描、BM25 建索引与元数据回查表。

    首次查询的冷启动成本实测约 290 ms（scan_points 201 + BM25 90），
    服务启动时调一次，别让第一个用户承担。返回规模，便于写进启动日志。
    """
    t0 = time.perf_counter()
    n = len(_corpus())
    _bm25()
    _by_id()
    return {"n_chunks": n, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def reset_caches() -> None:
    """丢弃进程内语料缓存（语料 / BM25 / 元数据表）。

    重建集合、跑测试、切换数据集后必须调用，否则 BM25 与元数据永久陈旧——
    这三个缓存没有失效机制。集合名 `C.QDRANT_COLLECTION` 在导入时固定，
    换集合名需要重启进程（或另起 `vs.reset_client()` + 重设 config）。
    """
    global _corpus_cache, _bm25_cache, _by_id_cache
    _corpus_cache = None
    _bm25_cache = None
    _by_id_cache = None


def est_tokens(text: str) -> int:
    """粗估 token 数：CJK 字符 ≈1 token，ASCII ≈4 字符 1 token。"""
    cjk = sum(1 for ch in text if ord(ch) > 0x2E80)
    ascii_chars = len(text) - cjk
    return cjk + math.ceil(ascii_chars / 4) if text else 0


def _evidence_row(item: dict, rank: int, meta: dict | None = None) -> dict:
    """把候选条目投影成对外 evidence 行。

    chunk_id 与 page_start 不可省：引用 [n] 只映射到数组下标，缺了就无法定位块。
    """
    rows = meta if meta is not None else _by_id()
    row = rows[item["chunk_id"]]
    return {
        "content": row["text"],
        "chunk_id": item["chunk_id"],
        "doc_id": row["doc_id"],
        "doc_title": row["doc_title"],
        "version": row["version"],
        "status": row["status"],
        "section": row["section"],
        "page_start": row.get("page_start"),
        "score": item["score"],
        "rank": rank,
        "hit_by": item.get("hit_by", [item.get("route", "semantic")]),
    }


def _det_sort(items: list[dict], score_key: str = "score") -> list[dict]:
    """确定性排序：(-score, chunk_id)。所有阶段共用这一处。"""
    return sorted(items, key=lambda x: (-x[score_key], x["chunk_id"]))


# ───────────────────────── 各阶段 ─────────────────────────


def recall_semantic(
    query_vec: np.ndarray,
    *,
    top_k: int,
    exact: bool,
    query_filter: models.Filter | None = None,
) -> list[dict]:
    """语义路召回：向量检索 top_k 条，每条标注 route=semantic。"""
    raw = vs.search(vs.get_client(), query_vec, exact=exact, top_k=top_k, query_filter=query_filter)
    return [
        {
            "chunk_id": h["chunk_id"],
            "doc_id": h["doc_id"],
            "score": h["score"],
            "rank": h["rank"],
            "route": "semantic",
        }
        for h in raw
    ]


def recall_keyword(norm: dict, *, top_k: int, filters: dict | None = None) -> list[dict]:
    """关键词路召回：BM25 检索归一文本（含扩展词），可按元数据等值过滤。"""
    q = norm["normalized"]
    if norm["expanded_terms"]:
        q = q + " " + " ".join(norm["expanded_terms"])
    hits = _bm25().search(q, top_k=top_k)
    out = []
    meta = _by_id()
    for h in hits:
        row = meta[h["chunk_id"]]
        if filters and any(row.get(k) != v for k, v in filters.items()):
            continue
        out.append(
            {
                "chunk_id": h["chunk_id"],
                "doc_id": row["doc_id"],
                "score": h["score"],
                "rank": h["rank"],
                "route": "keyword",
            }
        )
    return out


def fuse(routes: dict[str, list[dict]], *, rrf_k: int = RRF_K) -> list[dict]:
    """未加权的普通 RRF：score = Σ 1/(k + rank)。rank 用各路内部名次。

    rank 必须存在——缺失会让 RRF 退化成「命中路数投票」（踩过的坑）。
    `route_best` 记录各路原始分，是加权 RRF（升级路径）的预留位，当前无消费方。
    """
    acc: dict[str, dict] = {}
    for route, hits in routes.items():
        for h in hits:
            item = acc.setdefault(
                h["chunk_id"],
                {
                    "chunk_id": h["chunk_id"],
                    "doc_id": h["doc_id"],
                    "score": 0.0,
                    "hit_by": [],
                    "route_best": {},
                },
            )
            item["score"] += 1.0 / (rrf_k + h["rank"])
            if route not in item["hit_by"]:
                item["hit_by"].append(route)
            item["route_best"][route] = h["score"]
    return _det_sort(list(acc.values()))


def rerank_stage(
    query: str,
    fused: list[dict],
    *,
    pool: int | None = None,
    rel_threshold: float = 0.0,
    blend_alpha: float = RERANK_BLEND_ALPHA,
) -> list[dict]:
    """cross-encoder 重排：**分数混合**，不做排序接管（U02 定稿）。

    score = blend_alpha·重排分 + (1−blend_alpha)·融合分（池内 min-max 归一）。
    实测依据：纯重排接管 −0.4pp、相对阈值 −3.9pp（正确块被砍）、混合优于纯融合
    （具体 pp 见模块头 RERANK_BLEND_ALPHA 注释与评测报告）。
    rel_threshold 默认 0（关闭）；传 0.2 可复现旧配置（实测 −3.9pp，勿在生产开启）。
    query 用**原文**而非归一文本：A/B 实测归一后 −0.11pp（噪声内），故保持现状。
    不改入参（fused 元素可能是缓存共享的）。
    """
    pool_items = [dict(x) for x in fused[: RERANK_POOL if pool is None else pool]]
    if not pool_items:
        return []
    meta = _by_id()
    texts = [meta[c["chunk_id"]]["text"] for c in pool_items]
    rr = rerank_scores(query, texts)
    rf = [it["score"] for it in pool_items]

    def minmax(vals: list[float]) -> list[float]:
        lo, hi = min(vals), max(vals)
        span = hi - lo
        return [(v - lo) / span if span > 0 else 0.0 for v in vals]

    rr_n, rf_n = minmax(rr), minmax(rf)
    for it, r, f, rn, fn in zip(pool_items, rr, rf, rr_n, rf_n):
        it["rerank_score"] = float(r)
        it["rrf_score"] = float(f)
        it["score"] = float(blend_alpha * rn + (1 - blend_alpha) * fn)
    ranked = _det_sort(pool_items)
    if rel_threshold > 0 and ranked and ranked[0]["score"] > 0:
        top_score = ranked[0]["score"]
        keep = [x for x in ranked if x["score"] >= rel_threshold * top_score]
        return keep or ranked[:1]
    return ranked


def downweight(items: list[dict], lam: float = DOWNWEIGHT_LAM) -> list[dict]:
    """U05 模板/近重复降权：dup_group 非空的块 score × (1−lam)，再确定性重排。

    只降权、不删除（D25：一刀切过滤/去重实测有害）。返回新列表不改入参
    （入参可能是缓存共享的 dict）。
    """
    if lam <= 0 or not items:
        return _det_sort(items)
    meta = _by_id()
    out = []
    for it in items:
        it2 = dict(it)
        if meta[it2["chunk_id"]].get("dup_group"):
            it2["score"] = it2["score"] * (1 - lam)
        out.append(it2)
    return _det_sort(out)


def pack(ranked: list[dict], *, budget: int = PACK_BUDGET_TOKENS) -> list[dict]:
    """按 token 预算整块装包：装得下就装整块，不切半块；首块超预算也保留。

    入参已由调用方按 top_k 截断，所以证据条数上限是 top_k；预算不足或某块
    超预算被跳过时，实际条数会少于 top_k（本语料单块最大 583 token，
    top_k=5 时预算恒不生效，条数必为 5）。
    """
    meta = _by_id()
    out: list[dict] = []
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


# ───────────────────────── 编排入口 ─────────────────────────


def _skeleton(norm: dict, *, tier: int, filters_applied: dict) -> dict:
    """证据包的公共骨架：空查询与正常查询共用同一份字段，避免两条路径漂移。

    `query_status` 是**包级**状态（`ok` / `empty_query`），与 `evidence[].status`
    （文档效力：现行有效 / 已废止）分属两个层级，不要混用。
    """
    return {
        "query": {
            "raw": norm["raw"],
            "normalized": norm["normalized"],
            "clues": norm["clues"],
            "filters_applied": filters_applied,
        },
        "query_status": "ok",
        "evidence": [],
        "sources": [],
        "stats": {
            "tier": tier,
            "n_candidates": 0,
            "n_evidence": 0,
            "top_score": None,
            "elapsed_ms": 0.0,
        },
    }


def run_chain(
    query: str,
    *,
    tier: int = 1,
    top_k: int = 5,
    exact: bool = True,
    measure: bool = False,
    cache: dict | None = None,
    downweight_lam: float = 0.0,
) -> dict:
    """跑一遍检索链，返回 EvidencePack（dict）。measure=True 附 trace 与全量候选。

    top_k 是证据包条数上限（evidence 条数 ≤ top_k），与评测口径 trace.top5 一致。
    归一后无检索价值时提前返回空包（query_status="empty_query"），
    空查询不 embed、不召回，也不抛异常——空问题属于用户输入，不是程序错误。
    downweight_lam > 0 时在最终排序上启用 U05 模板降权（档实验默认关，
    产品入口 retrieve() 默认 DOWNWEIGHT_LAM）。
    """
    if tier == 5:
        raise NotImplementedError("tier 5（查询改写）依赖生成侧 LLM，待生成侧就绪后实现")
    if tier not in TIER_FEATURES:
        raise ValueError(f"tier 必须是 1–4（5 未实现），得到 {tier}")
    if top_k < 1:
        raise ValueError(f"top_k 必须 ≥ 1，得到 {top_k}")
    feat = TIER_FEATURES[tier]
    cache = cache if cache is not None else {}
    t0 = time.perf_counter()

    # ① 归一
    norms = cache.setdefault("norm", {})
    if query not in norms:
        norms[query] = normalize(query)
    norm = norms[query]

    # ①.5 空查询护栏：归一后已无检索价值（空 / 纯标点 / 只剩填充词）时，
    # 直接返回空证据包，不 embed、不召回、不重排。空问题不是程序错误
    # （用户可能只发了「请问一下」），所以不抛异常，用 query_status 让上层
    # （workflow 的 assess 节点）路由到「请补充问题」，而不是拿无关证据硬答。
    if not has_content(norm["normalized"]):
        result = _skeleton(norm, tier=tier, filters_applied={})
        result["query_status"] = "empty_query"
        result["stats"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if measure:
            result["trace"] = {
                "recall_semantic": [],
                "recall_keyword": [],
                "fusion": [],
                "rerank": [],
                "pack": [],
                "top5": [],
            }
        return result

    # 设计位：增强（tier 5，永不执行）。改写已上移到 workflow/nodes/rewrite.py，
    # 由 assess 判定后触发——「是否重试」是图的决策，不是检索策略。
    query_vec = cache.get("vec", {}).get(norm["normalized"])
    if query_vec is None:
        query_vec = embed_query(norm["normalized"])
        cache.setdefault("vec", {})[norm["normalized"]] = query_vec

    # ② 双路召回
    vfilter = None
    filters_applied = {}
    if feat["use_version_filter"] and norm["filters"]:
        vfilter = vs.build_filter(**norm["filters"])
        filters_applied = dict(norm["filters"])
    sem_key = (norm["normalized"], exact, tuple(sorted(filters_applied.items())))
    sem = cache.get("sem", {}).get(sem_key)
    if sem is None:
        sem = recall_semantic(query_vec, top_k=RECALL_K, exact=exact, query_filter=vfilter)
        cache.setdefault("sem", {})[sem_key] = sem
    routes = {"semantic": sem}
    kw = []
    if feat["use_keyword"]:
        # 过滤条件必须进 key：recall_keyword() 会消费 filters_applied，
        # 漏掉它会让「先跑不过滤的档、再跑过滤的档」复用未过滤的候选
        # （实测 tier 2 → tier 4 共用 cache 时旧版块混入关键词路）。
        kw_key = (
            norm["normalized"],
            tuple(norm["expanded_terms"]),
            tuple(sorted(filters_applied.items())),
        )
        kw = cache.get("kw", {}).get(kw_key)
        if kw is None:
            kw = recall_keyword(norm, top_k=RECALL_K, filters=filters_applied or None)
            cache.setdefault("kw", {})[kw_key] = kw
        routes["keyword"] = kw

    # ③ RRF 融合（单路时 RRF 与原序一致）
    fused = fuse(routes)

    # ④ 混合重排
    if feat["use_rerank"]:
        rk_key = (query, tuple(x["chunk_id"] for x in fused[:RERANK_POOL]))
        final = cache.get("rerank", {}).get(rk_key)
        if final is None:
            final = rerank_stage(query, fused)
            cache.setdefault("rerank", {})[rk_key] = final
    else:
        final = fused

    # ⑤ U05 模板/近重复降权（只降权不删除）
    if downweight_lam > 0:
        final = downweight(final, downweight_lam)

    # ⑥ 打包：先按 top_k 截断（条数硬上限），再按预算整块装包。
    # 与评测口径严格对齐——评测测的是 trace.top5（= final[:top_k]），
    # 证据包条数不得超过 top_k，否则线上给模型的输入比指标口径多。
    packed = pack(final[:top_k])

    meta = _by_id()

    pack_sorted = _det_sort(packed, "score") if packed else []
    evidence = [_evidence_row(it, i, meta) for i, it in enumerate(pack_sorted, start=1)]
    result = _skeleton(norm, tier=tier, filters_applied=filters_applied)
    result["evidence"] = evidence
    result["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    result["stats"].update(
        {
            "n_candidates": len(final),
            "n_evidence": len(evidence),
            "top_score": evidence[0]["score"] if evidence else None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    )
    if measure:

        def snap(items: list[dict]) -> list[dict]:
            return [
                {"chunk_id": x["chunk_id"], "doc_id": x["doc_id"], "score": x["score"], "rank": i}
                for i, x in enumerate(_det_sort(items), start=1)
            ]

        result["trace"] = {
            "recall_semantic": snap(sem),
            "recall_keyword": snap(kw),
            "fusion": snap(fused),
            "rerank": snap(final) if feat["use_rerank"] else snap(fused),
            "pack": [x["chunk_id"] for x in _det_sort(packed)],
            "top5": [x["chunk_id"] for x in _det_sort(final)[:top_k]],
        }
    return result


def _budget_for(limit: int) -> int:
    """分组证据包的 token 预算，随文档份数线性缩放。

    M=2 → 3000（与 `PACK_BUDGET_TOKENS` 一致，产品现状不变）；M=4 → 6000。

    **为什么不固定 3000**：`_group_by_docs` 对每份文档的首块无条件保留、
    其余块按预算裁剪。预算不放大时，第 3、4 份文档往往只剩首块，答案若在文档
    中部就被挡掉——扩覆盖会**自我抵消**，判据判了「不足」、图也扩了，证据却没有
    实质变化（实测某题 M=4 只拿到 3664 tokens，而离线标定的 M=4 平均 5569）。
    预算与份数绑定后，干预才名副其实；代价只落在被判不足的那部分查询上。

    Args:
        limit: 证据展开的文档份数。

    Returns:
        该份数对应的 token 预算。
    """
    return int(round(PACK_BUDGET_TOKENS * max(limit, GROUP_DOC_LIMIT) / GROUP_DOC_LIMIT))


def _group_by_docs(pack: dict, limit: int, *, budget: int | None = None) -> dict:
    """把 Stage 1 的 top-k 证据展开成「文档分组证据包」。

    跨文档块排序必被模板段挤占，故此处不做；未参与打分的块记 0.0 而不编造
    相关度，每份文档首块无条件保留（与 `pack()` 同一语义）。

    **`hit_by` 必须区分两种来源**：Stage 1 命中的块保留原召回路由（`semantic` /
    `keyword`），只有为补齐文档而展开的块才标 `grouped`。早期实现把全部块统一标成
    `grouped`，导致 `assess._signals` 的 `semantic_hit` 恒为 0——产品链路上
    「零参数判据」从「永不触发」翻转成「每题都触发」，改写被无条件执行。
    「命中路由」与「块从哪来」是两个维度，不能合并成一个字段。

    Args:
        pack: Stage 1 的 EvidencePack。
        limit: 取前几份文档；≤0 时原样返回。
        budget: 证据包 token 预算；None 时按 `_budget_for(limit)` 随份数缩放。

    Returns:
        字段契约与原 pack 一致，额外带 `query.group_docs` 与 `stats.grouped_docs`。
    """
    if limit <= 0 or pack.get("query_status") != "ok" or not pack.get("evidence"):
        return pack
    if budget is None:
        budget = _budget_for(limit)

    docs = list(dict.fromkeys(e["doc_id"] for e in pack["evidence"]))[:limit]
    meta = _by_id()
    by_doc: dict[str, list[str]] = {}
    for cid, row in meta.items():
        by_doc.setdefault(row["doc_id"], []).append(cid)
    for v in by_doc.values():
        v.sort()

    stage_scores = {e["chunk_id"]: e["score"] for e in pack["evidence"]}
    stage_routes = {e["chunk_id"]: list(e.get("hit_by") or []) for e in pack["evidence"]}
    items: list[dict] = []
    used = 0
    for d in docs:
        for j, cid in enumerate(by_doc.get(d, [])):
            cost = est_tokens(meta[cid]["text"])
            if j > 0 and items and used + cost > budget:
                continue
            items.append(
                {
                    "chunk_id": cid,
                    "score": stage_scores.get(cid, 0.0),
                    "hit_by": stage_routes.get(cid) or ["grouped"],
                }
            )
            used += cost

    evidence = [_evidence_row(it, i, meta) for i, it in enumerate(items, start=1)]
    out = dict(pack)
    out["query"] = {**pack["query"], "group_docs": limit}
    out["evidence"] = evidence
    out["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    out["stats"] = {
        **pack["stats"],
        "n_evidence": len(evidence),
        "grouped_docs": docs,
        "pack_tokens": used,
        "top_score": max((e["score"] for e in evidence), default=None),
    }
    return out


def retrieve(
    query: str, *, top_k: int = 5, exact: bool = True, group_docs: int | None = None
) -> dict:
    """产品入口：tier 4 全链 + U05 降权 + 多意图分解 + 文档分组证据包。

    分组模式下 `top_k` 只约束 Stage 1 候选块数，最终 evidence 条数由 `group_docs`
    与 token 预算决定；`group_docs=0` 回到旧口径。450 题分档评测走 `run_chain`，
    不受本函数影响，基线仍可比。

    单/多意图两条路径都经过分组展开；一次调用仍是一个 EvidencePack、一次 attempt。
    """
    limit = GROUP_DOC_LIMIT if group_docs is None else group_docs
    subs = split_intents(query)
    if len(subs) == 1:
        out = run_chain(
            query,
            tier=PRODUCT_TIER,
            top_k=top_k,
            exact=exact,
            measure=False,
            downweight_lam=DOWNWEIGHT_LAM,
        )
        return _group_by_docs(out, limit)
    packs = [
        run_chain(
            s,
            tier=PRODUCT_TIER,
            top_k=top_k,
            exact=exact,
            measure=False,
            downweight_lam=DOWNWEIGHT_LAM,
        )
        for s in subs
    ]
    return _merge_packs(query, subs, packs, top_k, limit)


def _merge_packs(
    query: str, subs: list[str], packs: list[dict], top_k: int, group_limit: int
) -> dict:
    """把子查询的证据包合并成一个。

    两条路径都走 `_group_by_docs`，否则 `query` / `stats` 字段集合会不一致
    （`test_contract_fields_match_single_path` 守这条契约）。
    """
    norm = normalize(query)
    live = [p for p in packs if p.get("query_status") == "ok"]
    if not live:
        empty = _skeleton(norm, tier=PRODUCT_TIER, filters_applied={})
        empty["query_status"] = "empty_query"
        empty["query"]["sub_queries"] = subs
        return _group_by_docs(empty, group_limit)

    evidence = merge_evidence(live, top_k)
    filters: dict = {}
    for p in live:
        filters.update(p["query"].get("filters_applied") or {})
    result = _skeleton(norm, tier=PRODUCT_TIER, filters_applied=filters)
    result["query"]["sub_queries"] = subs
    result["evidence"] = evidence
    result["sources"] = list(dict.fromkeys(e["doc_id"] for e in evidence))
    result["stats"].update(
        {
            "n_candidates": sum(p["stats"]["n_candidates"] for p in live),
            "n_evidence": len(evidence),
            "top_score": evidence[0]["score"] if evidence else None,
            "elapsed_ms": round(sum(p["stats"]["elapsed_ms"] for p in live), 1),
        }
    )
    return _group_by_docs(result, group_limit)


# ───────────────────────── CLI（闸门 1：不经图、不经模型）─────────────────────────


def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑一遍检索链并打印证据包与阶段快照。"""
    import argparse

    ap = argparse.ArgumentParser(description="检索链独立验证（不经图、不经模型）")
    ap.add_argument("query")
    ap.add_argument("--tier", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--ann", action="store_true", help="产品路径 HNSW（默认 exact）")
    ap.add_argument("--measure", action="store_true", help="附阶段快照")
    args = ap.parse_args(argv)

    out = run_chain(
        args.query, tier=args.tier, top_k=args.top_k, exact=not args.ann, measure=args.measure
    )
    q = out["query"]
    print(f"归一：{q['normalized']!r}")
    print(f"线索：{q['clues']}  过滤：{q['filters_applied'] or '无'}")
    if out["query_status"] == "empty_query":
        print(f"空查询（归一后无检索价值）→ 未检索，耗时 {out['stats']['elapsed_ms']} ms")
        return 0
    print(
        f"候选 {out['stats']['n_candidates']} → 装包 {out['stats']['n_evidence']}，"
        f"耗时 {out['stats']['elapsed_ms']} ms"
    )
    print()
    for e in out["evidence"]:
        print(f"[{e['rank']}] {e['doc_id']}《{e['doc_title']}》{e['version']} {e['status']}")
        print(f"    节：{e['section']}  分：{e['score']:.4f}  由：{'+'.join(e['hit_by'])}")
        head = e["content"].replace("\n", " ")[:60]
        print(f"    {head}…")
    print()
    print("来源：", "、".join(out["sources"]))
    if args.measure:
        t = out["trace"]
        for stage in ("recall_semantic", "recall_keyword", "fusion", "rerank"):
            n = len(t[stage])
            print(f"快照 {stage:<15} {n} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
