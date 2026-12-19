"""结构化制度查询与对比工具集（纯内存读 `CorpusStore`，毫秒级响应）。

与 `rag_search`（混合语义+关键词检索）互补，解决纯向量检索难以胜任的三类业务场景：
1. `list_policy_catalog`: 按关键词、效力状态或版本族盘点制度目录（聚合计数、查废止清单）；
2. `get_policy_document`: 按编号精读指定制度的完整原文或指定章节（避免 top-k 截断）；
3. `compare_policy_versions`: 精准拉取同一版本族的新旧版本或指定多份制度进行逐条对比。

三者均统一产出兼容 `EvidencePack` 的证据并合并进本轮 `evidence_recorder`，
统一接续编号并完整接入后置引用核验与前端条款溯源抽屉。
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from src.retrieval.bootstrap import build_retrieval_context
from src.retrieval.contracts import (
    ChunkRow,
    EvidenceItem,
    EvidencePack,
    EvidenceSeed,
    QueryStatus,
)
from src.retrieval.corpus import CorpusStore, est_tokens
from src.tools.agent_tools import (
    ToolCallLimitError,
    _evidence_recorder,
    _new_unique_pack,
    _recorder,
    _retrieval_context,
    _tool_call_budget,
    _unique_evidence,
    merge_evidence_packs,
    render_evidence_items,
)
from src.tools.contracts import (
    MAX_STRUCTURED_TOOL_CALLS,
    ToolErrorRecord,
    ToolNodeName,
    ToolSuccessRecord,
    TraceRecorder,
)

# 单个结构化工具返回给模型的 token 预算上限，避免超长制度撑爆上下文。
_DOC_READ_BUDGET_TOKENS = 4500
_COMPARE_BUDGET_TOKENS = 6000
_CATALOG_MAX_DOCS = 20
_COMPARE_MAX_DOCS = 4

_SPLIT_SEP_RE = re.compile(r"[\s,，、/|]+")
_SPLIT_COMPARE_RE = re.compile(r"[\s,，、/|]+|(?:vs|VS|对比|比较|区别|差异|与|和|及)")


class ListCatalogInput(BaseModel):
    """`list_policy_catalog` 参数模型。"""

    keyword: str = Field(
        default="",
        description="按制度编号、标题或业务族筛选的关键词（可用空格分隔多个词，留空返回全部目录）。",
    )
    status: str = Field(
        default="",
        description="按效力状态筛选：'现行有效'、'已废止'，留空表示不过滤状态。",
    )

    @field_validator("keyword", "status", mode="before")
    @classmethod
    def _none_to_empty(cls, value: object) -> object:
        """兼容模型在留空场景下显式传入 null。"""
        return "" if value is None else value


class GetDocumentInput(BaseModel):
    """`get_policy_document` 参数模型。"""

    doc_id: str = Field(description="制度文档编号（如 'A21'、'A02'、'A09'）。")
    section: str = Field(
        default="",
        description="可选的章节关键词（如 '规则选择顺序'、'审批'）；留空则按原文顺序读取全篇。",
    )

    @field_validator("section", mode="before")
    @classmethod
    def _none_section_to_empty(cls, value: object) -> object:
        """兼容模型在留空场景下显式传入 null。"""
        return "" if value is None else value


class CompareVersionsInput(BaseModel):
    """`compare_policy_versions` 参数模型。"""

    target: str = Field(
        default="",
        description="要对比的业务主题、版本族关键词或任一制度编号（如 '成都工程款'、'A33'）。",
    )
    doc_ids: list[str] = Field(
        default_factory=list,
        description="可选：显式指定要对比的多份制度编号列表（如 ['A09', 'A10']）；优先于 target。",
    )

    @field_validator("target", mode="before")
    @classmethod
    def _none_target_to_empty(cls, value: object) -> object:
        """兼容模型显式传入 null。"""
        return "" if value is None else value

    @field_validator("doc_ids", mode="before")
    @classmethod
    def _none_doc_ids_to_empty(cls, value: object) -> object:
        """兼容模型显式传入 null。"""
        return [] if value is None else value


async def _resolve_store(config: RunnableConfig | None) -> CorpusStore:
    ctx = _retrieval_context(config)
    store = ctx.store if ctx is not None else build_retrieval_context().store
    await store.warmup()
    return store


def _record_tool_ok(
    rec: TraceRecorder | None,
    node: ToolNodeName,
    query: str,
    pack: EvidencePack,
    started: float,
) -> None:
    if rec is None:
        return
    rec.append(
        ToolSuccessRecord(
            node=node,
            query=query,
            ok=True,
            query_status=pack["query_status"],
            n_evidence=len(pack.get("evidence") or []),
            sources=list(pack.get("sources") or []),
            top_score=1.0 if pack.get("evidence") else None,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    )


def _record_tool_fail(
    rec: TraceRecorder | None,
    node: ToolNodeName,
    query: str,
    err: Exception,
    started: float,
) -> None:
    if rec is None:
        return
    rec.append(
        ToolErrorRecord(
            node=node,
            query=query,
            ok=False,
            error=type(err).__name__,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    )


def _group_chunks_by_doc(meta: dict[str, ChunkRow]) -> dict[str, list[ChunkRow]]:
    by_doc: dict[str, list[ChunkRow]] = defaultdict(list)
    for row in meta.values():
        by_doc[row["doc_id"]].append(row)
    for rows in by_doc.values():
        rows.sort(key=lambda r: r["chunk_id"])
    return by_doc


def _doc_sections(rows: list[ChunkRow], *, limit: int = 8) -> list[str]:
    """按出现顺序去重提取文档章节标题，最多保留 `limit` 个。"""
    seen: list[str] = []
    for row in rows:
        sec = str(row.get("section") or "").strip()
        if sec and sec not in seen:
            seen.append(sec)
            if len(seen) >= limit:
                break
    return seen


def _omitted_sections_note(rows: list[ChunkRow], included_chunk_ids: set[str]) -> str:
    """生成因 token 预算截断而未展开章节的显式提示；无截断时返回空串。"""
    omitted = [r for r in rows if r["chunk_id"] not in included_chunk_ids]
    if not omitted:
        return ""
    sections = _doc_sections(omitted, limit=6)
    if sections:
        suffix = (
            "等" if len({str(r.get("section") or "").strip() for r in omitted} - {""}) > 6 else ""
        )
        sec_part = f"（涉及章节：{'、'.join(sections)}{suffix}）"
    else:
        sec_part = ""
    return (
        f"注意：受篇幅上限限制，另有 {len(omitted)} 个文本块未展开{sec_part}，"
        "如需精读请指定 section 参数。"
    )


def _select_compare_doc_ids(
    by_doc: dict[str, list[ChunkRow]],
    clean_target: str,
    requested_ids: list[str],
) -> list[str]:
    """解析待对比的制度编号列表，兼容版本族、显式多编号与跨地域/多主体对比查询。"""
    if requested_ids:
        return list(dict.fromkeys(did for did in requested_ids if did in by_doc))[
            :_COMPARE_MAX_DOCS
        ]
    if not clean_target:
        return []

    upper = clean_target.upper()
    if upper in by_doc:
        fam = str(by_doc[upper][0].get("family") or "").strip()
        if fam:
            fam_docs = sorted(
                d for d, rs in by_doc.items() if str(rs[0].get("family") or "") == fam
            )
            return fam_docs[:_COMPARE_MAX_DOCS]
        return [upper]

    # 1. 先按空白/标点分词：若包含 >=2 个显式文档编号，直接采用
    raw_tokens = [t for t in _SPLIT_SEP_RE.split(clean_target) if t]
    id_hits = list(dict.fromkeys(t.upper() for t in raw_tokens if t.upper() in by_doc))
    if len(id_hits) >= 2:
        return id_hits[:_COMPARE_MAX_DOCS]

    # 2. 尝试单文档/同版本族的严格 AND 匹配
    tokens = [t.lower() for t in raw_tokens]
    matched_fams: set[str] = set()
    title_hits: list[str] = []
    for did in sorted(by_doc):
        first = by_doc[did][0]
        fam = str(first.get("family") or "")
        title = str(first.get("doc_title") or "")
        hay = f"{did} {title} {fam}".lower()
        if tokens and all(tok in hay for tok in tokens):
            title_hits.append(did)
            if fam:
                matched_fams.add(fam)
    if matched_fams:
        fam_docs = sorted(
            d for d, rs in by_doc.items() if str(rs[0].get("family") or "") in matched_fams
        )
        return list(dict.fromkeys([*fam_docs, *title_hits]))[:_COMPARE_MAX_DOCS]
    if title_hits:
        return title_hits[:_COMPARE_MAX_DOCS]

    # 3. 严格 AND 无命中时，再按中文对比连接词拆词，支持“北京 深圳 临时户”“A02与A09”等跨文档对比
    cmp_tokens = [t for t in _SPLIT_COMPARE_RE.split(clean_target) if t]
    cmp_id_hits = list(dict.fromkeys(t.upper() for t in cmp_tokens if t.upper() in by_doc))
    if len(cmp_id_hits) >= 2:
        return cmp_id_hits[:_COMPARE_MAX_DOCS]

    lower_cmp_tokens = list(dict.fromkeys(t.lower() for t in cmp_tokens))
    if len(lower_cmp_tokens) < 2:
        return []

    candidates: list[tuple[str, set[str], bool]] = []
    for did in sorted(by_doc):
        first = by_doc[did][0]
        fam = str(first.get("family") or "")
        title = str(first.get("doc_title") or "")
        status = str(first.get("status") or "")
        hay = f"{did} {title} {fam}".lower()
        matched = {tok for tok in lower_cmp_tokens if tok in hay}
        if matched:
            candidates.append((did, matched, status == "现行有效"))

    selected: list[str] = []
    covered: set[str] = set()
    remaining = list(candidates)
    while remaining and len(selected) < _COMPARE_MAX_DOCS:
        best_idx = -1
        best_key: tuple[int, int, int, str] | None = None
        for idx, (did, matched, is_active) in enumerate(remaining):
            new_hits = len(matched - covered)
            if new_hits == 0:
                continue
            key = (-new_hits, -len(matched), 0 if is_active else 1, did)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            break
        did, matched, _ = remaining.pop(best_idx)
        selected.append(did)
        covered.update(matched)
    return selected


def _check_structured_budget(
    config: RunnableConfig | None,
    *,
    node: ToolNodeName,
    query_desc: str,
    started: float,
) -> tuple[str, EvidencePack | None] | None:
    """检查并扣减结构化制度工具的单轮软上限；超限时返回软提示文本与累计证据包。"""
    budget = _tool_call_budget(config)
    if budget is None:
        return None
    used = int(budget.get("structured_used", 0))
    if used >= MAX_STRUCTURED_TOOL_CALLS:
        err = ToolCallLimitError(f"同一轮结构化制度查询最多 {MAX_STRUCTURED_TOOL_CALLS} 次")
        _record_tool_fail(_recorder(config), node, query_desc, err, started)
        evidence_recorder = _evidence_recorder(config)
        if evidence_recorder:
            cumulative = merge_evidence_packs(evidence_recorder)
            return (
                f"query_status={cumulative['query_status']}\n"
                "同一轮结构化制度查询次数已达上限，请基于已有证据回答。",
                cumulative,
            )
        return (
            "同一轮结构化制度查询次数已达上限，请基于本轮已有结果回答。",
            None,
        )
    budget["structured_used"] = used + 1
    return None


def _pack_from_rows(
    store: CorpusStore,
    rows: list[ChunkRow],
    *,
    raw_query: str,
    budget_tokens: int,
    query_status: QueryStatus = "ok",
) -> EvidencePack:
    """按 token 预算将语料块投影为标准 `EvidencePack`。"""
    evidence: list[EvidenceItem] = []
    used = 0
    for row in rows:
        cost = est_tokens(row["text"])
        if evidence and used + cost > budget_tokens:
            continue
        seed: EvidenceSeed = {
            "chunk_id": row["chunk_id"],
            "score": 1.0,
            "hit_by": ["grouped"],
        }
        evidence.append(store.evidence_row(seed, len(evidence) + 1))
        used += cost
    sources = list(dict.fromkeys(e["doc_id"] for e in evidence))
    return cast(
        EvidencePack,
        {
            "query": {
                "raw": raw_query,
                "normalized": raw_query,
                "clues": {},
                "filters_applied": {},
            },
            "query_status": query_status,
            "evidence": evidence,
            "sources": sources,
            "stats": {
                "n_evidence": len(evidence),
                "pack_tokens": used,
                "budget_tokens": budget_tokens,
                "top_score": 1.0 if evidence else None,
            },
        },
    )


def _finalize_tool_pack(
    pack: EvidencePack,
    config: RunnableConfig | None,
    *,
    header_lines: list[str],
    empty_hint: str,
    footer_note: str = "",
) -> tuple[str, EvidencePack]:
    """合并本轮累计证据并格式化模型可读输出。"""
    tail = [footer_note] if footer_note else []
    evidence_recorder = _evidence_recorder(config)
    if evidence_recorder is None:
        if not pack["evidence"]:
            return "\n".join([*header_lines, empty_hint]), pack
        body = render_evidence_items(pack["evidence"])
        return "\n".join([*header_lines, "evidence:", body, *tail]), pack

    existing = _unique_evidence(evidence_recorder)
    numbered = _new_unique_pack(pack, existing)
    evidence_recorder.append(numbered)
    cumulative = merge_evidence_packs(evidence_recorder)
    if not pack["evidence"]:
        return "\n".join([*header_lines, empty_hint]), cumulative
    if not numbered["evidence"]:
        return (
            "\n".join(
                [*header_lines, "相关制度原文已在本轮此前证据中提供，请直接引用已有编号。", *tail]
            ),
            cumulative,
        )
    return (
        "\n".join([*header_lines, "evidence:", render_evidence_items(numbered["evidence"]), *tail]),
        cumulative,
    )


async def alist_policy_catalog(
    keyword: str = "",
    status: str = "",
    *,
    config: RunnableConfig,
) -> tuple[str, EvidencePack | None]:
    """按关键词与效力状态盘点知识库制度目录，返回汇总表与首块证据。"""
    started = time.perf_counter()
    rec = _recorder(config)
    query_desc = f"catalog(keyword={keyword!r}, status={status!r})"
    limited = _check_structured_budget(
        config, node="list_policy_catalog", query_desc=query_desc, started=started
    )
    if limited is not None:
        return limited
    try:
        store = await _resolve_store(config)
        by_doc = _group_chunks_by_doc(store.metadata())
        kw_tokens = [t.lower() for t in keyword.strip().split() if t.strip()]
        st_filter = status.strip()

        matched_docs: list[tuple[str, list[ChunkRow]]] = []
        for doc_id in sorted(by_doc):
            rows = by_doc[doc_id]
            first = rows[0]
            doc_status = str(first.get("status") or "")
            if st_filter and doc_status != st_filter:
                continue
            haystack = " ".join(
                [
                    doc_id,
                    str(first.get("doc_title") or ""),
                    str(first.get("family") or ""),
                    str(first.get("version") or ""),
                ]
            ).lower()
            if kw_tokens and not all(tok in haystack for tok in kw_tokens):
                continue
            matched_docs.append((doc_id, rows))

        shown = matched_docs[:_CATALOG_MAX_DOCS]
        rep_rows = [rows[0] for _, rows in shown]
        # 目录盘点只向模型渲染紧凑元信息行（不灌入 20 份全文首块），
        # 但 artifact 仍保留全部代表块以支持前端溯源抽屉与引用核验。
        catalog_budget = max(
            _DOC_READ_BUDGET_TOKENS,
            sum(est_tokens(r["text"]) for r in rep_rows) + 1,
        )
        pack = _pack_from_rows(
            store,
            rep_rows,
            raw_query=query_desc,
            budget_tokens=catalog_budget,
        )
        _record_tool_ok(rec, "list_policy_catalog", query_desc, pack, started)

        evidence_recorder = _evidence_recorder(config)
        if evidence_recorder is not None:
            existing = _unique_evidence(evidence_recorder)
            numbered = _new_unique_pack(pack, existing)
            evidence_recorder.append(numbered)
            cumulative = merge_evidence_packs(evidence_recorder)
        else:
            cumulative = pack

        rank_by_chunk = {item["chunk_id"]: item["rank"] for item in cumulative["evidence"]}
        header = [
            f"query_status={pack['query_status']}",
            f"共匹配 {len(matched_docs)} 份制度文档"
            + (f"（展示前 {len(shown)} 份）" if len(matched_docs) > len(shown) else "")
            + "（如需查阅具体条款，可调用 get_policy_document 精读）：",
        ]
        if not shown:
            return "\n".join([*header, "未找到符合条件的制度文档。"]), cumulative

        lines = [*header, "evidence:"]
        for doc_id, rows in shown:
            first = rows[0]
            rank = rank_by_chunk.get(first["chunk_id"], "?")
            fields = [
                f"doc_id={doc_id}",
                f"doc_title={first.get('doc_title', '')}",
                f"version={first.get('version', '')}",
                f"status={first.get('status', '')}",
            ]
            fam = str(first.get("family") or "")
            if fam:
                fields.append(f"族={fam}")
            fields.append(f"{len(rows)}块")
            sections = _doc_sections(rows, limit=5)
            if sections:
                fields.append(f"章节={'、'.join(sections)}")
            lines.append(f"[{rank}] " + " | ".join(fields))
        return "\n".join(lines), cumulative
    except Exception as e:
        _record_tool_fail(rec, "list_policy_catalog", query_desc, e, started)
        raise


async def aget_policy_document(
    doc_id: str,
    section: str = "",
    *,
    config: RunnableConfig,
) -> tuple[str, EvidencePack | None]:
    """按文档编号精读制度全文或指定章节。"""
    started = time.perf_counter()
    rec = _recorder(config)
    clean_id = doc_id.strip().upper()
    clean_sec = section.strip()
    query_desc = f"doc({clean_id}, section={clean_sec!r})"
    limited = _check_structured_budget(
        config, node="get_policy_document", query_desc=query_desc, started=started
    )
    if limited is not None:
        return limited
    try:
        store = await _resolve_store(config)
        by_doc = _group_chunks_by_doc(store.metadata())
        all_rows = by_doc.get(clean_id, [])
        rows = all_rows
        section_missed = False
        if all_rows and clean_sec:
            sec_lower = clean_sec.lower()
            filtered = [
                r
                for r in all_rows
                if sec_lower in str(r.get("section") or "").lower()
                or sec_lower in str(r.get("text") or "").lower()
            ]
            if filtered:
                rows = filtered
            else:
                section_missed = True

        pack = _pack_from_rows(
            store,
            rows,
            raw_query=query_desc,
            budget_tokens=_DOC_READ_BUDGET_TOKENS,
            query_status="ok" if clean_id else "empty_query",
        )
        _record_tool_ok(rec, "get_policy_document", query_desc, pack, started)

        if rows:
            first = rows[0]
            header = [
                f"query_status={pack['query_status']}",
                f"文档精读：{clean_id}《{first.get('doc_title', '')}》"
                f"（{first.get('version', '')} / {first.get('status', '')}，共 {len(rows)} 块）",
            ]
            if section_missed:
                avail = _doc_sections(all_rows, limit=8)
                avail_hint = f"（可选章节：{'、'.join(avail)}）" if avail else ""
                header.append(
                    f"提示：未匹配到章节关键词「{clean_sec}」，已按原文顺序返回全文{avail_hint}。"
                )
        else:
            header = [f"query_status={pack['query_status']}"]
        footer_note = _omitted_sections_note(rows, {item["chunk_id"] for item in pack["evidence"]})
        return _finalize_tool_pack(
            pack,
            config,
            header_lines=header,
            empty_hint=f"知识库中未找到编号为 {clean_id} 的制度文档。",
            footer_note=footer_note,
        )
    except Exception as e:
        _record_tool_fail(rec, "get_policy_document", query_desc, e, started)
        raise


async def acompare_policy_versions(
    target: str = "",
    doc_ids: list[str] | None = None,
    *,
    config: RunnableConfig,
) -> tuple[str, EvidencePack | None]:
    """精准拉取同一版本族的新旧版本或指定多份制度进行结构化对照。"""
    started = time.perf_counter()
    rec = _recorder(config)
    requested_ids = [d.strip().upper() for d in (doc_ids or []) if d.strip()]
    clean_target = target.strip()
    query_desc = f"compare(target={clean_target!r}, doc_ids={requested_ids})"
    limited = _check_structured_budget(
        config, node="compare_policy_versions", query_desc=query_desc, started=started
    )
    if limited is not None:
        return limited
    try:
        store = await _resolve_store(config)
        by_doc = _group_chunks_by_doc(store.metadata())
        selected_ids = _select_compare_doc_ids(by_doc, clean_target, requested_ids)

        combined_rows: list[ChunkRow] = []
        if selected_ids:
            # 轮转优先装入每份文档的首块，再按文档补齐其余块，避免首份文档耗尽预算
            max_len = max(len(by_doc[d]) for d in selected_ids)
            for idx in range(max_len):
                for d in selected_ids:
                    if idx < len(by_doc[d]):
                        combined_rows.append(by_doc[d][idx])

        pack = _pack_from_rows(
            store,
            combined_rows,
            raw_query=query_desc,
            budget_tokens=_COMPARE_BUDGET_TOKENS,
            query_status="ok" if (requested_ids or clean_target) else "empty_query",
        )
        _record_tool_ok(rec, "compare_policy_versions", query_desc, pack, started)

        header = [f"query_status={pack['query_status']}"]
        if selected_ids:
            header.append(f"版本/制度对比清单（共 {len(selected_ids)} 份）：")
            for did in selected_ids:
                first = by_doc[did][0]
                header.append(
                    f"- {did} | {first.get('doc_title', '')} | "
                    f"版本={first.get('version', '')} | 状态={first.get('status', '')}"
                )
        footer_note = _omitted_sections_note(
            combined_rows, {item["chunk_id"] for item in pack["evidence"]}
        )
        return _finalize_tool_pack(
            pack,
            config,
            header_lines=header,
            empty_hint=f"未找到与 {clean_target or requested_ids} 匹配的可对比制度文档。",
            footer_note=footer_note,
        )
    except Exception as e:
        _record_tool_fail(rec, "compare_policy_versions", query_desc, e, started)
        raise


list_policy_catalog = StructuredTool.from_function(
    coroutine=alist_policy_catalog,
    name="list_policy_catalog",
    description=(
        "盘点知识库中的制度目录与效力状态（支持按关键词和'现行有效'/'已废止'筛选）。"
        "当用户询问「有哪些制度/文件」「哪些已废止」「某地区或某业务一共有几份规程」时优先调用。"
    ),
    args_schema=ListCatalogInput,
    response_format="content_and_artifact",
)

get_policy_document = StructuredTool.from_function(
    coroutine=aget_policy_document,
    name="get_policy_document",
    description=(
        "按制度编号（如 A21、A02）精确读取该制度的完整原文或指定章节。"
        "当用户点名文档编号，或在查完目录后需要精读某份具体文件时调用。"
    ),
    args_schema=GetDocumentInput,
    response_format="content_and_artifact",
)

compare_policy_versions = StructuredTool.from_function(
    coroutine=acompare_policy_versions,
    name="compare_policy_versions",
    description=(
        "拉取同一版本族的现行版与历史废止版（或指定的两份以上制度）进行并列对比。"
        "当用户询问新旧版本修订差异、两份制度/两地细则区别时优先调用。"
    ),
    args_schema=CompareVersionsInput,
    response_format="content_and_artifact",
)

EXTRA_POLICY_TOOLS: tuple[Any, ...] = (
    list_policy_catalog,
    get_policy_document,
    compare_policy_versions,
)
