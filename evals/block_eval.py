"""块级可答性离线评测（台账 C3）：对比 top-5 与分组证据包的金块命中与答案词覆盖。

零容器、零模型费用：直接读取本地 `chunks.jsonl`、`bench_450.jsonl` 与
`group_docs_scan.json`（Stage 1 文档集），复用 `evals.metrics` 统一口径计算：
1. `gold_hit`：金块（`expected_doc_ids` 内答案词覆盖最高块）是否进入证据包；
2. `gold_mrr`：金块在证据包内的倒数排名；
3. `term_coverage`：证据包全部切块拼接后对 `expected_answer` 关键词锚点的覆盖率；
4. `first_chunk_ratio`：证据包中 `#001` 首块占比（监控模板首块挤压效应）。

用法：
    python -m evals.block_eval [--limit N]
产出：
    data/eval/reports/diagnosis/block_answerability.md / .json
"""

from __future__ import annotations

import argparse
import collections
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from evals.metrics import (
    EVAL_K,
    aggregate_block_answerability,
    locate_gold_chunk,
    score_block_answerability,
)
from src.infra import settings as C
from src.ingestion.contract import load_chunks
from src.retrieval import pack as P
from src.retrieval.contracts import ChunkRow
from src.retrieval.corpus import CorpusStore
from src.retrieval.normalize import normalize
from src.retrieval.recall import recall_keyword

QTYPE_ORDER = ("基础事实", "相似文档", "版本更新", "多跳检索", "逻辑推理与边界")
GROUP_SCAN_PATH = C.REPORT_DIR / "retrieval" / "group_docs_scan.json"
OUT_DIR = C.REPORT_DIR / "diagnosis"


def _build_stage1_pack(
    question: str,
    docs: list[str],
    by_doc: dict[str, list[str]],
) -> dict[str, Any]:
    norm = normalize(question)
    ev = [
        {
            "chunk_id": by_doc[d][0],
            "doc_id": d,
            "score": 1.0 - i * 0.1,
            "rank": i + 1,
            "hit_by": ["semantic"],
        }
        for i, d in enumerate(docs)
        if by_doc.get(d)
    ]
    return {
        "query": {
            "raw": question,
            "normalized": norm["normalized"],
            "clues": norm["clues"],
            "filters_applied": dict(norm["filters"]),
        },
        "query_status": "ok",
        "evidence": ev,
        "sources": docs,
        "stats": {
            "tier": 4,
            "n_candidates": 20,
            "n_evidence": len(ev),
            "top_score": 1.0 if ev else None,
            "elapsed_ms": 0.0,
        },
    }


def evaluate_configs(
    *,
    limit: int = 0,
    scan_path: Path = GROUP_SCAN_PATH,
) -> dict[str, Any]:
    """在 450 题上离线对照五组配置的块级可答性指标。"""
    _, chunks = load_chunks()
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    store = CorpusStore(cast(list[ChunkRow], chunks))
    by_doc: dict[str, list[str]] = collections.defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c["chunk_id"])
    for cids in by_doc.values():
        cids.sort()

    cases: list[dict[str, Any]] = [
        json.loads(line)
        for line in C.BENCH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        cases = cases[:limit]

    scan_rows: dict[str, dict[str, Any]] = {}
    if scan_path.exists():
        raw_scan = json.loads(scan_path.read_text(encoding="utf-8"))
        scan_rows = {str(r["case_id"]): r for r in raw_scan.get("rows") or []}

    gold_of = {c["case_id"]: locate_gold_chunk(c, chunks)[0] for c in cases}

    configs = (
        ("bm25_top5", "BM25 top-5（纯关键词未分组）"),
        ("group2", "旧产品 group_docs=2（不补版本族）"),
        ("group4_no_family", "现行 group_docs=4（含补充通知，不补版本族）"),
        ("group4_p1", "现行 group_docs=4 + P1 版本族补拉"),
        ("oracle_expected_docs", "上界对照（全部 expected_doc_ids 切块）"),
    )

    per_cfg_rows: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in configs}
    per_cfg_by_type: dict[str, dict[str, list[dict[str, Any]]]] = {
        k: collections.defaultdict(list) for k, _ in configs
    }

    for case in cases:
        cid = case["case_id"]
        qtype = case["qtype"]
        question = case["question"]
        gold_cid = gold_of[cid]

        # 1. BM25 top-5
        norm = normalize(question)
        bm25_hits = recall_keyword(norm, top_k=EVAL_K, filters=norm["filters"] or None, store=store)
        bm25_cids = [h["chunk_id"] for h in bm25_hits[:EVAL_K]]

        # 2-4. 文档分组配置（优先复用 group_docs_scan 的 tier=4 文档序，缺省回落 BM25 文档序）
        srow = scan_rows.get(cid)
        g2_docs = (
            list(srow["g2"]["docs"])
            if srow
            else list(dict.fromkeys(h["doc_id"] for h in bm25_hits))[:2]
        )
        g4_docs = (
            list(srow["g4"]["docs"])
            if srow
            else list(dict.fromkeys(h["doc_id"] for h in bm25_hits))[:4]
        )

        g2_pack: Any = _build_stage1_pack(question, g2_docs, by_doc)
        g4_pack: Any = _build_stage1_pack(question, g4_docs, by_doc)
        g2_out = P._group_by_docs(g2_pack, 2, expand_family=False, store=store)
        g4_base = P._group_by_docs(g4_pack, P.GROUP_DOC_LIMIT, expand_family=False, store=store)
        g4_p1 = P._group_by_docs(g4_pack, P.GROUP_DOC_LIMIT, expand_family=True, store=store)

        # 5. Oracle 文档上界
        oracle_cids = [x for d in case["expected_doc_ids"] for x in by_doc.get(d, ())]

        retrieved_map = {
            "bm25_top5": bm25_cids,
            "group2": [e["chunk_id"] for e in g2_out["evidence"]],
            "group4_no_family": [e["chunk_id"] for e in g4_base["evidence"]],
            "group4_p1": [e["chunk_id"] for e in g4_p1["evidence"]],
            "oracle_expected_docs": oracle_cids,
        }
        for key, _ in configs:
            score = score_block_answerability(
                retrieved_map[key], chunks_by_id, case, gold_cid=gold_cid
            )
            per_cfg_rows[key].append(score)
            per_cfg_by_type[key][qtype].append(score)

    summary = [
        {
            "key": key,
            "label": label,
            "metrics": aggregate_block_answerability(per_cfg_rows[key], per_cfg_by_type[key]),
        }
        for key, label in configs
    ]
    return {
        "eval": "block_answerability_c3",
        "n_cases": len(cases),
        "n_chunks": len(chunks),
        "used_group_scan": bool(scan_rows),
        "configs": summary,
    }


def render_report(report: dict[str, Any]) -> str:
    """渲染块级可答性（台账 C3）Markdown 报告。"""
    configs: list[dict[str, Any]] = report.get("configs") or []
    if not configs:
        return "# 块级可答性评测（台账 C3）\n\n（无评测结果）\n"

    lines = [
        "# 块级可答性评测报告（台账 C3）",
        "",
        f"- 语料：{report['n_chunks']} 块 · 题库：{report['n_cases']} 题（`bench_450.jsonl`）",
        "- 指标口径（统一收口在 `evals/metrics.py`）：",
        "  - `gold_hit`：金块（`expected_doc_ids` 中对参考答案词项覆盖最高的块）是否进入最终证据包",
        "  - `gold_mrr`：金块在证据包内的倒数排名",
        "  - `term_coverage`：证据包拼接后对参考答案硬参数与领域短语的覆盖率（涵盖跨块答案）",
        "  - `first_chunk_ratio`：证据包中 `#001` 首块占比（监控模板首块挤压效应）",
        "",
        "## 1. 各配置总体对比",
        "",
        "| 配置 | 可定位题 | gold_hit | gold_mrr | 答案词覆盖率 | 首块(#001)占比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in configs:
        m = item["metrics"]
        lines.append(
            f"| {item['label']} | {m['n_locatable']}/{m['n']} | **{m['gold_hit']:.4f}** "
            f"| {m['gold_mrr']:.4f} | **{m['term_coverage']:.4f}** | {m['first_chunk_ratio']:.4f} |"
        )

    # 分题型表（以现行产品 group4_p1 为主，对比 bm25_top5）
    by_key = {item["key"]: item["metrics"] for item in configs}
    if "group4_p1" in by_key and "bm25_top5" in by_key:
        lines.extend(
            [
                "",
                "## 2. 分题型块级表现（BM25 top-5 vs 现行 group_docs=4 + P1）",
                "",
                "| 题型 | n | BM25 gold | 现行 gold | Δ gold | BM25 覆盖 | 现行覆盖 | Δ 覆盖 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        b_bt = by_key["bm25_top5"].get("by_type") or {}
        p_bt = by_key["group4_p1"].get("by_type") or {}
        for qt in QTYPE_ORDER:
            if qt not in p_bt or qt not in b_bt:
                continue
            bm, pm = b_bt[qt], p_bt[qt]
            lines.append(
                f"| {qt} | {pm['n']} | {bm['gold_hit']:.4f} | **{pm['gold_hit']:.4f}** "
                f"| {(pm['gold_hit'] - bm['gold_hit']) * 100:+.2f}pp "
                f"| {bm['term_coverage']:.4f} | **{pm['term_coverage']:.4f}** "
                f"| {(pm['term_coverage'] - bm['term_coverage']) * 100:+.2f}pp |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：执行 450 题块级可答性离线评测并输出 JSON 与 Markdown 报告。"""
    parser = argparse.ArgumentParser(description="块级可答性离线评测（台账 C3）")
    parser.add_argument("--limit", type=int, default=0, help="仅评前 N 题（0 表示全量 450 题）")
    args = parser.parse_args(argv)

    report = evaluate_configs(limit=args.limit)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "block_answerability.json"
    md_path = OUT_DIR / "block_answerability.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_report(report), encoding="utf-8")
    print(render_report(report))
    print(f"JSON → {json_path}")
    print(f"MD   → {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
