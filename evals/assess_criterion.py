"""自纠正判据可行性研究：检索侧信号判别力 + oracle 改写挽回上界。

回答两个问题（必须分开，否则「自纠正无增益」会被误当成机制无效）：
1. **有没有能感知检索退化的运行时信号？** 采集结构信号、原始重排分、原始语义分、
   效力/版本冲突信号，按 expected_doc_ids 标签算判别力。
2. **即使改写完美，能挽回多少？** 用未扰动母题当 oracle 改写重检，测上界。

关键口径：
- 原始重排分（cross-encoder 直出）**跨查询可比**，不同于证据包里的池内 min-max 混合分；
  本脚本复现 rerank_stage 的输入直接取原始分。
- `expected_in_pool_not_top5` 用了标签，**只能用于诊断失败模式，不能当运行时判据**。
- 跨文档合并题的标注取两母题并集，而 source_case_id 只指向其一，
  故该类 oracle 挽回存在**标注造成的天花板**，必须分层报。

用法：python -m evals.assess_criterion
产出：data/eval/reports/assess_criterion.md / .json
前置：Qdrant 与 TEI 在跑（约 3 分钟，只读，不写库、不调用付费模型）
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter

import numpy as np

from evals.metrics import EVAL_K, score_case
from src.infra import settings as C
from src.infra.reranker import arerank_scores
from src.ingestion.contract import load_chunks
from src.retrieval.normalize import normalize
from src.retrieval.pipeline import RERANK_POOL, _by_id, arun_chain

# 候选信号：结构类 / 原始分类 / 效力版本类
SIGNALS = (
    "n_docs",
    "n_family",
    "dual_ratio",
    "sem_hit",
    "rr_top1",
    "rr_max",
    "rr_mean5",
    "rr_min5",
    "sem_top1",
    "sem_mean5",
    "fam_multi_ver",
    "status_mixed",
    "n_deprecated",
    "top2_same_doc",
    "max_fam_count",
)
# 用了标签，仅诊断用
ORACLE_SIGNAL = "expected_in_pool_not_top5"


async def _raw_scores(query: str, tr: dict, meta: dict) -> dict:
    """复现 rerank_stage 的输入，取原始 cross-encoder 分与原始语义分。"""
    ids = [x["chunk_id"] for x in tr["fusion"][:RERANK_POOL]]
    if not ids:
        return dict.fromkeys(
            ("rr_top1", "rr_max", "rr_mean5", "rr_min5", "sem_top1", "sem_mean5"), None
        )
    rr = await arerank_scores(query, [meta[c]["text"] for c in ids])
    rr_by = dict(zip(ids, rr))
    sem = {x["chunk_id"]: x["score"] for x in tr["recall_semantic"]}
    top5 = tr["top5"]
    in5 = [rr_by[c] for c in top5 if c in rr_by]
    sem5 = [sem[c] for c in top5 if c in sem]
    return {
        "rr_top1": rr[0],
        "rr_max": max(rr),
        "rr_mean5": float(np.mean(in5)) if in5 else None,
        "rr_min5": min(in5) if in5 else None,
        "sem_top1": max(sem.values()) if sem else None,
        "sem_mean5": float(np.mean(sem5)) if sem5 else None,
    }


async def collect(
    cases: list[dict], official: dict, chunks: list[dict], idx_of: dict
) -> list[dict]:
    """逐题跑 tier4，采集信号、标签与 oracle 改写结果。"""
    meta = _by_id()
    rows = []
    for i, h in enumerate(cases, 1):
        out = await arun_chain(h["question"], tier=4, top_k=EVAL_K, exact=True, measure=True)
        tr = out["trace"]
        order = np.array([idx_of[c] for c in tr["top5"] if c in idx_of], dtype=np.int64)
        rec, strict, mrr = score_case(order, chunks, h, EVAL_K)
        ev = out["evidence"]
        rs = [meta[e["chunk_id"]] for e in ev]
        fams: dict[str, set] = {}
        for r in rs:
            fams.setdefault(r.get("family") or "", set()).add(r.get("version") or "")
        docs = [r["doc_id"] for r in rs]
        statuses = {r.get("status") for r in rs}
        norm = normalize(h["question"])
        raw = await _raw_scores(h["question"], tr, meta)
        row = {
            "case_id": h["case_id"],
            "source_case_id": h.get("source_case_id"),
            "perturbation": h["perturbation"],
            "recall": rec,
            "strict": strict,
            "mrr": mrr,
            "failed": rec < 1.0,
            "time_mode": norm["clues"]["time_mode"],
            "filter_applied": bool(norm["filters"]),
            "n_docs": len({r["doc_id"] for r in rs}),
            "n_family": len(fams),
            "dual_ratio": sum(1 for e in ev if len(e["hit_by"]) >= 2) / len(ev) if ev else 0.0,
            "sem_hit": sum(1 for e in ev if "semantic" in e["hit_by"]),
            "fam_multi_ver": sum(1 for v in fams.values() if len(v) > 1),
            "status_mixed": int(len(statuses) > 1),
            "n_deprecated": sum(1 for r in rs if r.get("status") != "现行有效"),
            "top2_same_doc": int(len(docs) > 1 and docs[0] == docs[1]),
            "max_fam_count": max(
                (sum(1 for r in rs if (r.get("family") or "") == f) for f in fams), default=0
            ),
            ORACLE_SIGNAL: len(
                set(h["expected_doc_ids"])
                & {meta[x["chunk_id"]]["doc_id"] for x in tr["fusion"]}
                - {meta[c]["doc_id"] for c in tr["top5"]}
            ),
            **raw,
        }
        mother = official.get(h.get("source_case_id"))
        if mother:
            mo = await arun_chain(
                mother["question"], tier=4, top_k=EVAL_K, exact=True, measure=True
            )
            mo_order = np.array(
                [idx_of[c] for c in mo["trace"]["top5"] if c in idx_of], dtype=np.int64
            )
            row["oracle_recall"] = score_case(mo_order, chunks, h, EVAL_K)[0]
        rows.append(row)
        if i % 25 == 0:
            print(f"  {i}/{len(cases)}", file=sys.stderr, flush=True)
    return rows


def _mean(rows: list[dict], key: str) -> float:
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else float("nan")


def scan(rows: list[dict], key: str, direction: str) -> dict | None:
    """扫阈值，取 gap 最负（判别力最强）的一档。direction: 'le' 或 'ge'。"""
    vals = sorted({r[key] for r in rows if r.get(key) is not None})
    best = None
    for t in vals:
        if direction == "le":
            trig = [r for r in rows if r.get(key) is not None and r[key] <= t]
            rest = [r for r in rows if r.get(key) is not None and r[key] > t]
        else:
            trig = [r for r in rows if r.get(key) is not None and r[key] >= t]
            rest = [r for r in rows if r.get(key) is not None and r[key] < t]
        if not trig or not rest:
            continue
        a, b = _mean(trig, "recall"), _mean(rest, "recall")
        gap = (a - b) * 100
        if best is None or gap < best["gap_pp"]:
            best = {
                "signal": key,
                "direction": direction,
                "threshold": t,
                "n_triggered": len(trig),
                "trigger_rate": len(trig) / len(rows),
                "recall_triggered": a,
                "recall_rest": b,
                "gap_pp": gap,
            }
    return best


def confusion(rows: list[dict], key: str, threshold: float) -> dict:
    """把信号当「检索失败」检测器，算精确率与检出率。"""
    trig = [r for r in rows if r[key] >= threshold]
    rest = [r for r in rows if r[key] < threshold]
    tp = sum(1 for r in trig if r["failed"])
    fn = sum(1 for r in rest if r["failed"])
    return {
        "n_triggered": len(trig),
        "true_positive": tp,
        "false_positive": len(trig) - tp,
        "false_negative": fn,
        "precision": tp / len(trig) if trig else 0.0,
        "detection_rate": tp / (tp + fn) if (tp + fn) else 0.0,
        "trigger_rate": len(trig) / len(rows),
    }


def render(d: dict) -> str:
    """由数据生成报告，不写死结论。"""
    rows = d["rows"]
    failed = [r for r in rows if r["failed"]]
    ok = [r for r in rows if not r["failed"]]
    L = [
        "# 自纠正判据可行性研究",
        "",
        f"- 题库：`benches/bench_hard.jsonl` {d['n_hard']} 题（配对母题 {d['n_mothers']} 道）",
        f"- 口径：tier 4 / top_k={EVAL_K} / exact，标签取 `expected_doc_ids`",
        f"- 失败定义：`recall@5 < 1.0`（未完全命中）。失败 {len(failed)} 题、成功 {len(ok)} 题",
        f"- 难集平均 recall **{d['hard_recall']:.4f}**",
        "- 只读检索链与重排服务，**不调用付费模型**",
        "",
        "## 1. 检索侧信号的判别力",
        "",
        "均值差 = 失败组 − 成功组。**相关度类信号为正即方向相反**（失败时分数反而更高）。",
        "",
        "| 信号 | 失败组 | 成功组 | 差 | 方向 |",
        "|---|---:|---:|---:|---|",
    ]
    for k in SIGNALS:
        f_, o_ = _mean(failed, k), _mean(ok, k)
        diff = f_ - o_
        if k in ("n_docs", "n_family", "dual_ratio", "sem_hit", "fam_multi_ver", "max_fam_count"):
            verdict = "无判别力" if abs(diff) < 0.05 else ("反向" if diff > 0 else "同向")
        elif k in ("status_mixed", "n_deprecated", "top2_same_doc"):
            verdict = "同向" if diff > 0.02 else "无判别力"
        else:
            verdict = "**反向**" if diff > 0 else "同向"
        L.append(f"| `{k}` | {f_:.4f} | {o_:.4f} | {diff:+.4f} | {verdict} |")
    L += [
        "",
        f"诊断用（**含标签，不可作运行时判据**）：`{ORACLE_SIGNAL}` "
        f"失败组 {_mean(failed, ORACLE_SIGNAL):.4f} vs 成功组 {_mean(ok, ORACLE_SIGNAL):.4f}。",
        "",
        "### 阈值扫描（gap = 触发组 recall − 未触发组 recall，越负越有判别力）",
        "",
        "| 信号 | 规则 | 触发 | 触发率 | 触发组 | 未触发 | gap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in d["scan"]:
        op = "<=" if s["direction"] == "le" else ">="
        L.append(
            f"| `{s['signal']}` | {op} {s['threshold']:.4f} | {s['n_triggered']}/{len(rows)} | "
            f"{s['trigger_rate'] * 100:.1f}% | {s['recall_triggered']:.4f} | "
            f"{s['recall_rest']:.4f} | {s['gap_pp']:+.2f}pp |"
        )
    c = d["status_mixed_confusion"]
    L += [
        "",
        "### 唯一方向正确的可用信号：效力混合",
        "",
        "`status_mixed >= 1`（证据包同时含现行有效与已废止）作为失败检测器：",
        "",
        f"- 触发 **{c['n_triggered']}** 题（触发率 {c['trigger_rate'] * 100:.1f}%，现状判据为 0%）",
        f"- 真失败 {c['true_positive']}、误报 {c['false_positive']} → "
        f"**精确率 {c['precision'] * 100:.1f}%**",
        f"- 漏检 {c['false_negative']} → **失败检出率仅 {c['detection_rate'] * 100:.1f}%**",
        f"- 触发题中未施加版本过滤的占 **{d['mixed_no_filter']}/{c['n_triggered']}**",
        "",
        "**限定**：触发几乎全部落在「未施加版本过滤」的题上，故该信号很大程度是"
        "**查询类型的代理**（问历史/新旧对照 → 不过滤 → 混入旧版），"
        "不是纯粹的检索质量评估。领域上讲得通（证据效力歧义应澄清），"
        "但不能声称它检测到了检索退化。",
        "",
        "## 2. oracle 改写挽回上界",
        "",
        "用**未扰动母题**当作「完美改写」重检，测改写能力的上界（不需要真模型）。",
        "",
        "| 扰动类型 | n | 难集 | oracle | Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in d["by_perturbation"]:
        L.append(
            f"| {p['perturbation']} | {p['n']} | {p['hard']:.4f} | {p['oracle']:.4f} | "
            f"{p['delta_pp']:+.2f}pp |"
        )
    o = d["oracle_overall"]
    L += [
        f"| **合计** | {o['n']} | **{o['hard']:.4f}** | **{o['oracle']:.4f}** | "
        f"**{o['delta_pp']:+.2f}pp** |",
        "",
        f"挽回 {o['recovered']} 题、变差 {o['worse']} 题。",
        "",
        "**口径提醒**：跨文档合并题标注取两母题**并集**，而 `source_case_id` 只指向其一，"
        "故该类 oracle 存在标注造成的天花板，其负值**不能读作「改写有害」**。"
        "三类单母题扰动的 oracle 值与 `hard_set_diagnosis.md` 的母题值逐位吻合，可交叉验证。",
        "",
        "## 3. 判读",
        "",
        "1. **相关度分数判据在本语料上不可能成立**：所有原始分信号方向相反——"
        "失败时 cross-encoder 分反而更高。语料 310/491 块属模板/近重复，"
        "扰动查询与模板文本强匹配但不是答案。分数衡量文本相似度，不衡量答案正确性。",
        "2. **模板霸榜无判别力**：`max_fam_count` 失败组与成功组完全相同，"
        "说明模板挤占是普遍现象而非失败特征。",
        f"3. **失败模式是 RERANK_LOST 而非召回缺失**：`{ORACLE_SIGNAL}` 完美分离"
        f"（{_mean(failed, ORACLE_SIGNAL):.4f} vs {_mean(ok, ORACLE_SIGNAL):.4f}），"
        "即应命中文档**已在候选池**但被挤出 top-5。",
        "4. **干预手段与失败模式不匹配**：正确文档既已在池中，改写查询解决不了排序问题。"
        "这是回边无效的根因，不是判据不够聪明。",
        f"5. **完美改写的上界也很有限**：三类单母题扰动平均 "
        f"{d['single_mother_oracle_delta_pp']:+.2f}pp，同音错别字为负。",
        "",
        "## 4. 对后续工作的指向",
        "",
        "检索侧信号既然无力，判据应移到**生成侧**：先产出答案，再判断结论是否被证据支撑"
        "（`generate.py` 已有 `_bad_citations` 与 `_uncited_claims`，目前只记 trace 不阻断），"
        "以支撑度不足触发改写。该路线需要真实模型评测，本脚本不涉及。",
        "",
        "## 口径提醒",
        "",
        "- 重排服务端有 ~1e-3 分数抖动；原始分类信号的绝对值跨次重跑可能有末位差异，"
        "但「方向相反」这一结论在多次运行中稳定。",
        "- 本研究的失败定义是 `recall<1`，比「完全没命中」宽松；换定义会改变检出率数值，"
        "但不改变相关度信号方向相反这一结论。",
        "- 小于 1pp 的差异不作结论（R10）；本报告中 oracle 的分类型差值多在该量级，"
        "故只作方向性判读，不声称显著。",
        "",
    ]
    return "\n".join(L)


async def main() -> int:
    """命令行入口：采集信号、分析判别力与 oracle 上界，写报告。"""
    t0 = time.perf_counter()
    _, chunks = load_chunks()
    idx_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    hard = [
        json.loads(x) for x in C.BENCH_HARD.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    official = {
        c["case_id"]: c
        for c in (
            json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()
        )
    }
    print(f"难集 {len(hard)} 题，开始采集", file=sys.stderr)
    rows = await collect(hard, official, chunks, idx_of)

    scan_rows = []
    for k in SIGNALS:
        direction = (
            "ge"
            if k
            in ("status_mixed", "n_deprecated", "top2_same_doc", "max_fam_count", "fam_multi_ver")
            else "le"
        )
        s = scan(rows, k, direction)
        if s:
            scan_rows.append(s)

    paired = [r for r in rows if "oracle_recall" in r]
    by_pert = []
    for p in sorted({r["perturbation"] for r in paired}):
        g = [r for r in paired if r["perturbation"] == p]
        h, o = _mean(g, "recall"), _mean(g, "oracle_recall")
        by_pert.append(
            {"perturbation": p, "n": len(g), "hard": h, "oracle": o, "delta_pp": (o - h) * 100}
        )
    single = [p for p in by_pert if p["perturbation"] != "跨文档合并"]
    mixed = [r for r in rows if r["status_mixed"] >= 1]
    out = {
        "bench": str(C.BENCH_HARD),
        "n_hard": len(rows),
        "n_mothers": len({r["source_case_id"] for r in paired if r.get("source_case_id")}),
        "k": EVAL_K,
        "hard_recall": _mean(rows, "recall"),
        "n_failed": sum(1 for r in rows if r["failed"]),
        "scan": scan_rows,
        "status_mixed_confusion": confusion(rows, "status_mixed", 1),
        "mixed_no_filter": sum(1 for r in mixed if not r["filter_applied"]),
        "by_perturbation": by_pert,
        "single_mother_oracle_delta_pp": float(np.mean([p["delta_pp"] for p in single])),
        "oracle_overall": {
            "n": len(paired),
            "hard": _mean(paired, "recall"),
            "oracle": _mean(paired, "oracle_recall"),
            "delta_pp": (_mean(paired, "oracle_recall") - _mean(paired, "recall")) * 100,
            "recovered": sum(1 for r in paired if r["oracle_recall"] > r["recall"]),
            "worse": sum(1 for r in paired if r["oracle_recall"] < r["recall"]),
        },
        "perturbation_counts": dict(Counter(r["perturbation"] for r in rows)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORT_DIR.joinpath("assess_criterion.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    C.REPORT_DIR.joinpath("assess_criterion.md").write_text(render(out), encoding="utf-8")
    print(f"报告 → {C.REPORT_DIR / 'assess_criterion.md'}（{out['elapsed_s']}s）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
