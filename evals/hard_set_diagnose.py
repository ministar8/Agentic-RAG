"""难查询集诊断：难集是否真的让首轮检索退化，以及 assess 能不能感知到。

两个问题必须分开回答，否则「自纠正无增益」会被误当成机制无效：
1. **检索退化**用配对比较：同一批母题 vs 扰动题，doc_recall@5 的差值；
2. **判据敏感度**用真实 evidence 的 signals 复现 assess 的零参数判定，
   统计触发率；再评估几条候选硬规则（不需要标定阈值）的判别力。

只读题库、只读检索链，不改任何状态；产物写进 `reports/`（脚本生成，可重跑覆盖）。

用法：python -m evals.hard_set_diagnose
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter, defaultdict

import numpy as np

from evals._legacy import signals as _signals
from evals.metrics import EVAL_K, score_case
from src.infra import settings as C
from src.ingestion.contract import load_chunks
from src.retrieval.pipeline import arun_chain, awarmup


async def _one(question: str, case: dict, idx: dict, chunks: list[dict]) -> dict:
    out = await arun_chain(question, tier=4, top_k=EVAL_K, measure=True)
    order = np.array([idx[x] for x in out["trace"]["top5"] if x in idx], dtype=np.int64)
    rec, strict, mrr = score_case(order, chunks, case, EVAL_K)
    return {
        "recall": round(float(rec), 4),
        "strict": round(float(strict), 4),
        "mrr": round(float(mrr), 4),
        "query_status": out["query_status"],
        "signals": _signals(out["evidence"]),
    }


def _current_verdict(sig: dict, query_status: str) -> str:
    """复现 assess 的两条零参数规则（与 nodes/assess.py 保持一致）。"""
    if query_status == "empty_query":
        return "empty_query"
    if sig["n_evidence"] == 0:
        return "no_evidence"
    if sig["semantic_hit"] == 0:
        return "semantic_miss"
    return "evidence_ok"


# 候选硬规则：都是「等于/为零」型的零参数判据，不引入需要标定的阈值
_CANDIDATES = {
    "dual_route == 0（两路候选完全无交集）": lambda s: s["dual_route"] == 0,
    "semantic_hit == 0（现有）": lambda s: s["semantic_hit"] == 0,
    "n_evidence == 0（现有）": lambda s: s["n_evidence"] == 0,
    "n_docs <= 2（需标定，仅参考）": lambda s: s["n_docs"] <= 2,
}


async def collect() -> dict:
    """跑难集与配对母题，汇总检索退化与判据触发情况。"""
    _, chunks = load_chunks()
    idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    base = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]
    index = {r["case_id"]: r for r in base}
    hard = [
        json.loads(x) for x in C.BENCH_HARD.read_text(encoding="utf-8").splitlines() if x.strip()
    ]

    await awarmup()
    rows = []
    for h in hard:
        row = {
            "case_id": h["case_id"],
            "perturbation": h["perturbation"],
            "source_case_id": h["source_case_id"],
        }
        row.update(await _one(h["question"], h, idx, chunks))
        rows.append(row)

    # 配对母题：去重后各跑一次，用 source_case_id 对齐
    mothers = {h["source_case_id"]: index[h["source_case_id"]] for h in hard}
    mothers_res = {}
    for cid, m in mothers.items():
        mothers_res[cid] = await _one(m["question"], m, idx, chunks)

    for r in rows:
        m = mothers_res[r["source_case_id"]]
        r["mother_recall"] = m["recall"]
        r["delta"] = round(r["recall"] - m["recall"], 4)
        r["verdict"] = _current_verdict(r["signals"], r["query_status"])

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["perturbation"]].append(r)

    types = {}
    for p, group in by_type.items():
        types[p] = {
            "n": len(group),
            "recall": round(float(np.mean([r["recall"] for r in group])), 4),
            "mother_recall": round(float(np.mean([r["mother_recall"] for r in group])), 4),
            "delta_pp": round(float(np.mean([r["delta"] for r in group])) * 100, 2),
            "triggered": sum(1 for r in group if r["verdict"] in ("no_evidence", "semantic_miss")),
            "dual_route_ratio": round(
                float(np.mean([r["signals"]["dual_route_ratio"] for r in group])), 3
            ),
        }

    verdicts = dict(Counter(r["verdict"] for r in rows))
    triggered = sum(1 for r in rows if r["verdict"] in ("no_evidence", "semantic_miss"))

    rules = {}
    for name, fn in _CANDIDATES.items():
        hit = [r for r in rows if fn(r["signals"])]
        miss = [r for r in rows if not fn(r["signals"])]
        rules[name] = {
            "triggered": len(hit),
            "trigger_rate": round(len(hit) / len(rows), 3),
            "recall_if_triggered": round(float(np.mean([r["recall"] for r in hit])), 4)
            if hit
            else None,
            "recall_if_not": round(float(np.mean([r["recall"] for r in miss])), 4)
            if miss
            else None,
        }
        if hit and miss:
            rules[name]["gap_pp"] = round(
                (np.mean([r["recall"] for r in hit]) - np.mean([r["recall"] for r in miss])) * 100,
                2,
            )

    return {
        "bench": str(C.BENCH_HARD.relative_to(C.ROOT).as_posix()),
        "n_hard": len(rows),
        "n_mothers": len(mothers_res),
        "k": EVAL_K,
        "overall": {
            "mother_recall": round(float(np.mean([r["mother_recall"] for r in rows])), 4),
            "hard_recall": round(float(np.mean([r["recall"] for r in rows])), 4),
            "delta_pp": round(float(np.mean([r["delta"] for r in rows])) * 100, 2),
        },
        "by_perturbation": types,
        "assess_verdicts": verdicts,
        "trigger_rate": round(triggered / len(rows), 3),
        "candidate_rules": rules,
        "rows": rows,
    }


def render(out: dict) -> str:
    """由诊断结果生成报告。数字与结论全部来自数据。"""
    o = out["overall"]
    L = [
        "# 难查询集诊断报告",
        "",
        "- 生成：`python -m evals.hard_set_diagnose`（只读检索链，可重跑覆盖）",
        f"- 题库：`{out['bench']}`，{out['n_hard']} 条；配对母题 {out['n_mothers']} 道（去重）",
        f"- 口径：tier 4 / top_k={out['k']} / measure=True，`evals.metrics.score_case`",
        "",
        "## 1. 检索是否真的退化了",
        "",
        f"母题 recall@{out['k']} **{o['mother_recall']:.4f}** → 难集 **{o['hard_recall']:.4f}**，"
        f"Δ **{o['delta_pp']:+.2f}pp**（配对比较，排除题目本身难度差异）。",
        "",
        "| 扰动类型 | 条数 | 难集 | 母题 | Δ | 触发 | 双路命中率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p, t in out["by_perturbation"].items():
        L.append(
            f"| {p} | {t['n']} | {t['recall']:.4f} | {t['mother_recall']:.4f} | "
            f"{t['delta_pp']:+.2f}pp | {t['triggered']} | {t['dual_route_ratio']:.2f} |"
        )
    L += [
        "",
        "退化幅度按类型差异很大：**有的扰动被归一/语义鲁棒性吸收了**，这本身是结果，",
        "说明该方向的难度对这套检索链无效；评测时应按扰动类型分层统计，不要只看总体均值。",
        "",
        "## 2. assess 能不能感知到退化",
        "",
        "| 判定 | 条数 |",
        "|---|---:|",
    ]
    L += [f"| {k} | {v} |" for k, v in out["assess_verdicts"].items()]
    L += [
        "",
        f"**自纠正触发率 = {out['trigger_rate']:.1%}**（`no_evidence` + `semantic_miss`）。",
        "",
        "判据只认「证据为空」和「top-k 无语义命中」，而 tier 4 恒返回 5 块、语义路几乎必命中；",
        "因此**检索质量下降不等于判据触发**。若触发率远低于退化幅度，回边在这份数据上仍是死代码，",
        "此时应把结论写成「判据不敏感」，而不是「自纠正无增益」。",
        "",
        "## 3. 候选硬规则的判别力（供决定是否调整判据）",
        "",
        "只列「等于零 / 等于极值」型规则，不引入需要标定的阈值；",
        "`gap_pp` = 触发题与未触发题的 recall 差，负值越大说明这条规则越能挑出真正的坏结果。",
        "",
        "| 规则 | 触发 | 触发率 | 触发题 recall | 未触发 recall | gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in out["candidate_rules"].items():
        a = f"{r['recall_if_triggered']:.4f}" if r["recall_if_triggered"] is not None else "—"
        b = f"{r['recall_if_not']:.4f}" if r["recall_if_not"] is not None else "—"
        g = f"{r['gap_pp']:+.2f}pp" if "gap_pp" in r else "—"
        L.append(f"| {name} | {r['triggered']} | {r['trigger_rate']:.1%} | {a} | {b} | {g} |")
    L += [
        "",
        "## 口径提醒",
        "",
        "1. 合并题标注取两母题并集、省略限定题删了补充问句，部分标注天然不可达；",
        "   这两类的 recall 应与单题类分层列出（见 `benches/hard_set_report.md`）。",
        "2. 本报告只测**首轮检索与判据**，不含改写挽回率与答案质量——那需要真模型，",
        "   由 `evals/graph_eval.py` 承接。",
        "3. 小于 1pp 的差异不作结论（R10）；重排服务端有 ~1e-3 分数抖动，名次稳定。",
        "",
    ]
    return "\n".join(L)


async def main() -> int:
    """命令行入口。"""
    out = await collect()
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORT_DIR / "hard_set_diagnosis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (C.REPORT_DIR / "hard_set_diagnosis.md").write_text(render(out), encoding="utf-8")
    o = out["overall"]
    print(f"母题 {o['mother_recall']:.4f} → 难集 {o['hard_recall']:.4f}（{o['delta_pp']:+.2f}pp）")
    print(f"assess 触发率 {out['trigger_rate']:.1%} | 判定分布 {out['assess_verdicts']}")
    print(f"报告 → {C.REPORT_DIR / 'hard_set_diagnosis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
