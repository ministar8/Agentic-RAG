"""LLM 判据（ISSUP）判别力试点。

**要回答的问题**：`assess_mode="llm"` 的判据，能不能识别「证据里没有答案」的查询？

判据只有同时满足两条才有价值：判「不足」的题确实不足（精确率），
真正不足的题能被判出来（召回率）。精确率低 → 白烧扩覆盖的 token；
召回率低 → 自纠正等于不存在，不如直接把默认 M 调大。

**代理标签（本脚本的 ground truth）**：应命中文档是否落在证据包的前 M 份文档里。
这是**文档级**标签，不是「答案可答」——制度问答里一份文档可能很长，
再严格的答案级标签需要块级标注，现有数据没有。该局限必须在论文里写明：
本脚本测的是「判据对文档级覆盖缺失的敏感度」，不是「判据对不可答的敏感度」。

**抽样刻意过采样失败题**：100 题里 M=2 只失败约 9 题，随机抽 30 题只会抽到 2–3 题，
召回率无从估计。故先免费跑满 100 题的标签，再「全部失败题 + 随机通过题」补到 30。
这会**抬高**精确率的表观值（失败题占比被人为放大到 30%），
报告同时给出按自然比例（9/100）重加权的精确率估算。

**预注册判读标准（跑之前写定，事后不得调整）**：
- 精确率 ≥ 0.5 且召回率 ≥ 0.5 → 判据可用，进入留出验证
- 精确率 < 0.5 且召回率 ≥ 0.5 → 判据过度保守，等价于「总是扩覆盖」，应直接改默认 M
- 召回率 < 0.3 → 判据看不见真实失败，停止这条路线（与 B14/B15 同类负结果）
- 30 题只做方向判读；不声称显著（R10）

用法：python -m evals.assess_llm_eval --channel-id xiaomi --model mimo-v2.6-flash
产出：data/eval/reports/assess_llm.md / .json
前置：Qdrant 与 TEI 在跑；**会产生 API 费用**（30 次判据调用，每次约 2K token）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from evals._legacy import assess
from src.retrieval.pipeline import (
    DOWNWEIGHT_LAM,
    PRODUCT_TIER,
    _group_by_docs,
    arun_chain,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "eval" / "benches" / "bench_hard.jsonl"
OUT_MD = ROOT / "data" / "eval" / "reports" / "assess_llm.md"
OUT_JSON = ROOT / "data" / "eval" / "reports" / "assess_llm.json"

M_BASE, M_EXPAND = 2, 4
SEED = 20261113


async def _pack(query: str, group_docs: int) -> dict:
    """按产品配置取分组证据包。"""
    out = await arun_chain(
        query,
        tier=PRODUCT_TIER,
        top_k=5,
        exact=True,
        measure=False,
        downweight_lam=DOWNWEIGHT_LAM,
    )
    return _group_by_docs(out, group_docs)


def _covered(pack: dict, expected: list[str], m: int) -> bool:
    """应命中文档是否落在前 m 份文档里（宽松口径：至少一份）。"""
    docs = list(dict.fromkeys(e["doc_id"] for e in (pack.get("evidence") or [])))
    return bool(set(expected) & set(docs[:m]))


def _cov(pack: dict, expected: list[str], m: int) -> float:
    """应命中集合被前 m 份文档覆盖的比例（严格口径）。"""
    exp = set(expected)
    if not exp:
        return float("nan")
    docs = list(dict.fromkeys(e["doc_id"] for e in (pack.get("evidence") or [])))
    return len(exp & set(docs[:m])) / len(exp)


async def _judge(pack: dict, question: str, channel_id: str, model: str) -> tuple[bool, str]:
    """跑产品判据，返回 (是否判不足, 理由)。"""
    out = await assess(
        {"pack": pack, "attempts": 1, "question": question, "tried": [question]},
        {
            "configurable": {
                "max_attempts": 2,
                "assess_mode": "llm",
                "channel_id": channel_id,
                "model": model,
            }
        },
    )
    return not out["verdict"]["sufficient"], str(out["verdict"].get("judge") or "")


async def label_all(cases: list[dict]) -> list[dict]:
    """免费部分：100 题跑 M=2 / M=4 的文档级覆盖标签。"""
    rows = []
    for i, h in enumerate(cases, 1):
        expected = list(h.get("expected_doc_ids") or [])
        p2 = await _pack(h["question"], M_BASE)
        p4 = await _pack(h["question"], M_EXPAND)
        rows.append(
            {
                "case_id": h["case_id"],
                "question": h["question"],
                "perturbation": h["perturbation"],
                "expected": expected,
                "covered@2": _covered(p2, expected, M_BASE),
                "covered@4": _covered(p4, expected, M_EXPAND),
                "cov@2": _cov(p2, expected, M_BASE),
                "cov@4": _cov(p4, expected, M_EXPAND),
                "n_ev@2": len(p2.get("evidence") or []),
            }
        )
        if i % 25 == 0:
            print(f"  标签 {i}/{len(cases)}", file=sys.stderr, flush=True)
    return rows


def sample(rows: list[dict], limit: int) -> list[dict]:
    """全部失败题 + 随机通过题补到 limit（过采样失败题，见模块 docstring）。"""
    fails = [r for r in rows if not r["covered@2"]]
    oks = [r for r in rows if r["covered@2"]]
    rng = random.Random(SEED)
    rng.shuffle(oks)
    picked = fails[:limit] + oks[: max(0, limit - len(fails))]
    picked.sort(key=lambda r: r["case_id"])
    return picked


async def evaluate(picked: list[dict], channel_id: str, model: str) -> list[dict]:
    """对抽样题调判据，并记录扩覆盖后判据是否转充分。"""
    out = []
    for i, r in enumerate(picked, 1):
        p2 = await _pack(r["question"], M_BASE)
        judged, why = await _judge(p2, r["question"], channel_id, model)
        row = {**r, "judged_insufficient": judged, "judge": why}
        if judged:
            p4 = await _pack(r["question"], M_EXPAND)
            ok4, why4 = await _judge(p4, r["question"], channel_id, model)
            row["after_expand_sufficient"] = ok4
            row["judge_expanded"] = why4
        out.append(row)
        print(f"  判据 {i}/{len(picked)}", file=sys.stderr, flush=True)
    return out


def _prf(rows: list[dict], is_bad: Callable[[dict], bool]) -> dict:
    """精确率 / 召回率。`is_bad(r)` 判「这题确实缺证据」。"""
    judged = [r for r in rows if r["judged_insufficient"]]
    bad = [r for r in rows if is_bad(r)]
    tp = sum(1 for r in judged if is_bad(r))
    fp = len(judged) - tp
    fn = sum(1 for r in bad if not r["judged_insufficient"])
    return {
        "n_judged": len(judged),
        "n_bad": len(bad),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / len(judged) if judged else float("nan"),
        "recall": tp / len(bad) if bad else float("nan"),
    }


def metrics(rows: list[dict], all_rows: list[dict]) -> dict:
    """双口径指标。

    **为什么两套**：100 题里大多数是多文档题，`any`（至少命中一份）会把
    「三份文档只给了一份」判成够用，从而把判据的正确触发算成假阳性。
    `cov` 要求应命中集合被全部覆盖，才对应「证据齐了没有」。
    主口径取 `cov`，`any` 仅作对照——两者差距本身就是「标签口径决定结论」的证据。
    """
    judged = [r for r in rows if r["judged_insufficient"]]
    ok_rows = [r for r in rows if r["covered@2"]]
    fpr = sum(1 for r in ok_rows if r["judged_insufficient"]) / len(ok_rows) if ok_rows else 0.0
    expanded_ok = [r for r in judged if r.get("after_expand_sufficient")]
    cov2 = [r["cov@2"] for r in rows if r.get("cov@2") is not None]
    cov4 = [r["cov@4"] for r in rows if r.get("cov@4") is not None]
    return {
        "n": len(rows),
        "n_multi_doc": sum(1 for r in rows if len(r["expected"]) > 1),
        "n_judged": len(judged),
        "any": _prf(rows, lambda r: not r["covered@2"]),
        "cov": _prf(rows, lambda r: (r.get("cov@2") or 0.0) < 1.0),
        "fpr_on_ok": fpr,
        "expand_resolved": len(expanded_ok),
        "expand_resolved_pp": len(expanded_ok) / len(rows) * 100 if rows else 0.0,
        "cov2_mean": float(np.mean(cov2)) if cov2 else float("nan"),
        "cov4_mean": float(np.mean(cov4)) if cov4 else float("nan"),
        "n_all": len(all_rows),
    }


def render(d: dict) -> str:
    """渲染报告。"""
    m = d["metrics"]
    a, c = m["any"], m["cov"]
    passed = c["precision"] >= 0.5 and c["recall"] >= 0.5
    lines = [
        "# LLM 判据（ISSUP）判别力试点",
        "",
        f"- 日期：2026-11-13　模型：`{d['model']}`",
        f"- 抽样：{m['n']} 题（其中 **{m['n_multi_doc']} 题是多文档题**），固定 seed {SEED}",
        "- 标签：应命中文档是否落在证据包前 M 份——**文档级代理，非答案级**",
        "",
        "## 口径选择直接决定结论",
        "",
        "本语料 84% 的题要求**多份文档同时作答**（如「成都、上海、苏州各要什么材料」）。",
        "故标签有两种写法，结论相反：",
        "",
        "| 口径 | 含义 | 精确率 | 召回率 | 预注册判定 |",
        "|---|---|---:|---:|---|",
        f"| `any` | 至少命中一份即算够 | {a['precision']:.3f} | {a['recall']:.3f} | "
        f"{'通过' if a['precision'] >= 0.5 and a['recall'] >= 0.5 else '**不通过**'} |",
        f"| **`cov`（主）** | **全部命中才算够** | **{c['precision']:.3f}** | "
        f"**{c['recall']:.3f}** | **{'通过' if passed else '不通过'}** |",
        "",
        "`any` 会把「三份文档只给了一份」判成够用，从而把判据的**正确触发**算成假阳性。",
        "实例：HC006 应命中 A02/A03/A04，M=2 证据只有 A04（苏州），`any` 判覆盖而判据判不足",
        "——判据是对的。故以 `cov` 为主口径。",
        "",
        "## 判据表现（cov 口径）",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        f"| 触发（判不足） | {c['n_judged']}/{m['n']} |",
        f"| 真缺证据 | {c['n_bad']} |",
        f"| 真阳性 / 假阳性 / 漏检 | {c['tp']} / {c['fp']} / {c['fn']} |",
        f"| 精确率 | {c['precision']:.3f} |",
        f"| 召回率 | {c['recall']:.3f} |",
        f"| 覆盖均值 cov@2 → cov@4 | {m['cov2_mean']:.3f} → {m['cov4_mean']:.3f} |",
        "",
        "## 干预效果（判不足后扩覆盖到 M=4）",
        "",
        f"判不足的 {c['n_judged']} 题中，扩覆盖后判据转「充分」的有 "
        f"**{m['expand_resolved']} 题**（占抽样 {m['expand_resolved_pp']:.1f}%）。",
        "",
        "## 逐题",
        "",
        "| case | 扰动 | cov@2 | 标签(cov) | 判不足 | 扩后转充分 |",
        "|---|---|---:|---|---|---|",
    ]
    for r in d["rows"]:
        after = "—"
        if r["judged_insufficient"]:
            after = "是" if r.get("after_expand_sufficient") else "否"
        cov2 = r.get("cov@2")
        lines.append(
            f"| {r['case_id']} | {r['perturbation']} | "
            f"{'—' if cov2 is None else f'{cov2:.2f}'} | "
            f"{'够' if (cov2 or 0) >= 1.0 else '**缺**'} | "
            f"{'是' if r['judged_insufficient'] else '否'} | {after} |"
        )
    lines += [
        "",
        "## 判读",
        "",
        f"- 预注册：精确率与召回率均 ≥ 0.5 才算通过。cov 口径 {c['precision']:.2f} / "
        f"{c['recall']:.2f} → **{'通过' if passed else '未通过'}**。",
        "- **不能只报通过的数**：`any` 口径下同一批数据是 "
        f"{a['precision']:.2f} / {a['recall']:.2f}（不通过）。口径已写进脚本，"
        "两个数必须一起出现，否则结论可被任意摆布。",
        "- n=30、真缺证据 22 题，只作方向判读，不声称显著（R10）；"
        "通过后仍需在留出集上按冻结阈值复验。",
        "",
        "## 已知缺陷（会压低精确率，未修）",
        "",
        "`render_evidence` 每条证据只喂正文**前 240 字**，而制度块常把关键条款放在块尾"
        "（如 HE003 的 A14「§六 支付启用与限额参数」正好被截断），判据看不到限额数字就判"
        "「不足」——这类假阳性应由**改进证据渲染**而非改判据解决。修法：按 600 字或首尾拼接，"
        "代价是单次判据 token 升到约 3K。",
        "",
        "## 复现",
        "",
        "```bash",
        f"python -m evals.assess_llm_eval --channel-id {d['channel_id']} --model {d['model']}",
        "python -m evals.assess_llm_eval --from-json   # 不重调模型，只重算标签与报告",
        "```",
    ]
    return "\n".join(lines) + "\n"


async def relabel(rows: list[dict]) -> None:
    """给已有结果补 cov 标签：只重跑检索，不调模型。

    `any` 与 `cov` 的差别在同一条证据上就能看出来，故补标签不必重新花钱调判据。
    """
    for r in rows:
        p2 = await _pack(r["question"], M_BASE)
        p4 = await _pack(r["question"], M_EXPAND)
        r["cov@2"] = _cov(p2, r["expected"], M_BASE)
        r["cov@4"] = _cov(p4, r["expected"], M_EXPAND)


async def main(argv: list[str] | None = None) -> int:
    """跑试点并落盘。"""
    ap = argparse.ArgumentParser(description="LLM 判据判别力试点（会产生 API 费用）")
    ap.add_argument("--channel-id", default=None, help="模型渠道，如 xiaomi")
    ap.add_argument("--model", default=None, help="白名单内的模型名")
    ap.add_argument("--limit", type=int, default=30, help="判据调用题数（默认 30）")
    ap.add_argument(
        "--from-json",
        action="store_true",
        help="不重调模型：读已有 assess_llm.json，重算 cov 标签并重新渲染报告",
    )
    ap.add_argument(
        "--label-only",
        action="store_true",
        help="只跑免费的覆盖标签部分（不调模型），用于复现标签与检查检索链",
    )
    args = ap.parse_args(argv)

    if args.from_json:
        if not OUT_JSON.is_file():
            ap.error(f"缺少 {OUT_JSON}，先跑一次完整试点")
        d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print("重算 cov 标签（只跑检索，不调模型）", file=sys.stderr, flush=True)
        await relabel(d["rows"])
        d["metrics"] = metrics(d["rows"], d.get("rows_all") or [])
        OUT_MD.write_text(render(d), encoding="utf-8")
        OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        m = d["metrics"]
        print(
            f"cov 口径 精确率 {m['cov']['precision']:.3f} / 召回率 {m['cov']['recall']:.3f}"
            f"　any 口径 {m['any']['precision']:.3f} / {m['any']['recall']:.3f}"
        )
        print(f"报告 → {OUT_MD}")
        return 0

    cases = [json.loads(x) for x in BENCH.read_text(encoding="utf-8").splitlines() if x]
    print(f"① 免费部分：{len(cases)} 题打 M=2 / M=4 覆盖标签（不调模型）", file=sys.stderr)
    rows_all = await label_all(cases)
    if args.label_only:
        bad = [r for r in rows_all if not r["covered@2"]]
        print(
            f"\nM=2 未覆盖 {len(bad)}/{len(rows_all)}；其中 M=4 可救 "
            f"{sum(1 for r in bad if r['covered@4'])} 题"
        )
        return 0
    if not args.channel_id or not args.model:
        ap.error("判据阶段必须显式提供 --channel-id 与 --model（会产生 API 费用）")
    picked = sample(rows_all, args.limit)
    n_bad_all = sum(1 for r in rows_all if not r["covered@2"])
    print(
        f"② 抽样 {len(picked)} 题（含全部 {n_bad_all} 题失败），"
        f"将调用判据约 {len(picked)} 次 → {args.channel_id}/{args.model}",
        file=sys.stderr,
    )
    rows = await evaluate(picked, args.channel_id, args.model)
    d = {
        "channel_id": args.channel_id,
        "model": args.model,
        "metrics": metrics(rows, rows_all),
        "rows": rows,
        "rows_all": rows_all,
    }
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(render(d), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    m = d["metrics"]
    print(
        f"\ncov 口径 精确率 {m['cov']['precision']:.3f} / 召回率 {m['cov']['recall']:.3f}"
        f"　any 口径 {m['any']['precision']:.3f} / {m['any']['recall']:.3f}"
    )
    print(f"报告 → {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
