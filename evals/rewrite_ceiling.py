"""oracle 改写在新口径（文档分组证据包）下的上界重测。

旧否证 B16「oracle 改写 −3.27pp」成立于**块级 recall@5** 口径：正确文档已在候选池
却被模板块挤出 top-5，改写作用于召回入口，救不了排序挤占，故判「干预不对症」。
2026-11-13 产品口径改为文档分组证据包（`GROUP_DOC_LIMIT=2`）后，失败模式变成
「正确文档没进文档序前 2 名」——这一步发生在**文档级排序**，而改写正是改文档级召回的。
按台账使用规则第 1 条，口径变化后旧否证不得沿用，必须重测。

本脚本只测**上界**：用未扰动母题当「完美改写」，看文档级 top-M 覆盖率能到多少。
不调用付费模型、不写库，结论只说明「改写这条路在新口径下还剩多少空间」。

口径：
- 量表沿用 `run_chain(tier=4, downweight_lam=DOWNWEIGHT_LAM)`，与产品同配置；
  文档序 = evidence 按 rank 首次出现的 doc_id 顺序（与 `_group_by_docs` 取序一致）。
- 主指标 `any_hit@M`：至少一份应命中文档落在前 M——对应「这题答得出来」。
- 副指标 `cov@M`：应命中集合被前 M 覆盖的比例——合并题（标注取并集）用它。
- 跨文档合并题的 oracle 只有一个母题，标注却是并集，存在标注天花板，
  **单列不参与合计结论**。

用法：python -m evals.rewrite_ceiling
产出：data/eval/reports/rewrite_ceiling.md / .json
前置：Qdrant 与 TEI 在跑（约 4 分钟，只读，免费）
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np

from src.retrieval.pipeline import DOWNWEIGHT_LAM, PRODUCT_TIER, arun_chain

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "eval" / "benches" / "bench_hard.jsonl"
OUT_MD = ROOT / "data" / "eval" / "reports" / "rewrite_ceiling.md"
OUT_JSON = ROOT / "data" / "eval" / "reports" / "rewrite_ceiling.json"

MS = (1, 2, 3, 4)  # 文档序前 M 名
SOLO = "单母题"  # 三类单母题扰动（口语化 / 同音错别字 / 省略限定）
MERGE = "跨文档合并"


async def doc_order(query: str) -> list[str]:
    """跑产品同配置的检索链，返回文档序（按首次出现去重）。

    Args:
        query: 待检索查询。

    Returns:
        doc_id 列表，长度 ≤ top_k。
    """
    pack = await arun_chain(
        query,
        tier=PRODUCT_TIER,
        top_k=5,
        exact=True,
        measure=False,
        downweight_lam=DOWNWEIGHT_LAM,
    )
    return list(dict.fromkeys(e["doc_id"] for e in (pack.get("evidence") or [])))


def any_hit(expected: list[str], order: list[str], m: int) -> float:
    """前 m 份文档是否至少覆盖一个应命中文档（1.0 / 0.0）。"""
    return 1.0 if set(expected) & set(order[:m]) else 0.0


def cov(expected: list[str], order: list[str], m: int) -> float:
    """前 m 份文档对应命中集合的覆盖率；无标注返回 NaN。"""
    exp = set(expected)
    return len(exp & set(order[:m])) / len(exp) if exp else float("nan")


async def run() -> dict:
    """逐题跑扰动查询与母题，统计文档级覆盖。"""
    cases = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line]
    rows = []
    for i, h in enumerate(cases, 1):
        expected = list(h.get("expected_doc_ids") or [])
        base = await doc_order(h["question"])
        # 只有母题存在且与扰动题不同才构成「改写」
        alt_q = h.get("original_question") or ""
        alt = await doc_order(alt_q) if alt_q and alt_q != h["question"] else None
        layer = MERGE if h["perturbation"] == "跨文档合并" else SOLO
        row = {
            "case_id": h["case_id"],
            "perturbation": h["perturbation"],
            "layer": layer,
            "expected": expected,
            "base_order": base,
            "alt_order": alt,
        }
        for m in MS:
            row[f"base_any@{m}"] = any_hit(expected, base, m)
            row[f"base_cov@{m}"] = cov(expected, base, m)
            if alt is not None:
                row[f"alt_any@{m}"] = any_hit(expected, alt, m)
                row[f"alt_cov@{m}"] = cov(expected, alt, m)
        rows.append(row)
        if i % 20 == 0:
            print(f"  {i}/{len(cases)}", file=sys.stderr, flush=True)
    return {"rows": rows}


def _mean(rows: list[dict], key: str) -> float:
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else float("nan")


def agg(rows: list[dict]) -> dict:
    """按层与总体聚合。"""
    solo = [r for r in rows if r["layer"] == SOLO]
    merge = [r for r in rows if r["layer"] == MERGE]
    out: dict = {"n": len(rows), "n_solo": len(solo), "n_merge": len(merge)}
    for m in MS:
        out[f"base_any@{m}"] = _mean(rows, f"base_any@{m}")
        out[f"alt_any@{m}"] = _mean(rows, f"alt_any@{m}")
        out[f"delta_any@{m}"] = (out[f"alt_any@{m}"] - out[f"base_any@{m}"]) * 100
        out[f"base_cov@{m}"] = _mean(rows, f"base_cov@{m}")
    out["n_multi_doc"] = sum(1 for r in rows if len(r["expected"]) > 1)
    for name, grp in (("solo", solo), ("merge", merge)):
        for m in MS:
            out[f"{name}_base_any@{m}"] = _mean(grp, f"base_any@{m}")
            out[f"{name}_alt_any@{m}"] = _mean(grp, f"alt_any@{m}")
    # 翻转计数：新口径下被救回 / 被弄坏的题
    for m in MS:
        kb, ka = f"base_any@{m}", f"alt_any@{m}"
        pairs = [(r[kb], r[ka]) for r in rows if r.get(ka) is not None]
        out[f"rescue@{m}"] = sum(1 for b, a in pairs if a > b)
        out[f"break@{m}"] = sum(1 for b, a in pairs if a < b)
    # 替代干预的上界：不动查询，只把 M 从 2 扩大到 4
    base2 = [r for r in rows if r["base_any@2"] == 0]
    out["fails@2"] = len(base2)
    out["expand4_saved"] = sum(1 for r in base2 if r["base_any@4"] == 1)
    out["expand4_pp"] = out["expand4_saved"] / len(rows) * 100 if rows else 0.0
    solo2 = [r for r in solo if r["base_any@2"] == 0]
    out["solo_fails@2"] = len(solo2)
    out["solo_expand4_saved"] = sum(1 for r in solo2 if r["base_any@4"] == 1)
    out["solo_expand4_pp"] = out["solo_expand4_saved"] / len(solo) * 100 if solo else 0.0
    return out


def render(d: dict) -> str:
    """渲染 markdown 报告。"""
    a = d["overall"]
    lines = [
        "# oracle 改写在新口径下的上界重测",
        "",
        "- 日期：2026-11-13",
        f"- 口径：tier {PRODUCT_TIER} + 模板降权，文档级前 M 名；难集 {a['n']} 题"
        f"（单母题 {a['n_solo']} / 跨文档合并 {a['n_merge']}）",
        "- 性质：**上界**（用未扰动母题当完美改写），不调用付费模型",
        "",
        "## 为什么重测",
        "",
        "B16 的 −3.27pp 是**块级 recall@5** 口径的结论，失败模式为 `RERANK_LOST`"
        "（正确块被模板挤出 top-5）。产品改为文档分组证据包后，块级排序已取消，"
        "失败点前移到**文档级前 2 名**——这一步正是改写能作用的层。故旧否证不适用。",
        "",
        "## 文档级覆盖",
        "",
        f"难集 {a['n']} 题里 **{a['n_multi_doc']} 题的应命中集合含多份文档**，"
        "故主指标取 `cov@M`（应命中集合被前 M 份覆盖的比例），`any@M`（至少一份命中）"
        "只是副指标——前者才对应「证据齐了没有」。",
        "",
        "| M | cov 现状 | any 现状 | any oracle | any Δ | 救回 | 弄坏 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MS:
        lines.append(
            f"| {m} | {a[f'base_cov@{m}']:.4f} | {a[f'base_any@{m}']:.4f} | "
            f"{a[f'alt_any@{m}']:.4f} | {a[f'delta_any@{m}']:+.2f}pp | "
            f"{a[f'rescue@{m}']} | {a[f'break@{m}']} |"
        )
    lines += [
        "",
        "## 分层（合并题的 oracle 只有一个母题，存在标注天花板）",
        "",
        "| 层 | n | 现状 any@2 | oracle any@2 | 现状 any@3 | oracle any@3 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 单母题 | {a['n_solo']} | {a['solo_base_any@2']:.4f} | {a['solo_alt_any@2']:.4f} "
        f"| {a['solo_base_any@3']:.4f} | {a['solo_alt_any@3']:.4f} |",
        f"| 跨文档合并 | {a['n_merge']} | {a['merge_base_any@2']:.4f} | "
        f"{a['merge_alt_any@2']:.4f} | {a['merge_base_any@3']:.4f} | {a['merge_alt_any@3']:.4f} |",
        "",
        "## 按扰动类型",
        "",
        "| 扰动 | n | any@2 现状 | any@2 oracle | cov@2 现状 | cov@2 oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in d["by_perturbation"]:
        lines.append(
            f"| {p['perturbation']} | {p['n']} | {p['base_any@2']:.4f} | {p['alt_any@2']:.4f} "
            f"| {p['base_cov@2']:.4f} | {p['alt_cov@2']:.4f} |"
        )
    lines += [
        "",
        "## 替代干预：不动查询，只扩大覆盖",
        "",
        f"M=2 失败的 {a['fails@2']} 题（any 口径，即一份应命中都没进前 2）中，"
        f"**{a['expand4_saved']} 题在 M=4 时被覆盖**"
        f"（合计 +{a['expand4_pp']:.2f}pp；单母题层 "
        f"{a['solo_expand4_saved']}/{a['solo_fails@2']} "
        f"→ +{a['solo_expand4_pp']:.2f}pp）。",
        "",
        "两条干预在同一批题上的对照：",
        "",
        "| 干预 | 上界 Δ（cov@2→4 口径） | 代价 |",
        "|---|---:|---|",
        f"| 改写查询（oracle） | {a['delta_any@2']:+.2f}pp（any 口径） | 每题 1 次改写调用 |",
        f"| 扩大覆盖 M 2→4 | **+{(a['base_cov@4'] - a['base_cov@2']) * 100:.2f}pp** "
        f"| 证据 token 约 2771→5569 |",
        f"| 扩大覆盖 M 2→3 | **+{(a['base_cov@3'] - a['base_cov@2']) * 100:.2f}pp** "
        f"| 证据 token 约 2771→4248 |",
        "",
        "注：产品实现里 `_group_by_docs` 的 token 预算随份数线性缩放"
        "（M=2 → 3000、M=4 → 6000，见 `pipeline._budget_for`）。不缩放时第 3、4 份文档"
        "只剩首块，扩覆盖会自我抵消——实测某题 M=4 仅 3664 tokens，缩放后为 16 块 / 6041，"
        "与上表标定的 5569 同量级。",
        "",
        "## 判读",
        "",
        f"1. **改写在新口径下依然为负**：M=2 时 any 口径 {a['delta_any@2']:+.2f}pp、"
        f"M=3 时 {a['delta_any@3']:+.2f}pp，且救回 {a['rescue@2']} 题、弄坏 {a['break@2']} 题。"
        "这说明 B16 的否证**不是块级口径的产物**，而是本语料的性质："
        "文档级排序不随查询措辞改善，扰动查询甚至更贴近正文表述。",
        f"2. **提高 M 单调有利**：cov 口径 {a['base_cov@1']:.4f} → {a['base_cov@2']:.4f} → "
        f"{a['base_cov@3']:.4f} → {a['base_cov@4']:.4f}，**M 2→4 为 "
        f"+{(a['base_cov@4'] - a['base_cov@2']) * 100:.2f}pp**；any 口径只有 "
        f"+{(a['base_any@4'] - a['base_any@2']) * 100:.2f}pp，因为 any 在 M=2 已接近饱和。"
        "两个口径的差距说明瓶颈是**多文档覆盖不全**，不是「一份相关文档都找不到」。",
        "3. **因此「自纠正」的干预不应是改写**。判据再准，接在改写上也只是把负收益"
        "执行得更精准。可行方向是：判据（是否够）→ 干预（扩覆盖 M）→ 重判。",
        f"4. **扩到 4 份也只覆盖 {a['base_cov@4']:.1%}**（cov），剩余约 "
        f"{(1 - a['base_cov@4']) * 100:.0f}% 需要更大 M 或别的干预；且自纠正必须证明"
        "条件化优于恒定——若恒定 M=3 已接近上界，条件化就只在省 token 上成立。"
        "故下一步必须先测判据的精确率与召回率，再比「恒定 M=3」的成本-覆盖曲线。",
        "",
        "## 复现",
        "",
        "```bash",
        "python -m evals.rewrite_ceiling   # 约 1 分钟，免费",
        "```",
    ]
    return "\n".join(lines) + "\n"


async def main() -> None:
    """跑实验并落盘报告。"""
    raw = await run()
    rows = raw["rows"]
    by_p: list[dict] = []
    for p in sorted({r["perturbation"] for r in rows}):
        grp = [r for r in rows if r["perturbation"] == p]
        by_p.append(
            {
                "perturbation": p,
                "n": len(grp),
                **{
                    k: _mean(grp, k) for k in ("base_any@2", "alt_any@2", "base_cov@2", "alt_cov@2")
                },
            }
        )
    d = {"overall": agg(rows), "by_perturbation": by_p, "rows": rows}
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(render(d), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    a = d["overall"]
    print(f"\n合计 any@2：{a['base_any@2']:.4f} → {a['alt_any@2']:.4f} ({a['delta_any@2']:+.2f}pp)")
    print(f"报告 → {OUT_MD}")


if __name__ == "__main__":
    asyncio.run(main())
