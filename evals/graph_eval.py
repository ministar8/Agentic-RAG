"""生成侧评测 + 自纠正判据信号挖掘（填补此前被引用却缺失的 graph_eval）。

两个目的，即使判据不成立也有交付：
1. **生成侧质量评测**：引用合法率、无引用断言率、 hedging 率——此前完全空白。
2. **判据信号挖掘**：检索侧信号已证明无力（见 assess_criterion.md，相关度分数
   方向相反），本脚本检验**生成侧**信号能否判别检索失败。

口径要点：
- 用**生产提示词**（`prompts/answer.md`）与**生产证据渲染**（`tools.agent_tools.render_evidence`），
  不另写变体，否则评的不是真实链路。
- 不跑图：直接调模型，隔离生成质量，避免 stub 与 checkpointer 干扰。
- 标签仍是检索侧 `recall@5`（应命中文档是否进 top-5）。**注意二者不等价**：
  检索命中但模型没用好 → 误报；检索没命中但模型引用模板块编出看似有据的答案 → 漏检。
  后者正是本语料的主要失败模式，故生成侧信号也可能无力，这是本实验要检验的。

用法（**会产生 API 费用，必须显式指定渠道与模型**）：
    python -m evals.graph_eval --channel-id xiaomi --model mimo-v2.6-flash --limit 10
产出：data/eval/reports/graph_eval.md / .json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time

import numpy as np

from evals.metrics import EVAL_K, score_case
from src.agents.metrics import (
    bad_citations as _bad_citations,
)
from src.agents.metrics import (
    uncited_claims as _uncited_claims,
)
from src.infra import settings as C
from src.infra.llm import LLMError, build_chat_model
from src.ingestion.contract import load_chunks
from src.prompts import load as load_prompt
from src.retrieval.chain import aretrieve
from src.tools.agent_tools import render_evidence as _render_evidence

# 模型自认证据不足的表述（hedging）。命中说明它意识到答不了，是候选判据信号。
_HEDGE_RE = re.compile(
    r"证据不足|无法确定|无法确认|未提及|没有提及|未覆盖|资料未|无法回答|不足以|缺少|未说明|找不到"
)

# **冻结判据**：在 20 题开发集（每类前 5 题）上标定，阈值 950 字。
# 留出验证与后续接线**一律沿用此值，不得再按验证数据调整**，否则就是过拟合。
# 开发集表现：触发 6/20、精确率 83.3%、5 个失败全命中（样本小，检出率 CI 约 [48%,100%]）。
FROZEN_RULE_CHARS = 950

# 引用与句子脱位：句号之后紧跟引用（`…顶替。[1][3]`），或引用独占一行（`…证书。\n\n[1]`）。
_TAIL_CITE = re.compile(r"([。！？；])([ \t]*)((?:\[\d{1,3}\])+)")
_ONLY_CITE = re.compile(r"^[ \t]*(?:\[\d{1,3}\][ \t]*)+$")


def _attach_citations(answer: str) -> str:
    r"""把脱离句子的引用标记归属回前一句，仅用于算覆盖率。

    模型的两种写法会让引用与句子在切分后分离：句号之后紧跟引用、引用独占一行。
    原实现按 `[。！？；\\n]` 切句，这些片段以 `[` 开头，被当作「依据清单行」排除，
    于是**引用连同它所标注的句子一起从分母里消失**，覆盖率被系统性低估。
    实测 80 题留出集：旧口径 0.391、新口径 0.600（+20.9pp），36/80 题的比值改变。
    本函数只调整标记位置，不改变引用合法性判定（那仍走生产的 `_bad_citations`）。
    """
    text = _TAIL_CITE.sub(r"\3\1\2", answer or "")
    merged: list[str] = []
    for line in text.split("\n"):
        if merged and _ONLY_CITE.match(line):
            merged[-1] += line.strip()
        else:
            merged.append(line)
    return "\n".join(merged)


def frozen_rule(r: dict) -> bool:
    """生成侧判据：模型自认证据不足 且 答案偏长。"""
    return bool(r["hedge"]) and r["answer_chars"] > FROZEN_RULE_CHARS


def rule_confusion(rows: list[dict]) -> dict:
    """把冻结规则当「检索失败」检测器，算混淆矩阵与比率。"""
    ok = [r for r in rows if not r["llm_error"]]
    tp = sum(1 for r in ok if frozen_rule(r) and r["failed"])
    fp = sum(1 for r in ok if frozen_rule(r) and not r["failed"])
    fn = sum(1 for r in ok if not frozen_rule(r) and r["failed"])
    tn = sum(1 for r in ok if not frozen_rule(r) and not r["failed"])
    n = tp + fp
    return {
        "rule": f"hedge AND answer_chars > {FROZEN_RULE_CHARS}",
        "n_evaluated": len(ok),
        "n_failed": tp + fn,
        "triggered": n,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "trigger_rate": n / len(ok) if ok else 0.0,
        "precision": tp / n if n else 0.0,
        "detection_rate": tp / (tp + fn) if (tp + fn) else 0.0,
        "base_failure_rate": (tp + fn) / len(ok) if ok else 0.0,
    }


def summarize_quality(ok: list[dict]) -> dict:
    """聚合生成质量指标；`ok` 为无 LLM 错误的行。"""
    n = len(ok)
    return {
        "citation_valid_rate": sum(r["citation_valid"] for r in ok) / n if n else 0,
        "mean_uncited_claims": float(np.mean([r["n_uncited_claims"] for r in ok])) if n else 0,
        "mean_cited_ratio": float(np.mean([r["cited_ratio"] for r in ok])) if n else 0,
        "hedge_rate": sum(r["hedge"] for r in ok) / n if n else 0,
        "mean_answer_chars": float(np.mean([r["answer_chars"] for r in ok])) if n else 0,
    }


def summarize_discrimination(ok: list[dict]) -> dict:
    """失败组与成功组在各信号上的均值差；用于判断信号有无判别力。"""
    failed = [r for r in ok if r["failed"]]
    good = [r for r in ok if not r["failed"]]
    keys = ("n_bad_citations", "n_uncited_claims", "cited_ratio", "n_citations", "hedge")
    out: dict = {}
    for k in (*keys, "answer_chars"):
        out[k] = {
            "failed_mean": float(np.mean([r[k] for r in failed])) if failed else None,
            "success_mean": float(np.mean([r[k] for r in good])) if good else None,
        }
    return out


def reeval_reports() -> int:
    """用当前口径重算已有报告的覆盖率，**不调模型、不产生费用**。

    旧口径的聚合值整体存进 `quality_outdated`，让「改口径」这件事可追溯；
    逐行明细直接覆盖，因为 `cited_ratio` 就是被修正的那个量。
    """
    paths = sorted(C.REPORT_DIR.glob("graph_eval_*.json"))
    if not paths:
        print("没有找到 graph_eval_*.json", file=sys.stderr)
        return 1
    for path in paths:
        d = json.loads(path.read_text(encoding="utf-8"))
        rows = d.get("rows") or []
        if not rows:
            continue
        before = float(d.get("quality", {}).get("mean_cited_ratio") or 0)
        d.setdefault("quality_outdated", d.get("quality"))
        for r in rows:
            if r.get("llm_error"):
                continue
            r.update(gen_signals(r.get("answer") or "", int(r.get("n_evidence") or 0)))
        ok = [r for r in rows if not r["llm_error"]]
        d["quality"] = summarize_quality(ok)
        d["discrimination"] = summarize_discrimination(ok)
        d["frozen_rule"] = rule_confusion(rows)
        after = float(d["quality"]["mean_cited_ratio"])
        changed = sum(1 for r in ok if (r.get("cited_ratio") or 0) > 0)
        path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print(
            f"{path.name}: cited_ratio {before:.3f} → {after:.3f}（{after - before:+.3f}），"
            f"有引用的题 {changed}/{len(ok)}",
            file=sys.stderr,
        )
    return 0


def gen_signals(answer: str, n_evidence: int) -> dict:
    """从答案文本算生成侧信号。

    **覆盖率按句切分，不含逗号**：提示词只要求「每条结论后标注引用」，
    而一个结论句内部常有逗号，按逗号切会把同一句拆成多片、只有末片带引用，
    分母被灌水（实测 20 题：含逗号 27.0% vs 按句 46.9%）。
    另排除小标题与依据清单行——它们本就不需要引用。

    `n_uncited_claims` 沿用生产的靶向抽检，**已知偏噪**：它按逗号切以抓
    「依据[1]，还应…」这类后半句无据的情况，代价是把已引用整句的碎片
    与过渡语也算进来（实测 27.3% 属此类）。故它与覆盖率分开报，不混为一谈。

    `cited_ratio` 的分母只算实质句，且先经 `_attach_citations` 把脱位引用归位——
    否则「引用写在句号后 / 独占一行」会让引用连带整句一起被排除，实测低估约 21pp。
    """
    bad = _bad_citations(answer, n_evidence)
    uncited = _uncited_claims(answer, max_items=1000)
    lines = [s.strip() for s in re.split(r"[。！？；\n]", _attach_citations(answer)) if s.strip()]
    # 小标题（**结论** / # 开头）与依据清单行（- [1] …）不计入覆盖率分母
    substantive = [
        s for s in lines if not s.startswith(("#", "**", "- [", "* [", "[")) and len(s) > 6
    ]
    cited = sum(1 for s in substantive if re.search(r"\[\d{1,3}\]", s))
    cites = re.findall(r"\[(\d{1,3})\]", answer or "")
    return {
        "n_bad_citations": len(bad),
        "citation_valid": not bad,
        "n_uncited_claims": len(uncited),
        "n_sentences": len(substantive),
        "cited_ratio": cited / len(substantive) if substantive else 0.0,
        "n_uncited_sentences": len(substantive) - cited,
        "n_citations": len(cites),
        "n_distinct_citations": len(set(cites)),
        "hedge": bool(_HEDGE_RE.search(answer or "")),
        "answer_chars": len(answer or ""),
    }


async def main(argv: list[str] | None = None) -> int:
    """命令行入口：逐题检索 + 真实模型生成，采集质量指标与判据信号。"""
    ap = argparse.ArgumentParser(description="生成侧评测（会产生 API 费用）")
    ap.add_argument("--channel-id", default=None, help="模型渠道，如 xiaomi / deepseek / aliyun")
    ap.add_argument("--model", default=None, help="白名单内的 API 模型名")
    ap.add_argument(
        "--reeval",
        action="store_true",
        help="不调模型：用当前覆盖率口径重算已有 graph_eval_*.json，旧值存入 quality_outdated",
    )
    ap.add_argument("--limit", type=int, default=10, help="题数上限（控制花费），默认 10")
    ap.add_argument("--bench", choices=["hard", "450"], default="hard")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument(
        "--group-docs",
        type=int,
        default=None,
        help="文档分组数；默认跟随产品，传 0 复现旧口径。两种口径指标不可直接比较。",
    )
    ap.add_argument(
        "--per-type",
        type=int,
        default=0,
        help="分层抽样：每种扰动类型取 N 题（仅 hard 库）。难集按类型排序，"
        "连续切片会全落在同一类型上造成抽样偏差，故信号挖掘应用本选项。",
    )
    ap.add_argument(
        "--per-type-offset",
        type=int,
        default=0,
        help="分层抽样时每种类型先跳过 N 题。用于留出验证：开发集取每类前 5 题，"
        "验证集用 --per-type 20 --per-type-offset 5 取每类第 6–25 题，两者不重叠。",
    )
    args = ap.parse_args(argv)

    if args.reeval:
        return reeval_reports()
    if not args.channel_id or not args.model:
        ap.error("--channel-id 与 --model 必填（--reeval 除外）")

    model = build_chat_model(args.channel_id, args.model)
    print(f"模型 {args.channel_id}/{args.model}（{_llm_type(model)}）", file=sys.stderr)

    _, chunks = load_chunks()
    idx_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    path = C.BENCH_HARD if args.bench == "hard" else C.BENCH
    all_cases = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.per_type > 0:
        by_type: dict[str, list[dict]] = {}
        for c in all_cases:
            by_type.setdefault(c.get("perturbation", c.get("qtype", "")), []).append(c)
        cases = [
            c
            for group in by_type.values()
            for c in group[args.per_type_offset : args.per_type_offset + args.per_type]
        ]
        sample = f"strat{args.per_type}skip{args.per_type_offset}"
        print(
            f"分层抽样：{ {k: min(len(v), args.per_type) for k, v in by_type.items()} }",
            file=sys.stderr,
        )
    else:
        cases = all_cases[args.offset : args.offset + args.limit]
        sample = f"n{len(cases)}o{args.offset}"
    print(f"题库 {path.name}，取 {len(cases)} 题", file=sys.stderr)

    template = load_prompt("answer")
    rows = []
    t0 = time.perf_counter()
    for i, case in enumerate(cases, 1):
        pack = await aretrieve(case["question"], top_k=EVAL_K, group_docs=args.group_docs)
        ev = pack["evidence"]
        # 用与生产 generate 节点完全一致的渲染与提示词
        msgs = template.format_messages(
            question=case["question"],
            history="（无）",
            evidence=_render_evidence(ev),
            degraded_note="",
        )
        rec = {
            "case_id": case.get("case_id"),
            "perturbation": case.get("perturbation", ""),
            "qtype": case.get("qtype", ""),
            "n_evidence": len(ev),
        }
        try:
            answer = (await model.ainvoke(msgs)).content.strip()
            rec["answer"] = answer
            rec.update(gen_signals(answer, len(ev)))
            rec["llm_error"] = None
        except LLMError as e:
            rec["answer"] = ""
            rec.update(gen_signals("", len(ev)))
            rec["llm_error"] = str(e)[:200]
        # 检索侧标签：把 evidence 的 chunk_id 映射回块序算 recall
        order = np.array(
            [idx_of[e["chunk_id"]] for e in ev if e.get("chunk_id") in idx_of], dtype=np.int64
        )
        r, s, m = score_case(order, chunks, case, EVAL_K)
        rec.update({"recall": r, "strict": s, "mrr": m, "failed": r < 1.0})
        rows.append(rec)
        print(
            f"  {i}/{len(cases)} {rec['case_id']} recall={r:.2f} "
            f"bad={rec['n_bad_citations']} uncited={rec['n_uncited_claims']} "
            f"hedge={rec['hedge']} err={bool(rec['llm_error'])}",
            file=sys.stderr,
            flush=True,
        )

    ok = [r for r in rows if not r["llm_error"]]
    out = {
        "channel_id": args.channel_id,
        "model": args.model,
        "bench": str(path),
        "sample": sample,
        "n_cases": len(rows),
        "n_llm_error": len(rows) - len(ok),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "quality": summarize_quality(ok),
        "discrimination": summarize_discrimination(ok),
        "frozen_rule": rule_confusion(rows),
        "by_perturbation": {
            p: {
                "n": len(g),
                "n_failed": sum(r["failed"] for r in g),
                "hedge_rate": sum(r["hedge"] for r in g) / len(g),
                "mean_chars": float(np.mean([r["answer_chars"] for r in g])),
                "rule_triggered": sum(frozen_rule(r) for r in g),
            }
            for p in sorted({r["perturbation"] for r in rows if r["perturbation"]})
            for g in [[r for r in rows if r["perturbation"] == p]]
        },
        "rows": rows,
    }
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"graph_eval_{args.channel_id}_{args.model}_{sample}".replace("/", "_")
    C.REPORT_DIR.joinpath(f"{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\n明细 → {C.REPORT_DIR / (tag + '.json')}（{out['elapsed_s']}s）", file=sys.stderr)
    print(json.dumps(out["quality"], ensure_ascii=False, indent=1), file=sys.stderr)
    print(json.dumps(out["discrimination"], ensure_ascii=False, indent=1), file=sys.stderr)
    print(
        "冻结判据:", json.dumps(out["frozen_rule"], ensure_ascii=False, indent=1), file=sys.stderr
    )
    return 0


def _llm_type(model: object) -> str:
    """取模型类型标识，仅用于日志。"""
    return str(getattr(model, "_llm_type", type(model).__name__))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
