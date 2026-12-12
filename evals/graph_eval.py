"""生成侧评测 + 自纠正判据信号挖掘（**已停用**，仅保留分析函数供历史报告复算）。

> 2026-11-30 停用：本脚本复现的是已删除的五节点 `generate` 节点（把证据渲染进
> `answer.md` 的 user 段直接调模型）。`answer.md` 已精简为仅 system 段，再跑只会
> 丢掉证据、静默产出无效结果。`main()` 现在直接退出；端到端评测请用 `e2e_probe`。
> 历史报告 `graph_eval_*.json` 仍是有效证据，口径见下。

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

用法：
    python -m evals.graph_eval --reeval      # 仅复算已有报告的汇总，不调模型
（付费评测入口已停用，见下）
产出：data/eval/reports/graph_eval.md / .json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

import numpy as np

from src.agents.metrics import (
    bad_citations as _bad_citations,
)
from src.agents.metrics import (
    uncited_claims as _uncited_claims,
)
from src.infra import settings as C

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


def frozen_rule(r: dict[str, Any]) -> bool:
    """生成侧判据：模型自认证据不足 且 答案偏长。"""
    return bool(r["hedge"]) and int(r["answer_chars"]) > FROZEN_RULE_CHARS


def rule_confusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def summarize_quality(ok: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合生成质量指标；`ok` 为无 LLM 错误的行。"""
    n = len(ok)
    return {
        "citation_valid_rate": sum(r["citation_valid"] for r in ok) / n if n else 0,
        "mean_uncited_claims": float(np.mean([r["n_uncited_claims"] for r in ok])) if n else 0,
        "mean_cited_ratio": float(np.mean([r["cited_ratio"] for r in ok])) if n else 0,
        "hedge_rate": sum(r["hedge"] for r in ok) / n if n else 0,
        "mean_answer_chars": float(np.mean([r["answer_chars"] for r in ok])) if n else 0,
    }


def summarize_discrimination(ok: list[dict[str, Any]]) -> dict[str, Any]:
    """失败组与成功组在各信号上的均值差；用于判断信号有无判别力。"""
    failed = [r for r in ok if r["failed"]]
    good = [r for r in ok if not r["failed"]]
    keys = ("n_bad_citations", "n_uncited_claims", "cited_ratio", "n_citations", "hedge")
    out: dict[str, Any] = {}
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
    paths = sorted(
        p
        for p in C.REPORT_DIR.rglob("graph_eval_*.json")
        if not p.name.startswith("graph_eval_e2e_")
    )
    if not paths:
        print("没有找到 graph_eval_*.json（不含 e2e 报告）", file=sys.stderr)
        return 1
    for path in paths:
        d = json.loads(path.read_text(encoding="utf-8"))
        rows = d.get("rows") or []
        if not isinstance(rows, list) or not rows or "llm_error" not in rows[0]:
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


def gen_signals(answer: str, n_evidence: int) -> dict[str, Any]:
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


def main(argv: list[str] | None = None) -> int:
    """命令行入口：仅保留历史报告复算（`--reeval`）；在线评测请用 `evals.e2e_probe`。"""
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
    # 本脚本复现的是已删除的 generate 节点（模板渲染 user 段喂证据）。answer.md 现只有
    # system 段，继续跑只会把证据丢掉、静默产出无效结果；端到端评测请用 e2e_probe。
    raise SystemExit(
        "graph_eval 依赖已删除的 generate 节点模板（answer.md user 段），已停用；"
        "请改用 python -m evals.e2e_probe 走真实 agent 链路。"
    )


if __name__ == "__main__":
    raise SystemExit(main())
