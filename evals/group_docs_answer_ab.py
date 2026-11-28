"""group_docs=2 vs 4 答案质量配对评测（MiMo）。

固定同一份检索结果，只改证据包文档份数；生成用 mimo-v2.6-flash，
盲评用 mimo-v2.6-pro，以题库 `expected_answer` 为标准答案。
只做方向判读，不作显著性声明。

用法：python -m evals.group_docs_answer_ab --per-type 20
产出：data/eval/reports/group_docs_answer_ab.md / .json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from evals._legacy import assess, generate
from src.agents.metrics import bad_citations as _bad_citations
from src.infra.llm import get_chat_model
from src.retrieval.pipeline import (
    DOWNWEIGHT_LAM,
    PRODUCT_TIER,
    _budget_for,
    _group_by_docs,
    arun_chain,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "eval" / "benches" / "bench_450.jsonl"
OUT_MD = ROOT / "data" / "eval" / "reports" / "group_docs_answer_ab.md"
OUT_JSON = ROOT / "data" / "eval" / "reports" / "group_docs_answer_ab.json"

CHANNEL = "xiaomi"
GEN_MODEL = "mimo-v2.6-flash"
JUDGE_MODEL = "mimo-v2.6-pro"
SEED = 20261127
GROUP_BASE, GROUP_EXP = 2, 4
QTYPES = ("基础事实", "相似文档", "版本更新", "多跳检索", "逻辑推理与边界")

JUDGE_SYSTEM = """你是对公账户运营制度问答的评分员。
你会看到问题、标准答案、候选答案甲和候选答案乙。
只按事实正确性与完整性评分，不因为更长、格式更好或引用更多而加分。
标准答案里的关键事实是评分依据；候选答案补充了标准答案之外的正确细节不扣分，
但与标准答案冲突、漏掉核心事实、拒绝回答或答非所问要扣分。
分数：3=关键事实完整且无冲突；2=核心正确但有少量遗漏；1=只对一部分或有一处实质错误；0=主要错误/空答。
只输出 JSON，不要解释 JSON 之外的内容：
{"score甲": 0-3, "score乙": 0-3, "reason": "一句话理由"}
"""

JUDGE_USER = """问题：
{question}

标准答案：
{expected}

候选答案甲：
{answer_a}

候选答案乙：
{answer_b}
"""


def load_cases() -> list[dict]:
    """读取有标准答案的题目。"""
    rows = [json.loads(x) for x in BENCH.read_text(encoding="utf-8").splitlines() if x]
    return [r for r in rows if (r.get("expected_answer") or "").strip()]


def sample(cases: list[dict], per_type: int) -> list[dict]:
    """按题型分层抽样，固定 seed。"""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_type[c["qtype"]].append(c)
    rng = random.Random(SEED)
    picked: list[dict] = []
    for qtype in QTYPES:
        items = list(by_type[qtype])
        rng.shuffle(items)
        picked.extend(items[:per_type])
    picked.sort(key=lambda x: x["case_id"])
    return picked


async def _packs(question: str) -> tuple[dict, dict]:
    """同一次检索，生成 group=2 与 group=4 两个证据包。"""
    base = await arun_chain(
        question,
        tier=PRODUCT_TIER,
        top_k=5,
        measure=False,
        downweight_lam=DOWNWEIGHT_LAM,
    )
    return _group_by_docs(base, GROUP_BASE), _group_by_docs(base, GROUP_EXP)


async def _verdict(pack: dict, question: str, group: int) -> dict:
    """用产品启发式判据给出 sufficient，供生成节点决定是否降级标注。"""
    out = await assess(
        {
            "pack": pack,
            "attempts": 1,
            "question": question,
            "tried": [question],
            "group_docs": group,
        },
        {"configurable": {"max_attempts": 1, "assess_mode": "heuristic"}},
    )
    return out["verdict"]


async def _generate(pack: dict, verdict: dict, question: str) -> dict:
    """调用产品生成节点，返回答案与可观测字段。"""
    out = await generate(
        {
            "question": question,
            "pack": pack,
            "verdict": verdict,
            "attempts": 1,
            "turn": 1,
            "history": [],
        },
        {"configurable": {"channel_id": CHANNEL, "model": GEN_MODEL}},
    )
    answer = str(out.get("answer") or "")
    trace = (out.get("trace") or [{}])[0]
    detail = trace.get("detail") or {}
    return {
        "answer": answer,
        "status": out.get("status"),
        "n_evidence": len(pack.get("evidence") or []),
        "pack_tokens": (pack.get("stats") or {}).get("pack_tokens"),
        "n_docs": len(pack.get("sources") or []),
        "bad_citations": _bad_citations(answer, len(pack.get("evidence") or [])),
        "uncited": detail.get("uncited"),
        "chars": len(answer),
    }


def _parse_judge(content: str) -> dict:
    """从模型输出里取 JSON；失败时返回空分数并记录。"""
    text = content.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {"score_a": None, "score_b": None, "reason": "judge 输出无 JSON"}
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {"score_a": None, "score_b": None, "reason": "judge JSON 解析失败"}
    a, b = obj.get("score甲"), obj.get("score乙")
    if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a <= 3 or not 0 <= b <= 3:
        return {"score_a": None, "score_b": None, "reason": "judge 分数非法"}
    return {"score_a": a, "score_b": b, "reason": str(obj.get("reason") or "")}


async def _judge(question: str, expected: str, a: dict, b: dict, rng: random.Random) -> dict:
    """盲评两份答案；随机交换甲乙顺序以抵消位置偏差。"""
    swap = rng.random() < 0.5
    left, right = (b, a) if swap else (a, b)
    msgs = [
        SystemMessage(content=JUDGE_SYSTEM),
        HumanMessage(
            content=JUDGE_USER.format(
                question=question,
                expected=expected,
                answer_a=left["answer"],
                answer_b=right["answer"],
            )
        ),
    ]
    content = (await get_chat_model(CHANNEL, JUDGE_MODEL).ainvoke(msgs)).content
    out = _parse_judge(content if isinstance(content, str) else str(content or ""))
    if swap:
        out["score_a"], out["score_b"] = out["score_b"], out["score_a"]
    out["order"] = "乙甲" if swap else "甲乙"
    return out


async def run_case(case: dict) -> dict:
    """跑一题：检索一次、生成两包、盲评一次。"""
    q = case["question"]
    expected = case["expected_answer"]
    rng = random.Random(f"{SEED}:{case['case_id']}")
    p2, p4 = await _packs(q)
    v2, v4 = await _verdict(p2, q, GROUP_BASE), await _verdict(p4, q, GROUP_EXP)
    a2, a4 = await _generate(p2, v2, q), await _generate(p4, v4, q)
    try:
        judged = await _judge(q, expected, a2, a4, rng)
    except Exception as e:  # noqa: BLE001 - 单题判据失败不拖垮整批
        judged = {
            "score_a": None,
            "score_b": None,
            "reason": f"judge 调用失败：{type(e).__name__}: {e}",
            "order": "unknown",
        }
    return {
        "case_id": case["case_id"],
        "qtype": case["qtype"],
        "question": q,
        "expected": expected,
        "g2": a2,
        "g4": a4,
        "judge": judged,
        "g2_docs": list(dict.fromkeys(e["doc_id"] for e in p2.get("evidence") or [])),
        "g4_docs": list(dict.fromkeys(e["doc_id"] for e in p4.get("evidence") or [])),
        "changed_docs": (
            [e["doc_id"] for e in p2.get("evidence") or []]
            != [e["doc_id"] for e in p4.get("evidence") or []]
        ),
    }


def _agg(rows: list[dict]) -> dict:
    """汇总答案质量指标。"""
    scored = [r for r in rows if r["judge"]["score_a"] is not None]
    if not scored:
        return {"n": len(rows), "n_scored": 0}
    s2 = [r["judge"]["score_a"] for r in scored]
    s4 = [r["judge"]["score_b"] for r in scored]
    wins = sum(1 for r in scored if r["judge"]["score_b"] > r["judge"]["score_a"])
    losses = sum(1 for r in scored if r["judge"]["score_b"] < r["judge"]["score_a"])
    ties = len(scored) - wins - losses
    return {
        "n": len(rows),
        "n_scored": len(scored),
        "g2_mean": round(sum(s2) / len(s2), 3),
        "g4_mean": round(sum(s4) / len(s4), 3),
        "g2_exact3": sum(1 for x in s2 if x == 3) / len(s2),
        "g4_exact3": sum(1 for x in s4 if x == 3) / len(s4),
        "g2_zero": sum(1 for x in s2 if x == 0) / len(s2),
        "g4_zero": sum(1 for x in s4 if x == 0) / len(s4),
        "g4_wins": wins,
        "g4_losses": losses,
        "ties": ties,
        "g4_win_pp": (wins - losses) / len(scored) * 100,
        "changed_docs_n": sum(1 for r in rows if r["changed_docs"]),
        "g2_bad_cite": sum(1 for r in rows if r["g2"]["bad_citations"]),
        "g4_bad_cite": sum(1 for r in rows if r["g4"]["bad_citations"]),
        "g2_ok": sum(1 for r in rows if r["g2"]["status"] == "ok"),
        "g4_ok": sum(1 for r in rows if r["g4"]["status"] == "ok"),
        "g2_chars": round(sum(r["g2"]["chars"] for r in rows) / len(rows), 1),
        "g4_chars": round(sum(r["g4"]["chars"] for r in rows) / len(rows), 1),
        "g2_tokens": round(sum((r["g2"]["pack_tokens"] or 0) for r in rows) / len(rows), 1),
        "g4_tokens": round(sum((r["g4"]["pack_tokens"] or 0) for r in rows) / len(rows), 1),
    }


def summarize(rows: list[dict], per_type: int) -> dict:
    """总表 + 分题型。"""
    by_type: dict[str, dict] = {}
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[r["qtype"]].append(r)
    for qtype, items in buckets.items():
        by_type[qtype] = _agg(items)
    return {
        "n": len(rows),
        "per_type": per_type,
        "seed": SEED,
        "channel": CHANNEL,
        "gen_model": GEN_MODEL,
        "judge_model": JUDGE_MODEL,
        "overall": _agg(rows),
        "by_type": by_type,
    }


def render(s: dict) -> str:
    """渲染 Markdown。"""
    o = s["overall"]
    if not o.get("n_scored"):
        return (
            "# group_docs=2 vs 4 答案质量配对评测\n\n"
            f"- 题数：{s['n']}；没有有效盲评结果，检查模型调用与判据 JSON。\n"
        )
    g2_budget = _budget_for(GROUP_BASE)
    g4_budget = _budget_for(GROUP_EXP)
    g2_max = max((r["g2"]["pack_tokens"] or 0) for r in s["rows"])
    g4_max = max((r["g4"]["pack_tokens"] or 0) for r in s["rows"])
    g4_over = sum(1 for r in s["rows"] if (r["g4"]["pack_tokens"] or 0) > g4_budget)
    L = [
        "# group_docs=2 vs 4 答案质量配对评测",
        "",
        f"- 题数：{s['n']}，固定 seed {s['seed']}；五个题型各 {s['per_type']} 题",
        f"- 生成：`{s['channel']}/{s['gen_model']}`；盲评：`{s['judge_model']}`",
        "- 标准答案：题库 `expected_answer`；只做方向判读，不作显著性声明。",
        "",
        "## 总表",
        "",
        "| 指标 | group2 | group4 |",
        "|---|---:|---:|",
        f"| 平均评分（0–3） | {o['g2_mean']:.3f} | {o['g4_mean']:.3f} |",
        f"| 满分率 | {o['g2_exact3']:.1%} | {o['g4_exact3']:.1%} |",
        f"| 零分率 | {o['g2_zero']:.1%} | {o['g4_zero']:.1%} |",
        f"| 状态 ok | {o['g2_ok']}/{o['n']} | {o['g4_ok']}/{o['n']} |",
        f"| 引用越界题 | {o['g2_bad_cite']} | {o['g4_bad_cite']} |",
        f"| 平均答案字数 | {o['g2_chars']:.0f} | {o['g4_chars']:.0f} |",
        f"| 平均证据 tokens | {o['g2_tokens']:.0f} | {o['g4_tokens']:.0f} |",
        "",
        f"硬上限校验：group2 最大 {g2_max}/{g2_budget}，group4 最大 "
        f"{g4_max}/{g4_budget}；越界 {g4_over} 题。",
        "",
        f"group4 vs group2：胜 **{o['g4_wins']}** / 负 **{o['g4_losses']}** / 平 "
        f"**{o['ties']}**，净胜率 **{o['g4_win_pp']:+.1f}pp**。",
        f"证据文档集不同：{o['changed_docs_n']}/{o['n']} 题。",
        "",
        "## 分题型平均分",
        "",
        "| 题型 | n | group2 | group4 | 净胜率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for qtype, m in s["by_type"].items():
        if not m.get("n_scored"):
            continue
        L.append(
            f"| {qtype} | {m['n']} | {m['g2_mean']:.3f} | {m['g4_mean']:.3f} | "
            f"{m['g4_win_pp']:+.1f}pp |"
        )
    L += [
        "",
        "## 判读标准",
        "",
        "- group4 平均分至少高 0.20，且净胜率不低于 +10pp，才认为答案质量有真实收益；",
        "- 若平均分提升但 tokens 翻倍、净胜率不足 +10pp，则只算证据更多，不算答案更好；",
        f"- 本报告只覆盖 {s['n']} 题，结论用于决定是否进入产品默认，不作论文显著性结论。",
        "",
        "## 逐题差异（group4 胜/负）",
        "",
        "| case | 题型 | g2 分 | g4 分 | 差异 |",
        "|---|---:|---:|---:|---:|",
    ]
    diffs = [
        r
        for r in s["rows"]
        if r["judge"]["score_a"] is not None
        and r["judge"]["score_b"] is not None
        and r["judge"]["score_b"] != r["judge"]["score_a"]
    ]
    for r in diffs[:20]:
        L.append(
            f"| {r['case_id']} | {r['qtype']} | {r['judge']['score_a']} | "
            f"{r['judge']['score_b']} | {r['judge']['score_b'] - r['judge']['score_a']:+d} |"
        )
    if len(diffs) > 20:
        L.append(f"| … | 共 {len(diffs)} 题有差异，完整数据见 JSON | | | | |")
    L += ["", "## 复现", "", "```bash", "python -m evals.group_docs_answer_ab", "```"]
    return "\n".join(L) + "\n"


async def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser(
        description="group_docs 2 vs 4 答案质量配对评测（会产生 API 费用）"
    )
    ap.add_argument("--per-type", type=int, default=20, help="每个题型抽多少题")
    ap.add_argument("--workers", type=int, default=4, help="并发题数")
    ap.add_argument("--tag", default="", help="输出文件名后缀，例如 floor5")
    args = ap.parse_args()
    cases = sample(load_cases(), args.per_type)
    if not cases:
        print("没有可评测题目", file=sys.stderr)
        return 1
    # 信号量限并发：模型服务是共享资源，线程数换成协程数不能顺带放大并发。
    sem = asyncio.Semaphore(max(1, args.workers))

    async def one(case: dict) -> dict:
        async with sem:
            return await run_case(case)

    rows = []
    tasks = {asyncio.create_task(one(c)): c for c in cases}
    for i, t in enumerate(asyncio.as_completed(tasks), 1):
        case = tasks[t]
        print(f"  {i}/{len(cases)} {case['case_id']}", file=sys.stderr, flush=True)
        rows.append(await t)
    rows.sort(key=lambda r: r["case_id"])
    s = summarize(rows, args.per_type)
    s["rows"] = rows
    s["tag"] = args.tag
    suffix = f"_{args.tag}" if args.tag else ""
    out_md = OUT_MD.with_name(OUT_MD.stem + suffix + OUT_MD.suffix)
    out_json = OUT_JSON.with_name(OUT_JSON.stem + suffix + OUT_JSON.suffix)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render(s), encoding="utf-8", newline="\n")
    out_json.write_text(
        json.dumps(s, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    o = s["overall"]
    print(
        f"\ngroup2 {o['g2_mean']:.3f} vs group4 {o['g4_mean']:.3f}；"
        f"净胜 {o['g4_wins']}-{o['g4_losses']}（{o['g4_win_pp']:+.1f}pp）"
    )
    print(f"报告 → {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
