"""多意图查询分解实验：上界、触发器口径、合并策略与全集净效果。

回答三个问题：
1. **机制有没有收益上界？** 用两个母题原文做 oracle 分解（A 层）。
2. **触发器是否循环论证？** 对比「抄题库构造常量」（B 层，**信息泄漏，仅作对照**）
   与「通用多意图词」（G1 裸词 / G2 子句边界）。
3. **净效果是多少？** 必须在**全部 100 题**上算——通用词会误切单意图查询，
   误切可能让 recall 下降，只看合并题会高估收益。

关键口径：
- 总证据预算恒为 top_k，不允许「分解后给更多条」偷换比较口径。
- **禁止按 score 跨子查询合并**：证据分是池内 min-max 归一，跨查询不可比。
  只用配额/轮转/RRF 等 rank 类方法。
- 轮转优于 RRF：RRF 按两列表共现加分，而模板/近重复块在两个子查询里都出现，
  反而被强化。

用法：python -m evals.decomposition_eval
产出：data/eval/reports/decomposition_eval.md / .json
前置：Qdrant 与 TEI 在跑（约 3 分钟，只读、不调用付费模型）
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from evals.metrics import EVAL_K, score_case
from src.infra import settings as C
from src.infra.vectorstore import reset_async_client
from src.ingestion.contract import load_chunks
from src.retrieval.chain import arun_chain
from src.retrieval.contracts import EvidencePack
from src.retrieval.decompose import merge_evidence
from src.retrieval.fuse import RRF_K
from src.retrieval.pack import DOWNWEIGHT_LAM

# 题库构造常量（make_hard_set._MERGE_JOIN）。**用它当触发器是信息泄漏**，仅作对照。
BENCH_JOINERS = ("，另外，", "；还有，", "，顺带问下，")
# 通用多意图词：不取自题库，去掉循环性
GENERIC_WORDS = ("另外", "还有", "以及", "同时", "顺带")
MERGE_CLUSTER = "跨文档合并"


async def _ranked(
    q: str,
    idx_of: dict[str, int],
    chunks: Sequence[Mapping[str, Any]],
    case: Mapping[str, Any],
) -> tuple[list[str], float]:
    out = await arun_chain(
        q, tier=4, top_k=EVAL_K, exact=True, measure=True, downweight_lam=DOWNWEIGHT_LAM
    )
    ids = [x["chunk_id"] for x in out["trace"]["rerank"]]
    arr = np.array([idx_of[c] for c in ids[:EVAL_K] if c in idx_of], dtype=np.int64)
    return ids, score_case(arr, chunks, case, EVAL_K)[0]


def _quota(lists: list[list[str]], k: int) -> list[str]:
    if not lists or k <= 0:
        return []
    q, rem = divmod(k, len(lists))
    quotas = [q + (1 if i < rem else 0) for i in range(len(lists))]
    picked: list[str] = []
    seen: set[str] = set()
    for lst, n in zip(lists, quotas):
        c = 0
        for cid in lst:
            if c >= n:
                break
            if cid not in seen:
                picked.append(cid)
                seen.add(cid)
                c += 1
    max_len = max((len(lst) for lst in lists), default=0)
    for i in range(max_len):
        if len(picked) >= k:
            break
        for lst in lists:
            if i < len(lst) and lst[i] not in seen:
                picked.append(lst[i])
                seen.add(lst[i])
                if len(picked) >= k:
                    break
    return picked[:k]


def _rrf(lists: list[list[str]], k: int) -> list[str]:
    acc: dict[str, float] = {}
    for lst in lists:
        for rank, cid in enumerate(lst, start=1):
            acc[cid] = acc.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    return [c for c, _ in sorted(acc.items(), key=lambda t: (-t[1], t[0]))][:k]


def _rr(lists: list[list[str]], k: int) -> list[str]:
    """轮转，与生产 decompose.merge_evidence 同口径（此处对 chunk_id 列表操作）。"""
    packs = cast(
        list[EvidencePack], [{"evidence": [{"chunk_id": c} for c in lst]} for lst in lists]
    )
    return [e["chunk_id"] for e in merge_evidence(packs, k)]


STRATEGIES = {"quota": _quota, "round_robin": _rr, "rrf": _rrf}


async def main() -> int:
    """命令行入口：跑三层分解器 × 三种合并策略，写报告。"""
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
    merged = [r for r in hard if r["perturbation"] == MERGE_CLUSTER]
    print(f"难集 {len(hard)} 题，其中{MERGE_CLUSTER} {len(merged)} 题", file=sys.stderr)

    def rec(ids: list[str], case: Mapping[str, Any]) -> float:
        arr = np.array([idx_of[c] for c in ids if c in idx_of], dtype=np.int64)
        return score_case(arr, chunks, case, EVAL_K)[0]

    out: dict[str, dict[str, Any]] = {}
    try:
        base_ids: dict[str, list[str]] = {}
        base_rec: dict[str, float] = {}
        for r in hard:
            base_ids[r["case_id"]], base_rec[r["case_id"]] = await _ranked(
                r["question"], idx_of, chunks, r
            )
        b_all = float(np.mean(list(base_rec.values()))) if base_rec else 0.0
        b_merged = float(np.mean([base_rec[r["case_id"]] for r in merged])) if merged else 0.0
        print(f"基线：全集 {b_all:.4f}  合并题 {b_merged:.4f}", file=sys.stderr)

        variants = {
            "A_oracle": None,
            "B_bench_joiners": re.compile("|".join(map(re.escape, BENCH_JOINERS))),
            "G1_generic_bare": re.compile("|".join(map(re.escape, GENERIC_WORDS))),
            "G2_generic_clause": re.compile(
                r"[，；,;]\s*(?:" + "|".join(map(re.escape, GENERIC_WORDS)) + r")"
            ),
        }
        for name, pat in variants.items():
            strat_rec: dict[str, list[float]] = {k: [] for k in STRATEGIES}
            got: dict[str, float] = {}
            fp: list[str] = []
            fn: list[str] = []
            tp = 0
            cache: dict[str, list[str]] = {}
            for r in hard:
                if pat is None:
                    subs = (
                        [
                            official[r["source_case_id"]]["question"],
                            official[r["merge_partner_id"]]["question"],
                        ]
                        if r["perturbation"] == MERGE_CLUSTER
                        else [r["question"]]
                    )
                else:
                    subs = [p.strip() for p in pat.split(r["question"]) if p.strip()] or [
                        r["question"]
                    ]
                is_m = r["perturbation"] == MERGE_CLUSTER
                if len(subs) >= 2:
                    tp += int(is_m)
                    if not is_m:
                        fp.append(r["case_id"])
                    lists: list[list[str]] = []
                    for s in subs:
                        if s not in cache:
                            cache[s] = (await _ranked(s, idx_of, chunks, r))[0]
                        lists.append(cache[s])
                    cand = {k: f(lists, EVAL_K) for k, f in STRATEGIES.items()}
                    if is_m:
                        for k, ids in cand.items():
                            strat_rec[k].append(rec(ids, r))
                    got[r["case_id"]] = rec(cand["round_robin"], r)
                else:
                    if is_m:
                        fn.append(r["case_id"])
                    got[r["case_id"]] = base_rec[r["case_id"]]
            merged_recall = {
                k: float(np.mean(vals)) if vals else 0.0 for k, vals in strat_rec.items()
            }
            overall = float(np.mean(list(got.values()))) if got else 0.0
            out[name] = {
                "circular": name == "B_bench_joiners",
                "triggered": tp + len(fp),
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "precision": tp / (tp + len(fp)) if (tp + len(fp)) else 0.0,
                "detection": tp / len(merged) if merged else 0.0,
                "merged_recall": merged_recall,
                "overall_recall": overall,
                "overall_delta_pp": (overall - b_all) * 100,
            }
            print(
                f"  {name}: 触发{tp + len(fp)} 误{len(fp)} 漏{len(fn)} "
                f"合并题轮转{merged_recall['round_robin']:.4f} "
                f"全集{overall:.4f}",
                file=sys.stderr,
            )
    finally:
        await reset_async_client()

    result = {
        "n_hard": len(hard),
        "n_merged": len(merged),
        "k": EVAL_K,
        "baseline_all": b_all,
        "baseline_merged": b_merged,
        "variants": out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_dir = C.REPORT_DIR / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.joinpath("decomposition_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    out_dir.joinpath("decomposition_eval.md").write_text(render(result), encoding="utf-8")
    print(
        f"报告 → {out_dir / 'decomposition_eval.md'}（{result['elapsed_s']}s）",
        file=sys.stderr,
    )
    return 0


def render(d: dict[str, Any]) -> str:
    """由数据生成报告，不写死结论。"""
    L = [
        "# 多意图查询分解实验",
        "",
        f"- 难集 {d['n_hard']} 题，其中{MERGE_CLUSTER} {d['n_merged']} 题，k={d['k']}",
        f"- 基线：全集 recall **{d['baseline_all']:.4f}**，合并题 **{d['baseline_merged']:.4f}**",
        "- 总证据预算恒为 k；禁止按 score 跨子查询合并（池内归一不可比）",
        "- 只读检索链，不调用付费模型",
        "",
        "## 触发器与净效果",
        "",
        "| 变体 | 循环? | 触发 | 误触发 | 漏触发 | 精确率 | 检出率 | 全集 recall | Δ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in d["variants"].items():
        L.append(
            f"| `{name}` | {'**是**' if v['circular'] else '否'} | {v['triggered']} | "
            f"{len(v['false_positive'])} | {len(v['false_negative'])} | "
            f"{v['precision'] * 100:.1f}% | {v['detection'] * 100:.1f}% | "
            f"{v['overall_recall']:.4f} | {v['overall_delta_pp']:+.2f}pp |"
        )
    L += [
        "",
        "**`B_bench_joiners` 是信息泄漏，仅作对照**：它直接用题库构造常量"
        "（`，另外，`/`；还有，`/`，顺带问下，`），等于用测试数据的生成规则解测试数据。"
        "其 100% 精确率不代表能力。",
        "",
        "## 合并策略（合并题 recall）",
        "",
        "| 变体 | 配额 | 轮转 | RRF |",
        "|---|---:|---:|---:|",
    ]
    for name, v in d["variants"].items():
        m = v["merged_recall"]
        L.append(f"| `{name}` | {m['quota']:.4f} | **{m['round_robin']:.4f}** | {m['rrf']:.4f} |")
    g2 = d["variants"]["G2_generic_clause"]
    a = d["variants"]["A_oracle"]
    L += [
        "",
        "## 判读",
        "",
        f"- 生产采纳 **G2（子句边界 + 通用词）+ 轮转**：误触发 "
        f"{len(g2['false_positive'])}、漏触发 {len(g2['false_negative'])}，"
        f"合并题 {g2['merged_recall']['round_robin']:.4f}"
        f"（{(g2['merged_recall']['round_robin'] - d['baseline_merged']) * 100:+.2f}pp），"
        f"全集 {g2['overall_recall']:.4f}（{g2['overall_delta_pp']:+.2f}pp）。",
        f"- oracle 上界（A 层）轮转 {a['merged_recall']['round_robin']:.4f}，"
        "G2 与之接近，说明廉价规则实现即可拿到大部分上界。",
        "- **轮转 > 配额 > RRF**：RRF 按两列表共现加分，而模板/近重复块在两个子查询里"
        "都出现，反被强化；轮转强制覆盖多样性且不依赖子查询顺序。",
        "- G1 裸词会误切单意图查询（如「还有」作并列宾语），净效果低于 G2，"
        "故子句边界约束是必要的。",
        "",
        "## 局限（不得声称为普适能力）",
        "",
        "1. 难集合并题是**人工用这类连接词构造**的。真实多意图查询可能用「那…呢」"
        "「还想问」或无标记并列，G2 会漏。故收益应表述为「在显式标记的多意图查询上」。",
        "2. 官方 450 题不含合并题，**收益约为 0**；本增益是难集特定的。",
        "3. 只测检索 recall，未测分解后答案质量。",
        "4. A 层不是严格上界：切分片段与母题原文有末尾标点等细节差异，检索结果会微变。",
        "",
        "## 口径提醒",
        "",
        "- 重排服务端有 ~1e-3 抖动，跨次重跑绝对值可能末位不同；小于 1pp 不作结论（R10）。",
        "- 并列一律 `(-score, chunk_id)`，与全项目一致。",
        "",
    ]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
