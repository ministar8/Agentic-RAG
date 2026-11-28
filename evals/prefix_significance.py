"""对 query 前缀的增益做配对 bootstrap 显著性检验。

用法：python -m evals.prefix_significance
产出：data/eval/reports/prefix_significance.md
"""

from __future__ import annotations

import asyncio
import json

import numpy as np

from evals.metrics import EVAL_K as K
from evals.metrics import score_case
from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts
from src.ingestion.contract import load_chunks

ROUNDS = 5000


def per_case_recall(
    qvecs: np.ndarray, vectors: np.ndarray, chunks: list[dict], cases: list[dict]
) -> np.ndarray:
    """逐题算 recall，返回与 cases 一一对齐的数组。"""
    out = []
    for qv, case in zip(qvecs, cases):
        order = np.argsort(-(vectors @ qv))
        r, _, _ = score_case(order, chunks, case, K)
        out.append(r)
    return np.asarray(out, dtype=np.float64)


async def main() -> int:
    """命令行入口。"""
    _, chunks = load_chunks()
    client = await vs.get_async_client()
    vectors = await vs.adump_vectors(client)
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]

    print(f"编码两组 query（{len(cases)} 题 × 2）…")
    q_a = await aembed_texts([c["question"] for c in cases])
    q_b = await aembed_texts([C.QUERY_PREFIXES["instruction"] + c["question"] for c in cases])

    r_a = per_case_recall(q_a, vectors, chunks, cases)
    r_b = per_case_recall(q_b, vectors, chunks, cases)

    diff = r_b - r_a
    n = len(diff)
    rng = np.random.default_rng(7)
    boot = np.empty(ROUNDS)
    for i in range(ROUNDS):
        idx = rng.integers(0, n, n)
        boot[i] = diff[idx].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])

    # 按问题类型分组，看提升是否集中
    by_type: dict[str, list[float]] = {}
    for c, d in zip(cases, diff):
        by_type.setdefault(c["qtype"], []).append(float(d))

    lines = [
        "# 指令前缀显著性检验（B 指令前缀 vs A 裸查询）",
        "",
        f"- 样本：{n} 题，配对（同题、同索引，仅 query 编码不同）",
        f"- 方法：配对 bootstrap，{ROUNDS} 次重采样",
        f"- A 均值：{r_a.mean():.4f}",
        f"- B 均值：{r_b.mean():.4f}",
        f"- **差值：{diff.mean():+.4f}（{(hi - lo) / 2:.4f} 半宽）**",
        f"- **95% 置信区间：[{lo:+.4f}, {hi:+.4f}]**",
        f"- 判定：**{'显著' if lo > 0 else '不显著'}**"
        f"（{'区间不跨 0' if lo > 0 else '区间跨 0，差异可能是噪声'}）",
        "",
        "## 分问题类型的差值",
        "",
        "| 问题类型 | n | 差值 | 提升题数 | 下降题数 |",
        "|---|---|---|---|---|",
    ]
    for t, ds in by_type.items():
        up = sum(1 for x in ds if x > 1e-9)
        down = sum(1 for x in ds if x < -1e-9)
        lines.append(f"| {t} | {len(ds)} | {np.mean(ds):+.4f} | {up} | {down} |")

    lines += [
        "",
        "## 说明",
        "",
        "配对设计的意义：同一道题在两种编码下的 recall 直接相减，题目难度、语料难度这些"
        "共同因素被消掉，剩下的差异才可能归因到前缀本身。",
        "",
        "若分组里出现「提升与下降题数接近、但均值被少数题拉动」的情况，需要警惕——"
        "那说明结论不稳，应回到裸查询。",
        "",
    ]

    path = C.REPORT_DIR / "prefix_significance.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    print()
    print(f"A {r_a.mean():.4f}  B {r_b.mean():.4f}  Δ {diff.mean():+.4f}")
    print(f"95% CI [{lo:+.4f}, {hi:+.4f}]  → {'显著' if lo > 0 else '不显著'}")
    for t, ds in by_type.items():
        up = sum(1 for x in ds if x > 1e-9)
        down = sum(1 for x in ds if x < -1e-9)
        print(f"  {t:<12} Δ{np.mean(ds):+.4f}  升 {up} / 降 {down}")
    print(f"\n报告 → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
