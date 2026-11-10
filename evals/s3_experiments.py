"""S3 对照实验：query 前缀、向量维度、分数分布。

对应 docs/08-向量化与索引设计.md 第 6 节的 V2 / V3 / V4 / V5 / V7。

三组实验共享同一份索引——**索引只建一次，passage 侧完全不动**，唯一的变量分别是
query 前缀、向量截断维度、以及被观测的分数。这样对照才干净。

用法：python -m evals.s3_experiments
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict

import numpy as np

from src.core import config as C
from src.core.clients import embed_texts
from src.ingestion.indexer import load_chunks

K = 5


# ------------------------------------------------------------------ 指标
def score_case(order: np.ndarray, chunks: list[dict], case: dict, k: int = K) -> tuple[float, int, float]:
    """返回 (doc_recall@k, strict_hit@k, mrr@k)。

    用文档级召回而不是命中率：450 题里 398 条是多目标（应命中 1–4 份），
    用 hit@k 会把多跳题的结论吃掉。
    """
    expected = set(case["expected_doc_ids"])
    top = order[:k]

    got: list[str] = []
    for i in top:
        d = chunks[i]["doc_id"]
        if d not in got:
            got.append(d)

    recall = len(expected & set(got)) / len(expected) if expected else 0.0
    strict = 1 if expected <= set(got) else 0

    mrr = 0.0
    for rank, i in enumerate(top, 1):
        if chunks[i]["doc_id"] in expected:
            mrr = 1.0 / rank
            break

    return recall, strict, mrr


def evaluate(
    qvecs: np.ndarray,
    vectors: np.ndarray,
    chunks: list[dict],
    cases: list[dict],
    dedup: bool = False,
    k: int = K,
) -> dict:
    """跑全量 450 题。dedup=True 时同 dup_group 只保留分数最高的那条。"""
    per_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    latencies: list[float] = []

    for qv, case in zip(qvecs, cases):
        t0 = time.perf_counter()
        scores = vectors @ qv
        order = np.argsort(-scores)

        if dedup:
            seen: set[str] = set()
            kept: list[int] = []
            for i in order:
                g = chunks[i]["dup_group"]
                if g:
                    if g in seen:
                        continue
                    seen.add(g)
                kept.append(i)
                if len(kept) >= k:
                    break
            order = np.asarray(kept)
        latencies.append((time.perf_counter() - t0) * 1000)

        r, s, m = score_case(order, chunks, case, k)
        per_type[case["qtype"]].append((r, s, m))

    def agg(rows: list[tuple[float, int, float]]) -> dict:
        return {
            "n": len(rows),
            "recall": sum(x[0] for x in rows) / len(rows),
            "strict": sum(x[1] for x in rows) / len(rows),
            "mrr": sum(x[2] for x in rows) / len(rows),
        }

    overall = agg([x for rows in per_type.values() for x in rows])
    overall["latency_p50"] = statistics.median(latencies)
    overall["by_type"] = {t: agg(rows) for t, rows in per_type.items()}
    return overall


# ------------------------------------------------------------------ 主流程
def main() -> int:
    meta, chunks = load_chunks()
    chunks = [c for c in chunks]
    vectors = np.load(C.VECTORS)
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]

    print(f"索引 {vectors.shape}，评测 {len(cases)} 题")

    # ---- V3：三组 query 前缀（唯一变量是前缀，索引不变）----
    prefix_results: dict[str, dict] = {}
    for mode in ("", "instruction", "short"):
        label = {"": "A 裸查询", "instruction": "B 指令前缀", "short": "C 短前缀"}[mode]
        texts = [C.QUERY_PREFIXES[mode] + c["question"] for c in cases]
        print(f"编码 {label} …")
        qv = embed_texts(texts)
        prefix_results[label] = evaluate(qv, vectors, chunks, cases)
        r = prefix_results[label]
        print(f"  → recall@5 {r['recall']:.4f}  strict {r['strict']:.4f}  mrr {r['mrr']:.4f}")

    # ---- V4：维度截断（用 A 组 query，索引与 query 同时截断并重新归一化）----
    dim_results: dict[int, dict] = {}
    base_texts = [c["question"] for c in cases]
    base_qv = embed_texts(base_texts)
    for dim in (1024, 512, 256):
        v = vectors[:, :dim]
        q = base_qv[:, :dim]
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        dim_results[dim] = evaluate(q, v, chunks, cases)
        r = dim_results[dim]
        print(f"  dim={dim:>4} → recall@5 {r['recall']:.4f}  mrr {r['mrr']:.4f}")

    # ---- V2：分数分布（正样本 / 同族干扰 / 全局负样本）----
    rng = np.random.default_rng(42)
    fam_of = {c["doc_id"]: c.get("family", "") for c in chunks}
    doc_of = [c["doc_id"] for c in chunks]
    pos_scores: list[float] = []
    distractor_scores: list[float] = []
    neg_scores: list[float] = []

    for qv, case in zip(base_qv, cases):
        scores = vectors @ qv
        expected = set(case["expected_doc_ids"])
        fams = {fam_of.get(d, "") for d in expected} - {""}

        for i, s in enumerate(scores):
            if doc_of[i] in expected:
                pos_scores.append(float(s))
            elif fam_of.get(doc_of[i], "") in fams:
                distractor_scores.append(float(s))
        for i in rng.choice(len(chunks), 5, replace=False):
            if doc_of[i] not in expected:
                neg_scores.append(float(scores[i]))

    def pct(xs: list[float], p: float) -> float:
        return float(np.percentile(xs, p)) if xs else float("nan")

    dist = {
        "pos": {"n": len(pos_scores), "p25": pct(pos_scores, 25), "p50": pct(pos_scores, 50), "p75": pct(pos_scores, 75)},
        "distractor": {"n": len(distractor_scores), "p25": pct(distractor_scores, 25), "p50": pct(distractor_scores, 50), "p75": pct(distractor_scores, 75)},
        "neg": {"n": len(neg_scores), "p25": pct(neg_scores, 25), "p50": pct(neg_scores, 50), "p75": pct(neg_scores, 75)},
    }

    # ---- 附赠：组内去重的影响（S5 设计点的前置证据）----
    dedup_result = evaluate(base_qv, vectors, chunks, cases, dedup=True)

    # ---- 落盘 ----
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "k": K,
        "n_cases": len(cases),
        "index": {"count": int(vectors.shape[0]), "dim": int(vectors.shape[1])},
        "prefix": prefix_results,
        "dim": {str(k): v for k, v in dim_results.items()},
        "score_dist": dist,
        "dedup": dedup_result,
    }
    path = C.EVAL_DIR / "s3_experiments.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 报告 ----
    L = [
        "# S3 对照实验报告",
        "",
        f"- 索引：{vectors.shape[0]} 块 × {vectors.shape[1]} 维",
        f"- 评测：{len(cases)} 题，k={K}",
        "- 主指标 `doc_recall@5`：前 5 块覆盖的文档中，命中应命中文档的比例",
        "",
        "## V3 query 前缀（索引不变，只改 query 编码）",
        "",
        "| 方案 | recall@5 | strict@5 | MRR | 延迟 p50 |",
        "|---|---|---|---|---|",
    ]
    for label, r in prefix_results.items():
        L.append(f"| {label} | **{r['recall']:.4f}** | {r['strict']:.4f} | {r['mrr']:.4f} | {r['latency_p50']:.2f} ms |")

    L += ["", "### 分问题类型", "", "| 方案 | " + " | ".join(next(iter(prefix_results.values()))["by_type"].keys()) + " |"]
    L.append("|---" * (len(next(iter(prefix_results.values()))["by_type"])) + "|---|")
    for label, r in prefix_results.items():
        cells = " | ".join(f"{t['recall']:.3f}" for t in r["by_type"].values())
        L.append(f"| {label} | {cells} |")

    L += ["", "## V4 向量维度截断", "", "| 维度 | recall@5 | strict@5 | MRR |", "|---|---|---|---|"]
    for dim, r in dim_results.items():
        L.append(f"| {dim} | **{r['recall']:.4f}** | {r['strict']:.4f} | {r['mrr']:.4f} |")

    L += ["", "## V2 分数分布", "", "| 组 | n | p25 | p50 | p75 |", "|---|---|---|---|---|"]
    for name, d in dist.items():
        L.append(f"| {name} | {d['n']} | {d['p25']:.4f} | {d['p50']:.4f} | {d['p75']:.4f} |")

    L += [
        "",
        "## 附：组内去重的影响",
        "",
        "| 方案 | recall@5 | strict@5 | MRR |",
        "|---|---|---|---|",
        f"| 不去重（基线） | {prefix_results['A 裸查询']['recall']:.4f} | {prefix_results['A 裸查询']['strict']:.4f} | {prefix_results['A 裸查询']['mrr']:.4f} |",
        f"| 同 dup_group 去重 | **{dedup_result['recall']:.4f}** | {dedup_result['strict']:.4f} | {dedup_result['mrr']:.4f} |",
        "",
    ]
    (C.EVAL_DIR / "s3_experiments.md").write_text("\n".join(L), encoding="utf-8")

    print()
    print(f"报告 → {C.EVAL_DIR / 's3_experiments.md'}")
    print(f"数据 → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
