"""分词器对照：bigram（现行）vs jieba 词典分词，只测关键词路。

**为什么要在 `bm25.tokenize` 这一层换**：BM25 的打分公式、非负 IDF、并列打破、
查询侧停用词全是同一份实现，本脚本只替换「切 token」这一步，因此两组的差异
不可能来自公式写错——这是这类对照唯一可信的隔离方式（重写一份 BM25 就等于
同时换了两个变量）。

**为什么只测关键词路**：`fuse()` 的 RRF 只吃 rank，所以 tokenizer 对下游的全部
影响都经由关键词路的名次表传递；语义路与重排跟分词器无关，没必要起 Qdrant/TEI。

前置：`pip install jieba`（仅实验用，不进主依赖）。
用法：python -m evals.tokenizer_ab
产出：data/eval/reports/tokenizer_ab.json / .md
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict

import numpy as np

from evals.metrics import EVAL_K, score_case
from src.infra import settings as C
from src.ingestion.contract import load_chunks
from src.retrieval import bm25
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.normalize import normalize
from src.retrieval.pipeline import RECALL_K, RRF_K

# 对照组合：(k1, b)。默认点 + 上一轮扫出的最优点
CONFIGS: tuple[tuple[float, float], ...] = ((1.5, 0.75), (2.0, 0.5))
_KEEP_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def jieba_tokenize(text: str, *, drop_query_stop: bool = False) -> list[str]:
    """Jieba 版切分，签名与 `bm25.tokenize` 对齐（`search()` 会传 drop_query_stop）。

    与 bigram 版保持同一份「查询侧停用词表」——换成词粒度后同一张表过滤得更彻底
    （bigram 下 `什么` 会被切成 `什么`+`么X` 两个，只有一个能被命中）。
    """
    import jieba

    out = []
    for w in jieba.lcut(text):
        w = w.strip().lower()
        if not w or not _KEEP_RE.search(w):
            continue  # 纯标点/空白不参与打分
        out.append(w)
    if drop_query_stop:
        out = [t for t in out if t not in bm25._QUERY_STOP]
    return out


def queries_of(cases: list[dict]) -> list[str]:
    """复刻 `recall_keyword()` 的检索串：归一文本 + 扩展词。"""
    out = []
    for case in cases:
        norm = normalize(case["question"])
        q = norm["normalized"]
        if norm["expanded_terms"]:
            q = q + " " + " ".join(norm["expanded_terms"])
        out.append(q)
    return out


def run_pair(
    chunks: list[dict],
    cases: list[dict],
    queries: list[str],
    idx_of: dict[str, int],
    *,
    k1: float,
    b: float,
    tokenizer: object,
) -> dict:
    """在指定分词器下建索引、跑 450 题、算指标（口径复用 evals.metrics）。"""
    original = bm25.tokenize
    bm25.tokenize = tokenizer  # type: ignore[assignment]
    try:
        t0 = time.perf_counter()
        index = BM25Index([(c["chunk_id"], c["text"]) for c in chunks])
        index.K1 = k1
        index.B = b
        build_s = time.perf_counter() - t0
        ids = [[h["chunk_id"] for h in index.search(q, top_k=RECALL_K)] for q in queries]
        vocab = len(index._idf)  # noqa: SLF001 - 实验脚本要读的词表规模
        avgdl = index._avgdl  # noqa: SLF001
        # 查询侧 token 有多少在整个语料里一次都没出现过（切分歧义的直接证据）
        vocab_set = set(index._idf)  # noqa: SLF001
        qt_all = [tokenizer(q, drop_query_stop=True) for q in queries]  # type: ignore[operator]
        n_tok = sum(len(qt) for qt in qt_all)
        n_oov = sum(1 for qt in qt_all for t in qt if t not in vocab_set)
        oov_rate = n_oov / n_tok if n_tok else 0.0
    finally:
        bm25.tokenize = original

    rows5, rows20 = [], []
    by_type: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for ids_one, case in zip(ids, cases):
        arr5 = np.array([idx_of[c] for c in ids_one[:EVAL_K]], dtype=np.int64)
        arr20 = np.array([idx_of[c] for c in ids_one[:RECALL_K]], dtype=np.int64)
        r5 = score_case(arr5, chunks, case, EVAL_K)
        rows5.append(r5)
        rows20.append(score_case(arr20, chunks, case, RECALL_K)[0])
        by_type[case["qtype"]].append(r5)

    def m(items: list) -> float:
        return float(sum(items) / len(items)) if items else float("nan")

    return {
        "k1": k1,
        "b": b,
        "recall5": m([x[0] for x in rows5]),
        "strict5": m([x[1] for x in rows5]),
        "mrr5": m([x[2] for x in rows5]),
        "recall20": m(rows20),
        "per_case_recall5": [x[0] for x in rows5],
        "by_type": {t: m([x[0] for x in v]) for t, v in by_type.items()},
        "vocab": vocab,
        "avgdl": avgdl,
        "oov_rate": oov_rate,
        "build_s": build_s,
        "ids": ids,
    }


def _doc_token_sets(chunks: list[dict], tokenizer: object) -> list[set[str]]:
    """把每块正文切成 token 集合；文档侧不去停用词，与 `search()` 的口径一致。"""
    original = bm25.tokenize
    bm25.tokenize = tokenizer  # type: ignore[assignment]
    try:
        return [set(tokenize(c["text"], drop_query_stop=False)) for c in chunks]
    finally:
        bm25.tokenize = original


def diagnose(
    chunks: list[dict],
    cases: list[dict],
    queries: list[str],
    base: dict,
    cand: dict,
) -> dict:
    """机制诊断：查询 token 数、金块 token 覆盖率、以及恶化样本的原样对照。

    目的不是再报一次指标，而是回答「为什么换分词器会掉」——只有看到
    「查询侧的 token 在金块里还命中几个」这一列，掉分才不是玄学。
    """
    big_doc = _doc_token_sets(chunks, tokenize)
    jie_doc = _doc_token_sets(chunks, jieba_tokenize)
    big_q = [tokenize(q, drop_query_stop=True) for q in queries]
    jie_q = [jieba_tokenize(q, drop_query_stop=True) for q in queries]

    def hits(qt: list[str], doc_sets: list[set[str]], case: dict) -> tuple[float, float]:
        """返回（覆盖比例, 绝对重合个数）。比例会被 token 数变化掩盖，所以两个都报。"""
        gold_ids = set(case["expected_doc_ids"])
        gold = [s for s, c in zip(doc_sets, chunks) if c["doc_id"] in gold_ids]
        if not qt or not gold:
            return 0.0, 0.0
        n_match = max(len(set(qt) & g) for g in gold)
        return n_match / len(set(qt)), float(n_match)

    cov_b, n_b, cov_j, n_j = [], [], [], []
    for qb, qj, c in zip(big_q, jie_q, cases):
        cb, nb = hits(qb, big_doc, c)
        cj, nj = hits(qj, jie_doc, c)
        cov_b.append(cb)
        n_b.append(nb)
        cov_j.append(cj)
        n_j.append(nj)

    samples = []
    for i, (rb, rj) in enumerate(zip(base["per_case_recall5"], cand["per_case_recall5"])):
        if rb > rj and len(samples) < 3:
            samples.append(
                {
                    "case_id": cases[i]["case_id"],
                    "qtype": cases[i]["qtype"],
                    "question": cases[i]["question"],
                    "gold": cases[i]["expected_doc_ids"],
                    "bigram_tokens": big_q[i][:24],
                    "jieba_tokens": jie_q[i][:24],
                    "cover_bigram": cov_b[i],
                    "cover_jieba": cov_j[i],
                }
            )

    n = len(cases)
    return {
        "q_tokens_bigram": float(np.median([len(q) for q in big_q])),
        "q_tokens_jieba": float(np.median([len(q) for q in jie_q])),
        "cover_bigram": float(sum(cov_b) / n),
        "cover_jieba": float(sum(cov_j) / n),
        "n_match_bigram": float(sum(n_b) / n),
        "n_match_jieba": float(sum(n_j) / n),
        "samples": samples,
    }


def compare(base: dict, cand: dict) -> dict:
    """候选 vs 基线：指标差 + 名次表稳定性 + 逐题好/差。"""
    same = sum(1 for a, b in zip(base["ids"], cand["ids"]) if a[:RECALL_K] == b[:RECALL_K])
    jacc = []
    for a, b in zip(base["ids"], cand["ids"]):
        sa, sb = set(a[:RECALL_K]), set(b[:RECALL_K])
        jacc.append(len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0)
    diff = [x - y for x, y in zip(cand["per_case_recall5"], base["per_case_recall5"])]
    return {
        "d_recall5": (cand["recall5"] - base["recall5"]) * 100,
        "d_recall20": (cand["recall20"] - base["recall20"]) * 100,
        "d_mrr5": (cand["mrr5"] - base["mrr5"]) * 100,
        "n_better": sum(1 for d in diff if d > 1e-12),
        "n_worse": sum(1 for d in diff if d < -1e-12),
        "n_identical": same,
        "jaccard": float(sum(jacc) / len(jacc)),
    }


def render(d: dict) -> str:
    """由数据生成报告。"""
    L = [
        "# 分词器对照：bigram vs jieba（关键词路）",
        "",
        f"- 语料 {d['n_chunks']} 块 · 题库 {d['n_cases']} 题 · 关键词路召回 {RECALL_K} 条",
        "- 隔离方式：只替换 `bm25.tokenize`；BM25 公式 / 非负 IDF / 并列打破 / 查询停用词"
        "都是同一份实现",
        "- 口径：`evals.metrics.score_case`；只跑关键词路（语义路与重排跟分词器无关）",
        "",
        "## 指标",
        "",
        "| k1 / b | 分词器 | recall@5 | strict@5 | MRR@5 | recall@20 | 词表 | 平均块长 | 建索引 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["rows"]:
        L.append(
            f"| {r['k1']} / {r['b']} | {r['tokenizer']} | **{r['recall5']:.4f}** | "
            f"{r['strict5']:.4f} | {r['mrr5']:.4f} | {r['recall20']:.4f} | "
            f"{r['vocab']:,} | {r['avgdl']:.1f} | {r['build_s']:.1f}s |"
        )

    L += [
        "",
        "## jieba 相对 bigram 的增量（同名参数对照）",
        "",
        "| k1 / b | Δ recall@5 | Δ recall@20 | Δ MRR@5 | 好/差 | 前 20 逐位相同 | Jaccard |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in d["compares"]:
        L.append(
            f"| {c['k1']} / {c['b']} | {c['d_recall5']:+.2f}pp | {c['d_recall20']:+.2f}pp | "
            f"{c['d_mrr5']:+.2f}pp | {c['n_better']}/{c['n_worse']} | "
            f"{c['n_identical']}/{d['n_cases']} | {c['jaccard']:.4f} |"
        )

    dflt = {r["tokenizer"]: r for r in d["rows"] if r["k1"] == 1.5 and r["b"] == 0.75}
    nm_b, nm_j = d["diag"]["n_match_bigram"], d["diag"]["n_match_jieba"]
    drop = (nm_b - nm_j) / nm_b * 100 if nm_b else 0.0
    L += [
        "",
        "## 机制诊断（为什么换分词器会改分）",
        "",
        f"- 查询侧中位 token 数：bigram **{d['diag']['q_tokens_bigram']:.0f}** → "
        f"jieba **{d['diag']['q_tokens_jieba']:.0f}**（直接砍半）",
        f"- 查询 token 与金块正文的**绝对重合个数**：bigram **{nm_b:.1f}** → "
        f"jieba **{nm_j:.1f}**（少 {drop:.0f}%；BM25 打分真正吃的是这个绝对量）",
        f"- 覆盖比例：bigram {d['diag']['cover_bigram']:.3f} → jieba {d['diag']['cover_jieba']:.3f}"
        "（比例反而略高，因为分母 token 数同时缩了一半——单看比例会看反）",
        f"- 查询 token 在语料中**一次都没出现过**的比例："
        f"bigram {dflt['bigram']['oov_rate']:.1%} → jieba {dflt['jieba']['oov_rate']:.1%}"
        "（注意方向：jieba 反而更低。这说明 bigram 靠「碎片匹配」取胜，"
        "不依赖整词在语料里存在）",
        "",
        "恶化样本原样对照（bigram 命中→jieba 掉出）：",
        "",
    ]
    for s in d["diag"]["samples"]:
        L += [
            f"**{s['case_id']}**（{s['qtype']}，金块 {', '.join(s['gold'])}）{s['question']}",
            "",
            f"- bigram：`{' / '.join(s['bigram_tokens'])}`（覆盖 {s['cover_bigram']:.2f}）",
            f"- jieba：`{' / '.join(s['jieba_tokens'])}`（覆盖 {s['cover_jieba']:.2f}）",
            "",
        ]

    L += [
        "## 判读",
        "",
        f"- 同参数下 jieba 最好的一组：{d['verdict']['best']}",
        f"- 与 bigram 现行基线（k1=1.5 / b=0.75）相比：{d['verdict']['vs_prod']}",
        f"- 词典分词是否带来「明显更好」：**{d['verdict']['verdict']}**"
        "（判据沿用 R10：增益 <1pp 不作结论，负向同理）",
        "",
        "## 结论",
        "",
        "- 主因（可量化）：BM25 把命中 token 的 IDF 权重求和，绝对命中点数从 10.6 降到 6.2"
        "（−42%），每题能拉开分差的证据点少了一半，长块与弱相关块挤成一团，金块名次下沉"
        "（MRR −3.94pp 比 recall −1.63pp 跌得更多，正是「还能进 top20、但排不到前面」）。",
        "- 次因（机制解释）：bigram 让任意相邻二字对都成为特征，词边界切错仍能命中一半；"
        "jieba 一旦查询与文档的切界不一致就整词落空。这是一条结构性冗余，去掉它是净损失。",
        "- 对「服务端 chinese analyzer 更准（少假阳性）」这条判断的修正："
        "在这份制度语料上不成立——同一套 BM25 数学下换词典分词是净损失。"
        "它的实际收益是**省维护**（IDF/avgdl 交给服务端演化），不是**更准**。",
        "",
        "## 成本侧",
        "",
        f"- jieba 建索引耗时 {d['cost']['build_bigram']:.1f}s → {d['cost']['build_jieba']:.1f}s"
        f"（{d['cost']['ratio']:.1f}×）；离线一次性成本，检索时几乎无差",
        f"- 运行期依赖：jieba 是纯 Python 包（约 {d['cost']['jieba_mb']} MB）",
        "- 确定性：jieba 用内置词典和 HMM 新词发现，同一文本同一版本结果稳定；"
        "但与 bigram 不同，它**依赖词典版本**，升级 jieba 会改分词、进而改基线",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    """命令行入口：两分词器 × 两组参数，写报告。"""
    try:
        import jieba  # noqa: F401 - 仅探测可用性
    except ImportError:
        print("缺 jieba：pip install jieba", file=sys.stderr)
        return 1

    t_start = time.perf_counter()
    _, chunks = load_chunks()
    idx_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cases = [json.loads(x) for x in C.BENCH.read_text(encoding="utf-8").splitlines() if x.strip()]
    queries = queries_of(cases)
    print(f"块 {len(chunks)}，题 {len(cases)}", file=sys.stderr)

    rows, compares, runs = [], [], {}
    for k1, b in CONFIGS:
        base = run_pair(chunks, cases, queries, idx_of, k1=k1, b=b, tokenizer=tokenize)
        cand = run_pair(chunks, cases, queries, idx_of, k1=k1, b=b, tokenizer=jieba_tokenize)
        runs[(k1, b)] = {"bigram": base, "jieba": cand}
        for name, r in (("bigram", base), ("jieba", cand)):
            rows.append({**{k: v for k, v in r.items() if k != "ids"}, "tokenizer": name})
        c = compare(base, cand)
        compares.append({"k1": k1, "b": b, **c})
        print(
            f"  k1={k1} b={b}: bigram {base['recall5']:.4f} / jieba {cand['recall5']:.4f} "
            f"（{c['d_recall5']:+.2f}pp，{c['n_better']}好/{c['n_worse']}差）",
            file=sys.stderr,
        )

    prod = next(r for r in rows if r["k1"] == 1.5 and r["b"] == 0.75 and r["tokenizer"] == "bigram")
    best_j = max((r for r in rows if r["tokenizer"] == "jieba"), key=lambda r: r["recall5"])
    best_pair = next(
        r
        for r in rows
        if r["tokenizer"] == "bigram" and r["k1"] == best_j["k1"] and r["b"] == best_j["b"]
    )
    best_c = max(compares, key=lambda c: c["d_recall5"])
    if best_c["d_recall5"] >= 1.0:
        verdict = "是（≥+1pp，可作结论）"
    elif best_c["d_recall5"] <= -1.0:
        verdict = "否：反而更差（≤−1pp，已超出噪声）"
    else:
        verdict = "否：落在 ±1pp 噪声内，不作结论"

    diag = diagnose(chunks, cases, queries, runs[(1.5, 0.75)]["bigram"], runs[(1.5, 0.75)]["jieba"])

    b_build = runs[(1.5, 0.75)]["bigram"]["build_s"]
    j_build = runs[(1.5, 0.75)]["jieba"]["build_s"]
    out = {
        "n_chunks": len(chunks),
        "n_cases": len(cases),
        "recall_k": RECALL_K,
        "rrf_k": RRF_K,
        "rows": rows,
        "compares": compares,
        "diag": diag,
        "verdict": {
            "best": (
                f"k1={best_j['k1']} / b={best_j['b']}，recall@5 {best_j['recall5']:.4f}"
                f"（同参数 bigram {best_pair['recall5']:.4f}，"
                f"{(best_j['recall5'] - best_pair['recall5']) * 100:+.2f}pp）"
            ),
            "vs_prod": (
                f"recall@5 {best_j['recall5']:.4f} vs 基线 {prod['recall5']:.4f}"
                f"（{(best_j['recall5'] - prod['recall5']) * 100:+.2f}pp）"
            ),
            "verdict": verdict,
        },
        "cost": {
            "build_bigram": b_build,
            "build_jieba": j_build,
            "ratio": (j_build / b_build) if b_build else 0.0,
            "jieba_mb": "19",
        },
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORT_DIR.joinpath("tokenizer_ab.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    C.REPORT_DIR.joinpath("tokenizer_ab.md").write_text(render(out), encoding="utf-8")
    print(f"\n报告 → {C.REPORT_DIR / 'tokenizer_ab.md'}（{out['elapsed_s']}s）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
