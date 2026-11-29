"""BM25 关键词路（在线链第 ③ 步的关键词分支）。

纯标准库，零框架依赖（R20）。中文用二字组（bigram）切分、ASCII 取整词——
不引分词器依赖，491 块规模下 bigram 的效果与分词器相当，且完全确定性。

排序规则（R12 / R13 的硬要求）：分数相同时按 chunk_id 升序打破并列，
不依赖输入顺序。edu-agent 实测并列打破会造成 MRR 跨进程噪声地板 ±0.003，
我们自己也测到 0.2–0.6pp 的运行间浮动——所有排序都必须有稳定次级键。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src.retrieval.contracts import BM25Hit

# ASCII 整词 / 单个 CJK 字符（成串后再合成 bigram）
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")

# 查询侧停用词：只影响查询，不影响建库（保守处理，避免误删领域词）。
# 只写 1–2 字：CJK 侧 token 是二字组，3 字以上的词（是不是 / 能不能 / 有没有）
# 永远不会命中，写进来只是死条目，会让人误以为这些词被过滤了。
_QUERY_STOP = frozenset(
    "的 了 和 与 或 在 是 有 及 等 对 于 从 被 把 让 给 请 问 呢 吗 吧 啊 呀 "
    "什么 怎么 如何 哪些 哪个 可以 需要 不要 一下 "
    "这个 那个 一种 相关 关于 对于 请问".split()
)


def tokenize(text: str, *, drop_query_stop: bool = False) -> list[str]:
    """CJK 二字组 + ASCII 整词。单个 CJK 字符成串时按 bigram 切，长度 1 则保留原字。"""
    out: list[str] = []
    cjk_run: list[str] = []

    def flush() -> None:
        if not cjk_run:
            return
        if len(cjk_run) == 1:
            out.append(cjk_run[0])
        else:
            out.extend("".join(cjk_run[i : i + 2]) for i in range(len(cjk_run) - 1))
        cjk_run.clear()

    for tok in _TOKEN_RE.findall(text):
        if tok[0].isascii():
            flush()
            w = tok.lower()
            if not (drop_query_stop and w in _QUERY_STOP):
                out.append(w)
        else:
            cjk_run.append(tok)
    flush()

    if drop_query_stop:
        out = [t for t in out if t not in _QUERY_STOP]
    return out


class BM25Index:
    """对 (chunk_id, text) 语料建 BM25（k1=1.5, b=0.75）。"""

    K1 = 1.5
    B = 0.75

    def __init__(self, corpus: list[tuple[str, str]]) -> None:
        """建索引：统计词频、文档长度、平均长度与非负 IDF。"""
        self._ids = [cid for cid, _ in corpus]
        self._n = len(corpus)
        self._doc_len: list[int] = []
        self._tf: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for _, text in corpus:
            toks = tokenize(text)
            tf = Counter(toks)
            self._tf.append(tf)
            self._doc_len.append(len(toks))
            df.update(tf.keys())
        self._avgdl = (sum(self._doc_len) / self._n) if self._n else 0.0
        # Lucene 式非负 IDF：ln(1 + (N − df + 0.5)/(df + 0.5))，恒 ≥ 0。
        # 标准 BM25 的 ln((N − df + 0.5)/(df + 0.5)) 在 df > N/2 时变负，
        # 含常见词（材料 / 账户 / 申请）的块反而被扣分，而制度语料这类词遍地。
        # 注意：这是 Lucene `BM25Similarity` 的写法，**不是** Lv & Zhai (2011) 的
        # BM25+（后者在每个 term 的分数上加 δ），两者不等价，勿混称。
        self._idf = {t: math.log(1.0 + (self._n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int = 20) -> list[BM25Hit]:
        """返回 [{chunk_id, score, rank}]，按 (-score, chunk_id) 确定性排序。"""
        q_toks = tokenize(query, drop_query_stop=True)
        scores: list[tuple[str, float]] = []
        for i in range(self._n):
            tf, dl = self._tf[i], self._doc_len[i]
            s = 0.0
            for t in q_toks:
                f = tf.get(t)
                if not f:
                    continue
                idf = self._idf.get(t)
                if idf is None:
                    continue
                denom = f + self.K1 * (1 - self.B + self.B * dl / (self._avgdl or 1.0))
                s += idf * f * (self.K1 + 1) / denom
            if s > 0:
                scores.append((self._ids[i], s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        top = scores[:top_k]
        return [
            {"chunk_id": cid, "score": sc, "rank": r} for r, (cid, sc) in enumerate(top, start=1)
        ]
