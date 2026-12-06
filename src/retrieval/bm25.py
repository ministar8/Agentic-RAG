"""BM25 关键词检索引擎（在线检索链第 ② 步的关键词分支）。

纯标准库实现，零框架与外部分词器依赖：中文按滑动二字组（bigram）切分，
ASCII 按小写整词切分；检索结果按 `(-score, chunk_id)` 确定性打破同分并列。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src.retrieval.contracts import BM25Hit

# ASCII 整词 / 单个 CJK 字符（成串后再合成 bigram）
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")

# 查询侧停用词（仅用于查询，建库不过滤）。
# 仅收录 1–2 字词：CJK 切分为二字组，3 字及以上词不会作为单个 token 命中。
_QUERY_STOP = frozenset(
    "的 了 和 与 或 在 是 有 及 等 对 于 从 被 把 让 给 请 问 呢 吗 吧 啊 呀 "
    "什么 怎么 如何 哪些 哪个 可以 需要 不要 一下 "
    "这个 那个 一种 相关 关于 对于 请问".split()
)


def tokenize(text: str, *, drop_query_stop: bool = False) -> list[str]:
    """按「CJK 二字组 + ASCII 整词」切分文本。

    连续 CJK 字符按滑动二字组切分，长度为 1 时保留单字；ASCII 字母数字序列按小写整词切分。

    Args:
        text: 输入文本。
        drop_query_stop: 是否过滤查询侧停用词；建库时应保持 False，仅在查询侧开启。

    Returns:
        切分后的词元列表。
    """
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
            out.append(tok.lower())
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
        """构建内存 BM25 索引：统计词频、文档长度、平均长度与 Lucene 式非负 IDF。

        Args:
            corpus: `(chunk_id, text)` 语料列表。
        """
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
        # Lucene 式非负 IDF：ln(1 + (N - df + 0.5) / (df + 0.5))，避免高频制度词得负分。
        self._idf = {t: math.log(1.0 + (self._n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int = 20) -> list[BM25Hit]:
        """按 BM25 相关性检索并返回前 `top_k` 条正分命中。

        Args:
            query: 查询文本（内部启用查询侧停用词过滤）。
            top_k: 返回条数上限。

        Returns:
            按 `(-score, chunk_id)` 确定性排序的 `BM25Hit` 列表（`rank` 从 1 开始）。
        """
        if top_k <= 0:
            return []
        q_toks = tokenize(query, drop_query_stop=True)
        if not q_toks:
            return []
        scores: list[tuple[str, float]] = []
        for i in range(self._n):
            tf, dl = self._tf[i], self._doc_len[i]
            s = 0.0
            for t in q_toks:
                f = tf.get(t)
                if not f:
                    continue
                idf = self._idf[t]
                denom = f + self.K1 * (1 - self.B + self.B * dl / (self._avgdl or 1.0))
                s += idf * f * (self.K1 + 1) / denom
            if s > 0:
                scores.append((self._ids[i], s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        top = scores[:top_k]
        return [
            {"chunk_id": cid, "score": sc, "rank": r} for r, (cid, sc) in enumerate(top, start=1)
        ]
