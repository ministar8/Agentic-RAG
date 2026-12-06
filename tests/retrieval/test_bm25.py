"""BM25 分词与检索的单元测试（纯离线）。"""

from __future__ import annotations

import unittest

from src.retrieval.bm25 import BM25Index, tokenize


class TokenizeTests(unittest.TestCase):
    def test_cjk_bigram_and_ascii_lower(self):
        self.assertEqual(tokenize("A02操作规程"), ["a02", "操作", "作规", "规程"])

    def test_single_cjk_char_preserved(self):
        self.assertEqual(tokenize("T+3日"), ["t", "3", "日"])

    def test_drop_query_stop(self):
        self.assertEqual(tokenize("请问什么材料", drop_query_stop=True), ["问什", "么材", "材料"])


class BM25IndexTests(unittest.TestCase):
    def test_non_positive_top_k_returns_empty(self):
        idx = BM25Index([("A01#001", "基本存款账户材料"), ("A02#001", "基本存款账户材料")])
        self.assertEqual(idx.search("基本存款账户", top_k=0), [])
        self.assertEqual(idx.search("基本存款账户", top_k=-1), [])

    def test_empty_corpus_and_empty_query(self):
        self.assertEqual(BM25Index([]).search("基本户"), [])
        idx = BM25Index([("A01#001", "基本存款账户材料")])
        self.assertEqual(idx.search("？？？"), [])
        self.assertEqual(idx.search("请问一下"), [])

    def test_deterministic_tie_break_by_chunk_id(self):
        idx = BM25Index([("A02#001", "基本存款账户"), ("A01#001", "基本存款账户")])
        hits = idx.search("基本存款账户", top_k=2)
        self.assertEqual([h["chunk_id"] for h in hits], ["A01#001", "A02#001"])
        self.assertEqual([h["rank"] for h in hits], [1, 2])


if __name__ == "__main__":
    unittest.main()
