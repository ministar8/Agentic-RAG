"""多意图分解与合并的契约测试。离线，不连 Qdrant/TEI。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.retrieval import chain as CH
from src.retrieval import corpus as PC
from src.retrieval.context import RetrievalContext
from src.retrieval.decompose import merge_evidence, split_intents


class SplitIntentsTests(unittest.TestCase):
    def test_splits_on_clause_boundary_marker(self):
        q = "工程款专户要哪些材料，另外，一般户要什么证明？"
        self.assertEqual(len(split_intents(q)), 2)

    def test_all_generic_markers(self):
        for w in ("另外", "还有", "以及", "同时", "顺带"):
            q = f"基本户要什么材料，{w}，一般户要什么证明？"
            self.assertEqual(len(split_intents(q)), 2, w)

    def test_single_intent_not_split(self):
        for q in ("企业开立基本存款账户需要哪些材料？", "工程款专户的限额是多少", ""):
            self.assertEqual(split_intents(q), [q])

    def test_bare_word_without_boundary_not_split(self):
        # 「还有」作并列宾语时不是多意图，裸词模式会误切，子句边界模式不会
        q = "需要营业执照还有身份证吗"
        self.assertEqual(split_intents(q), [q])

    def test_not_the_benchmark_construction_pattern(self):
        # 题库构造常量要求词后也有标点（「，另外，」）；本触发器不要求，
        # 故「，另外」后直接接正文也应切分——证明不是抄构造规则
        q = "基本户要什么材料，另外一般户要什么证明"
        self.assertEqual(len(split_intents(q)), 2)

    def test_semicolon_and_ascii_boundary(self):
        for sep in ("；", ";", ","):
            q = f"基本户要什么材料{sep}另外一般户要什么证明"
            self.assertEqual(len(split_intents(q)), 2, sep)

    def test_explicit_multi_region_comparison_splits_by_region(self):
        q = "成都、上海、苏州的工程那个户，地方上各自最容易漏掉的材料是什么呢？"
        parts = split_intents(q)
        self.assertEqual(len(parts), 3)
        for part, region in zip(parts, ("成都", "上海", "苏州")):
            self.assertIn(region, part)
            for other in ("成都", "上海", "苏州"):
                if other != region:
                    self.assertNotIn(other, part)

    def test_multi_region_without_comparison_marker_still_splits(self):
        q = "成都和上海的企业都能开基本户吗"
        parts = split_intents(q)
        self.assertEqual(len(parts), 2)
        self.assertIn("成都", parts[0])
        self.assertNotIn("上海", parts[0])
        self.assertIn("上海", parts[1])
        self.assertNotIn("成都", parts[1])


def _ev(cid: str, rank: int) -> dict:
    return {"chunk_id": cid, "doc_id": cid.split("#")[0], "rank": rank, "score": 1.0 / rank}


class MergeEvidenceTests(unittest.TestCase):
    def test_round_robin_not_concat(self):
        a = {"evidence": [_ev(f"A#{i}", i) for i in range(1, 6)]}
        b = {"evidence": [_ev(f"B#{i}", i) for i in range(1, 6)]}
        out = merge_evidence([a, b], 5)
        self.assertEqual([e["chunk_id"] for e in out], ["A#1", "B#1", "A#2", "B#2", "A#3"])

    def test_budget_never_exceeded(self):
        packs = [{"evidence": [_ev(f"{c}#{i}", i) for i in range(1, 6)]} for c in "ABC"]
        for k in (1, 3, 5):
            self.assertLessEqual(len(merge_evidence(packs, k)), k)

    def test_dedupe_by_chunk_id(self):
        a = {"evidence": [_ev("A#1", 1), _ev("A#2", 2)]}
        b = {"evidence": [_ev("A#1", 1), _ev("B#1", 1)]}
        out = merge_evidence([a, b], 5)
        ids = [e["chunk_id"] for e in out]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("B#1", ids)

    def test_rank_renumbered(self):
        a = {"evidence": [_ev("A#1", 1), _ev("A#2", 2)]}
        b = {"evidence": [_ev("B#1", 1)]}
        self.assertEqual([e["rank"] for e in merge_evidence([a, b], 3)], [1, 2, 3])

    def test_insufficient_candidates_returns_actual(self):
        a = {"evidence": [_ev("A#1", 1)]}
        b = {"evidence": []}
        self.assertEqual(len(merge_evidence([a, b], 5)), 1)

    def test_empty_packs(self):
        self.assertEqual(merge_evidence([], 5), [])
        self.assertEqual(merge_evidence([{"evidence": []}], 5), [])

    def test_non_positive_top_k_returns_empty(self):
        pack = {"evidence": [_ev("A#1", 1), _ev("A#2", 2)]}
        self.assertEqual(merge_evidence([pack], 0), [])
        self.assertEqual(merge_evidence([pack], -1), [])

    def test_skips_missing_chunk_id(self):
        pack = {"evidence": [{"doc_id": "A", "rank": 1, "score": 1.0}, _ev("A#1", 2)]}
        out = merge_evidence([pack], 5)
        self.assertEqual([e["chunk_id"] for e in out], ["A#1"])

    def test_deterministic_for_same_input(self):
        a = {"evidence": [_ev("A#1", 1), _ev("A#2", 2)]}
        b = {"evidence": [_ev("B#1", 1), _ev("B#2", 2)]}
        # 轮转对「哪个子查询在前」敏感是预期的（配额法更敏感），
        # 但同一输入必须确定性可复现
        self.assertEqual(merge_evidence([a, b], 4), merge_evidence([a, b], 4))


ROWS = [
    {
        "chunk_id": f"A{i:02d}#001",
        "doc_id": f"A{i:02d}",
        "doc_title": f"规程{i}",
        "version": "V1.0",
        "status": "现行有效",
        "section": "一、目的",
        "text": "基本存款账户开立需要营业执照与身份证明。" * 3,
        "page_start": i,
        "dup_group": "",
        "is_template": False,
        "family": f"F{i}",
    }
    for i in range(1, 7)
]


async def _aembed(query, **kwargs):
    return np.zeros(4, dtype=np.float32)


async def _arerank(query, texts):
    return [0.9] * len(texts)


class FakeEmbedder:
    async def embed_query(self, text):
        return await _aembed(text)


class FakeVectorStore:
    def __init__(self, hits):
        self.hits = hits

    def build_filter(self, **eq_fields):
        return None

    async def search(self, *args, **kwargs):
        return self.hits

    async def scan(self):
        return ROWS


class FakeReranker:
    async def rerank(self, query, texts):
        return await _arerank(query, texts)


class RetrieveIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        hits = [
            {
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "score": 1.0 - i * 0.1,
                "rank": i + 1,
            }
            for i, r in enumerate(ROWS)
        ]
        context = RetrievalContext(
            store=PC.CorpusStore(ROWS),
            embedder=FakeEmbedder(),
            vectorstore=FakeVectorStore(hits),
            reranker=FakeReranker(),
        )
        patcher = patch.object(CH, "DEFAULT_CONTEXT", context)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_single_intent_has_no_sub_queries(self):
        pack = await CH.aretrieve("基本存款账户开立需要什么材料")
        self.assertNotIn("sub_queries", pack["query"])
        self.assertEqual(pack["query_status"], "ok")
        self.assertLessEqual(len(pack["evidence"]), 5)

    async def test_multi_intent_records_sub_queries_and_budget(self):
        pack = await CH.aretrieve("基本户要什么材料，另外，一般户要什么证明")
        self.assertEqual(len(pack["query"]["sub_queries"]), 2)
        self.assertLessEqual(len(pack["evidence"]), 5)
        self.assertEqual(pack["query_status"], "ok")
        self.assertEqual(pack["stats"]["n_evidence"], len(pack["evidence"]))
        self.assertEqual(
            pack["sources"], list(dict.fromkeys(e["doc_id"] for e in pack["evidence"]))
        )

    async def test_multi_region_records_sub_queries_and_budget(self):
        pack = await CH.aretrieve("成都、上海、苏州工程款专户材料分别是什么")
        self.assertEqual(len(pack["query"]["sub_queries"]), 3)
        self.assertLessEqual(len(pack["evidence"]), 5)
        self.assertEqual(pack["query_status"], "ok")
        self.assertEqual(pack["stats"]["n_evidence"], len(pack["evidence"]))

    async def test_multi_intent_ranks_contiguous(self):
        pack = await CH.aretrieve("基本户要什么材料，另外，一般户要什么证明")
        self.assertEqual(
            [e["rank"] for e in pack["evidence"]], list(range(1, len(pack["evidence"]) + 1))
        )

    async def test_contract_fields_match_single_path(self):
        single = await CH.aretrieve("基本存款账户开立需要什么材料")
        multi = await CH.aretrieve("基本户要什么材料，另外，一般户要什么证明")
        self.assertEqual(set(single), set(multi))
        self.assertEqual(set(single["stats"]), set(multi["stats"]))
        self.assertEqual(set(single["query"]) | {"sub_queries"}, set(multi["query"]))

    async def test_empty_query_still_empty(self):
        pack = await CH.aretrieve("请问一下")
        self.assertEqual(pack["query_status"], "empty_query")
        self.assertEqual(pack["evidence"], [])

    def test_merge_packs_intersects_filters_and_keeps_obsolete_family_sibling(self):
        """混合「现行 + 旧版」子查询合并时过滤条件取交集，不得误滤同族已废止兄弟文档。"""
        rows = [
            {
                "chunk_id": "A01#001",
                "doc_id": "A01",
                "doc_title": "现行规程",
                "version": "V2.0",
                "status": "现行有效",
                "section": "一、目的",
                "text": "基本户现行规定正文。" * 4,
                "page_start": 1,
                "dup_group": "",
                "family": "F1",
                "char_len": 40,
            },
            {
                "chunk_id": "A02#001",
                "doc_id": "A02",
                "doc_title": "旧版规程",
                "version": "V1.0",
                "status": "已废止",
                "section": "一、目的",
                "text": "基本户旧版规定正文。" * 4,
                "page_start": 1,
                "dup_group": "",
                "family": "F1",
                "char_len": 40,
            },
        ]
        store = PC.CorpusStore(rows)
        sub_current = {
            "query": {
                "raw": "基本户现行材料",
                "normalized": "基本存款账户现行材料",
                "clues": {"time_mode": "current"},
                "filters_applied": {"status": "现行有效"},
            },
            "query_status": "ok",
            "evidence": [
                {
                    "chunk_id": "A01#001",
                    "doc_id": "A01",
                    "score": 0.9,
                    "rank": 1,
                    "hit_by": ["semantic"],
                }
            ],
            "sources": ["A01"],
            "stats": {
                "tier": 4,
                "n_candidates": 1,
                "n_evidence": 1,
                "top_score": 0.9,
                "elapsed_ms": 1.0,
            },
        }
        sub_hist = {
            "query": {
                "raw": "旧版规程怎么规定",
                "normalized": "旧版规程怎么规定",
                "clues": {"time_mode": "version_conflict"},
                "filters_applied": {},
            },
            "query_status": "ok",
            "evidence": [
                {
                    "chunk_id": "A01#001",
                    "doc_id": "A01",
                    "score": 0.8,
                    "rank": 1,
                    "hit_by": ["semantic"],
                }
            ],
            "sources": ["A01"],
            "stats": {
                "tier": 4,
                "n_candidates": 1,
                "n_evidence": 1,
                "top_score": 0.8,
                "elapsed_ms": 1.0,
            },
        }
        merged = CH._merge_packs(
            "基本户现行材料，另外旧版规程怎么规定",
            ["基本户现行材料", "旧版规程怎么规定"],
            [sub_current, sub_hist],
            5,
            2,
            store=store,
        )
        self.assertEqual(merged["query"]["filters_applied"], {})
        self.assertIn("A02", merged["sources"])

        merged_both_current = CH._merge_packs(
            "基本户材料，另外一般户材料",
            ["基本户材料", "一般户材料"],
            [sub_current, sub_current],
            5,
            2,
            store=store,
        )
        self.assertEqual(merged_both_current["query"]["filters_applied"], {"status": "现行有效"})
        self.assertNotIn("A02", merged_both_current["sources"])


if __name__ == "__main__":
    unittest.main()
