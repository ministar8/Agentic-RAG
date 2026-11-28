"""溯源契约测试（A4 段落级锚点 / B5 过滤可见 / A2 档位可追溯）。

用假语料与假客户端，不连 Qdrant/TEI。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.retrieval import pipeline as P
from src.workflow.nodes.prepare import prepare
from src.workflow.response import to_response

ROWS = [
    {
        "chunk_id": f"A{i:02d}#001",
        "doc_id": f"A{i:02d}",
        "doc_title": f"规程{i}",
        "version": "V1.0",
        "status": "现行有效",
        "section": "一、目的",
        "text": "基本存款账户开立需要营业执照与身份证明。" * 3,
        "page_start": i + 2,
        "dup_group": "",
        "is_template": False,
        "family": f"F{i}",
    }
    for i in range(1, 4)
]


def _hits(*args, **kwargs):
    return [
        {"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "score": 1.0 - i * 0.1, "rank": i + 1}
        for i, r in enumerate(ROWS)
    ]


class EvidenceAnchorTests(unittest.TestCase):
    """产品路径（measure=False）的 evidence 必须带 chunk_id 与 page_start。"""

    def setUp(self):
        by_id = {r["chunk_id"]: r for r in ROWS}
        patches = [
            patch.object(P, "_corpus_cache", ROWS),
            patch.object(P, "_by_id_cache", by_id),
            # BM25 索引必须随语料重建，否则跨测试文件残留旧索引 → KeyError
            patch.object(P, "_bm25_cache", None),
            patch.object(P, "embed_query", lambda q, **k: np.zeros(4, dtype=np.float32)),
            patch.object(P.vs, "get_client", lambda *a, **k: object()),
            patch.object(P.vs, "search", _hits),
            patch.object(P, "rerank_scores", lambda q, texts: [0.9] * len(texts)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_product_evidence_has_chunk_id_and_page(self):
        pack = P.retrieve("基本存款账户开立需要什么材料")
        self.assertEqual(pack["query_status"], "ok")
        self.assertTrue(pack["evidence"])
        for e in pack["evidence"]:
            self.assertIn("chunk_id", e, "产品路径缺 chunk_id，引用无法定位到块")
            self.assertIn("page_start", e, "缺页码，溯源只到文档级")
            self.assertTrue(e["chunk_id"])
            self.assertIsInstance(e["page_start"], int)

    def test_chunk_id_matches_by_id_table(self):
        pack = P.retrieve("基本存款账户开立需要什么材料")
        ids = {e["chunk_id"] for e in pack["evidence"]}
        self.assertTrue(ids <= {r["chunk_id"] for r in ROWS})

    def test_measure_flag_no_longer_gates_chunk_id(self):
        a = P.run_chain("基本存款账户开立材料", tier=4, measure=False)
        b = P.run_chain("基本存款账户开立材料", tier=4, measure=True)
        self.assertIn("chunk_id", a["evidence"][0])
        self.assertIn("chunk_id", b["evidence"][0])


class ResponseQueryTests(unittest.TestCase):
    """B5：出口必须带 query（含 clues 与 filters_applied）。"""

    def test_query_projected_from_pack(self):
        pack = {
            "evidence": [],
            "sources": [],
            "query": {
                "raw": "原始问题",
                "normalized": "归一后",
                "clues": {"time_mode": "current"},
                "filters_applied": {"status": "现行有效"},
            },
        }
        r = to_response({"pack": pack, "answer": "a", "status": "ok"})
        self.assertEqual(r["query"]["filters_applied"], {"status": "现行有效"})
        self.assertEqual(r["query"]["clues"]["time_mode"], "current")
        self.assertEqual(r["query"]["normalized"], "归一后")

    def test_no_filter_is_visible_as_empty(self):
        pack = {"query": {"filters_applied": {}, "clues": {"time_mode": "historical"}}}
        r = to_response({"pack": pack})
        self.assertEqual(r["query"]["filters_applied"], {})
        self.assertEqual(r["query"]["clues"]["time_mode"], "historical")

    def test_missing_pack_degrades_to_empty_dict(self):
        r = to_response({"pack": None})
        self.assertEqual(r["query"], {})
        self.assertEqual(r["evidence"], [])


class MetaTierTests(unittest.TestCase):
    """A2：meta.retrieval_tier 必须真被写入，且与检索链同源。"""

    def test_prepare_writes_retrieval_tier(self):
        with patch("src.workflow.nodes.prepare.get_chat_model"):
            out = prepare({"question": "问题"}, {"configurable": {}})
        self.assertEqual(out["meta"]["retrieval_tier"], P.PRODUCT_TIER)
        self.assertIn("prompt_sha", out["meta"])
        self.assertIn("model", out["meta"])

    def test_tier_matches_retrieve_default(self):
        import inspect

        src = inspect.getsource(P.retrieve)
        self.assertIn("PRODUCT_TIER", src, "retrieve 应使用常量而非字面量 4")


if __name__ == "__main__":
    unittest.main()
