"""文档分组证据包契约测试；全离线，用假语料表与假证据包，不碰 Qdrant / TEI。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.retrieval import pipeline as P


def _meta() -> dict:
    out = {}
    spec = {"A01": 3, "A02": 2, "A03": 1, "A04": 2}
    for doc, n in spec.items():
        for i in range(1, n + 1):
            cid = f"{doc}#{i:03d}"
            out[cid] = {
                "chunk_id": cid,
                "doc_id": doc,
                "doc_title": f"{doc} 规程",
                "version": "V1.0",
                "status": "现行有效",
                "section": "一、目的与制度定位" if i == 1 else "四、申请材料",
                "page_start": i,
                "text": f"{doc} 第 {i} 块正文" + "材料" * 20,
            }
    return out


def _pack() -> dict:
    return {
        "query": {
            "raw": "需要什么材料",
            "normalized": "需要什么材料",
            "clues": {},
            "filters_applied": {"status": "现行有效"},
        },
        "query_status": "ok",
        "evidence": [
            {"chunk_id": "A01#001", "doc_id": "A01", "score": 0.9, "rank": 1},
            {"chunk_id": "A02#001", "doc_id": "A02", "score": 0.8, "rank": 2},
        ],
        "sources": ["A01", "A02"],
        "stats": {
            "tier": 4,
            "n_candidates": 20,
            "n_evidence": 2,
            "top_score": 0.9,
            "elapsed_ms": 1.0,
        },
    }


class GroupedEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = _meta()
        self.patcher = patch("src.retrieval.pipeline._by_id", return_value=self.meta)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_disabled_returns_original_object(self):
        pack = _pack()
        out = P._group_by_docs(pack, 0)
        self.assertIs(out, pack)
        self.assertEqual(len(out["evidence"]), 2)
        self.assertNotIn("group_docs", out["query"])

    def test_expands_all_chunks_of_top_docs(self):
        out = P._group_by_docs(_pack(), 2)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#001", "A01#002", "A01#003", "A02#001", "A02#002"])
        self.assertEqual(out["sources"], ["A01", "A02"])
        self.assertEqual(out["query"]["group_docs"], 2)
        self.assertEqual(out["stats"]["grouped_docs"], ["A01", "A02"])
        self.assertEqual(out["stats"]["n_evidence"], 5)

    def test_evidence_fields_and_ranks(self):
        out = P._group_by_docs(_pack(), 2)
        for i, e in enumerate(out["evidence"], start=1):
            self.assertEqual(e["rank"], i)
            self.assertEqual(e["chunk_id"], f"{e['doc_id']}#{i - (0 if i <= 3 else 3):03d}")
            self.assertIn("page_start", e)
            self.assertIn("content", e)
            self.assertIn("hit_by", e)
        self.assertEqual(out["evidence"][0]["score"], 0.9)
        self.assertEqual(out["evidence"][1]["score"], 0.0)

    def test_budget_keeps_first_chunk_per_doc(self):
        out = P._group_by_docs(_pack(), 2, budget=1)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#001", "A02#001"])

    def test_budget_scales_with_doc_limit(self):
        """预算必须随份数放大，否则第 3、4 份文档只剩首块，扩覆盖自我抵消。"""
        self.assertEqual(P._budget_for(P.GROUP_DOC_LIMIT), P.PACK_BUDGET_TOKENS)
        self.assertEqual(P._budget_for(4), P.PACK_BUDGET_TOKENS * 2)
        self.assertGreaterEqual(P._budget_for(1), P.PACK_BUDGET_TOKENS, "缩小份数不该压预算")

    def test_expanded_limit_packs_more_than_default(self):
        """同一份假语料下，M=4 的证据条数必须多于 M=2——这是扩覆盖生效的直接证据。"""
        pack = _pack()
        pack["evidence"] += [
            {"chunk_id": "A03#001", "doc_id": "A03", "score": 0.7, "rank": 3},
            {"chunk_id": "A04#001", "doc_id": "A04", "score": 0.6, "rank": 4},
        ]
        two = P._group_by_docs(pack, 2)
        four = P._group_by_docs(pack, 4)
        self.assertGreater(len(four["evidence"]), len(two["evidence"]))
        self.assertEqual(four["stats"]["grouped_docs"], ["A01", "A02", "A03", "A04"])

    def test_empty_query_untouched(self):
        pack = _pack()
        pack["query_status"] = "empty_query"
        pack["evidence"] = []
        out = P._group_by_docs(pack, 2)
        self.assertIs(out, pack)

    def test_limit_larger_than_candidates_is_safe(self):
        out = P._group_by_docs(_pack(), 9)
        self.assertEqual(out["stats"]["grouped_docs"], ["A01", "A02"])


class RouteVisibilityTests(unittest.TestCase):
    """分组展开不得抹掉 Stage 1 的召回路由。

    回归对象：早期实现把全部块的 `hit_by` 统一写成 `["grouped"]`，
    使 `assess._signals` 的 `semantic_hit` 恒为 0 → 产品链路每题都判「术语不匹配」
    并触发改写（触发率从 0% 翻成 100%）。这两个测试在旧实现下都会失败。
    """

    def setUp(self) -> None:
        self.meta = _meta()
        self.patcher = patch("src.retrieval.pipeline._by_id", return_value=self.meta)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def _pack_with_routes(self) -> dict:
        pack = _pack()
        pack["evidence"][0]["hit_by"] = ["semantic", "keyword"]
        pack["evidence"][1]["hit_by"] = ["semantic"]
        return pack

    def test_stage1_hits_keep_route_expanded_marked(self):
        out = P._group_by_docs(self._pack_with_routes(), 2)
        routes = {e["chunk_id"]: e["hit_by"] for e in out["evidence"]}
        self.assertEqual(routes["A01#001"], ["semantic", "keyword"])
        self.assertEqual(routes["A02#001"], ["semantic"])
        self.assertEqual(routes["A01#002"], ["grouped"])
        self.assertEqual(routes["A02#002"], ["grouped"])

    def test_assess_semantic_signal_survives_grouping(self):
        from src.workflow.nodes.assess import assess

        out = P._group_by_docs(self._pack_with_routes(), 2)
        res = assess(
            {"pack": out, "attempts": 1, "tried": ["原查询"], "question": "需要什么材料"},
            {"configurable": {"max_attempts": 2}},
        )
        self.assertGreater(res["verdict"]["signals"]["semantic_hit"], 0)
        self.assertTrue(res["verdict"]["sufficient"])
        self.assertEqual(res["decision"], "generate")


if __name__ == "__main__":
    unittest.main()
