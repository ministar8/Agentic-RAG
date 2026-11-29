"""溯源契约测试（A4 段落级锚点 / B5 过滤可见 / A2 档位可追溯）。

用假语料与假客户端，不连 Qdrant/TEI。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.response import to_response
from src.retrieval import chain as CH
from src.retrieval import corpus as PC
from src.retrieval.context import RetrievalContext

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


async def _aembed(query, **kwargs):
    return np.zeros(4, dtype=np.float32)


async def _arerank(query, texts):
    return [0.9] * len(texts)


async def _ahits(*args, **kwargs):
    return _hits()


class FakeEmbedder:
    async def embed_query(self, text):
        return await _aembed(text)


class FakeVectorStore:
    def build_filter(self, **eq_fields):
        return None

    async def search(self, *args, **kwargs):
        return await _ahits()

    async def scan(self):
        return ROWS


class FakeReranker:
    async def rerank(self, query, texts):
        return await _arerank(query, texts)


def _context():
    return RetrievalContext(
        store=PC.CorpusStore(ROWS),
        embedder=FakeEmbedder(),
        vectorstore=FakeVectorStore(),
        reranker=FakeReranker(),
    )


class EvidenceAnchorTests(unittest.IsolatedAsyncioTestCase):
    """产品路径（measure=False）的 evidence 必须带 chunk_id 与 page_start。"""

    def setUp(self):
        patcher = patch.object(CH, "DEFAULT_CONTEXT", _context())
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_product_evidence_has_chunk_id_and_page(self):
        pack = await CH.aretrieve("基本存款账户开立需要什么材料")
        self.assertEqual(pack["query_status"], "ok")
        self.assertTrue(pack["evidence"])
        for e in pack["evidence"]:
            self.assertIn("chunk_id", e, "产品路径缺 chunk_id，引用无法定位到块")
            self.assertIn("page_start", e, "缺页码，溯源只到文档级")
            self.assertTrue(e["chunk_id"])
            self.assertIsInstance(e["page_start"], int)

    async def test_chunk_id_matches_by_id_table(self):
        pack = await CH.aretrieve("基本存款账户开立需要什么材料")
        ids = {e["chunk_id"] for e in pack["evidence"]}
        self.assertTrue(ids <= {r["chunk_id"] for r in ROWS})

    async def test_measure_flag_no_longer_gates_chunk_id(self):
        a = await CH.arun_chain("基本存款账户开立材料", tier=4, measure=False)
        b = await CH.arun_chain("基本存款账户开立材料", tier=4, measure=True)
        self.assertIn("chunk_id", a["evidence"][0])
        self.assertIn("chunk_id", b["evidence"][0])


class ResponseQueryTests(unittest.TestCase):
    """B5：出口必须带 query（含 clues 与 filters_applied）。"""

    @staticmethod
    def _state(pack=None):
        messages = [HumanMessage(content="原始问题")]
        if pack is not None:
            messages.append(
                ToolMessage(content="证据", tool_call_id="c", name="rag_search", artifact=pack)
            )
        messages.append(AIMessage(content="a"))
        return {"messages": messages, "last_pack": pack, "status": "ok"}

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
        r = to_response(self._state(pack))
        self.assertEqual(r["query"]["filters_applied"], {"status": "现行有效"})
        self.assertEqual(r["query"]["clues"]["time_mode"], "current")
        self.assertEqual(r["query"]["normalized"], "归一后")

    def test_no_filter_is_visible_as_empty(self):
        pack = {"query": {"filters_applied": {}, "clues": {"time_mode": "historical"}}}
        r = to_response(self._state(pack))
        self.assertEqual(r["query"]["filters_applied"], {})
        self.assertEqual(r["query"]["clues"]["time_mode"], "historical")

    def test_missing_pack_degrades_to_empty_dict(self):
        r = to_response(self._state())
        self.assertEqual(r["query"], {})
        self.assertEqual(r["evidence"], [])


class MetaTierTests(unittest.IsolatedAsyncioTestCase):
    """A2：检索档位必须真被记录，且与检索链同源。

    编排入口的 `meta.retrieval_tier` 由
    `tests/agents/test_agents.py::test_route_meta_carries_retrieval_tier` 守住；
    这里只验证产品入口的默认档位没有漂移。
    """

    async def test_tier_matches_retrieve_default(self):
        patcher = patch.object(CH, "DEFAULT_CONTEXT", _context())
        patcher.start()
        self.addCleanup(patcher.stop)
        pack = await CH.aretrieve("基本存款账户开立需要什么材料")
        self.assertEqual(
            pack["stats"]["tier"], CH.PRODUCT_TIER, "产品入口档位必须等于 PRODUCT_TIER"
        )


if __name__ == "__main__":
    unittest.main()
