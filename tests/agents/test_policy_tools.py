"""多工具 Agent 单元测试：目录盘点、按编号精读、版本/制度对比与跨工具证据合并。"""

from __future__ import annotations

import asyncio
import unittest
from typing import Any, cast

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig

from src.agents.messages import best_evidence_pack
from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import ChunkRow
from src.retrieval.corpus import CorpusStore
from src.tools.policy_tools import (
    acompare_policy_versions,
    aget_policy_document,
    alist_policy_catalog,
)


def _sample_rows() -> list[ChunkRow]:
    raw: list[dict[str, Any]] = [
        {
            "chunk_id": "A02#001",
            "doc_id": "A02",
            "doc_title": "成都工程款专用账户规程",
            "status": "现行有效",
            "version": "V2.0",
            "family": "成都工程款",
            "section": "一、适用范围",
            "section_span": ["一、适用范围"],
            "dup_group": "",
            "is_template": False,
            "char_len": 30,
            "page_start": 1,
            "text": "V2.0 现行版：单笔支付限额 300 万元。",
        },
        {
            "chunk_id": "A02#002",
            "doc_id": "A02",
            "doc_title": "成都工程款专用账户规程",
            "status": "现行有效",
            "version": "V2.0",
            "family": "成都工程款",
            "section": "二、审批部门",
            "section_span": ["二、审批部门"],
            "dup_group": "",
            "is_template": False,
            "char_len": 30,
            "page_start": 2,
            "text": "需由成都分行公司业务部审批。",
        },
        {
            "chunk_id": "A05#001",
            "doc_id": "A05",
            "doc_title": "成都工程款专用账户旧版规程",
            "status": "已废止",
            "version": "V1.0",
            "family": "成都工程款",
            "section": "一、适用范围",
            "section_span": ["一、适用范围"],
            "dup_group": "",
            "is_template": False,
            "char_len": 30,
            "page_start": 1,
            "text": "V1.0 旧版（已废止）：单笔支付限额 150 万元。",
        },
        {
            "chunk_id": "A09#001",
            "doc_id": "A09",
            "doc_title": "全国企业基本存款账户操作规程",
            "status": "现行有效",
            "version": "V2.0",
            "family": "基本户",
            "section": "一、开户材料",
            "section_span": ["一、开户材料"],
            "dup_group": "",
            "is_template": False,
            "char_len": 30,
            "page_start": 1,
            "text": "基本户开户需提供营业执照正本等四项基础材料。",
        },
    ]
    return [cast(ChunkRow, r) for r in raw]


class PolicyToolsTests(unittest.TestCase):
    def _config(self) -> tuple[RunnableConfig, list[Any], list[Any]]:
        store = CorpusStore(_sample_rows())
        ctx = RetrievalContext(
            store=store,
            embedder=cast(Any, None),
            vectorstore=cast(Any, None),
            reranker=cast(Any, None),
        )
        trace: list[Any] = []
        ev_rec: list[Any] = []
        cfg: RunnableConfig = {
            "configurable": {
                "retrieval_context": ctx,
                "trace_recorder": trace,
                "evidence_recorder": ev_rec,
            }
        }
        return cfg, trace, ev_rec

    def test_list_policy_catalog_filters_by_status_and_keyword(self):
        cfg, trace, _ = self._config()

        async def _run() -> None:
            text, pack = await alist_policy_catalog(status="已废止", config=cfg)
            self.assertIn("共匹配 1 份制度文档", text)
            self.assertIn("A05", text)
            self.assertEqual(pack["sources"], ["A05"])
            self.assertEqual(trace[-1]["node"], "list_policy_catalog")

            text2, pack2 = await alist_policy_catalog(keyword="成都 工程款", config=cfg)
            self.assertIn("共匹配 2 份制度文档", text2)
            self.assertEqual(set(pack2["sources"]), {"A02", "A05"})

        asyncio.run(_run())

    def test_get_policy_document_reads_full_or_section_and_accumulates_ranks(self):
        cfg, trace, _ = self._config()

        async def _run() -> None:
            text1, pack1 = await aget_policy_document("a02", section="审批", config=cfg)
            self.assertIn("成都分行公司业务部", text1)
            self.assertEqual(len(pack1["evidence"]), 1)
            self.assertEqual(pack1["evidence"][0]["chunk_id"], "A02#002")

            # 再读 A09，验证跨工具连续累加 rank（[1] -> [2]）
            text2, pack2 = await aget_policy_document("A09", config=cfg)
            self.assertIn("[2]", text2)
            self.assertEqual(len(pack2["evidence"]), 2)
            self.assertEqual(pack2["sources"], ["A02", "A09"])
            self.assertEqual(trace[-1]["node"], "get_policy_document")

            # 验证 best_evidence_pack 能识别新工具的 ToolMessage
            msg = ToolMessage(
                content=text2,
                name="get_policy_document",
                tool_call_id="tc-doc",
                artifact=pack2,
            )
            best = best_evidence_pack([msg])
            self.assertIsNotNone(best)
            assert best is not None
            self.assertEqual(len(best["evidence"]), 2)

        asyncio.run(_run())

    def test_compare_policy_versions_by_family_and_explicit_doc_ids(self):
        cfg, trace, _ = self._config()

        async def _run() -> None:
            text, pack = await acompare_policy_versions(target="成都工程款", config=cfg)
            self.assertIn("版本/制度对比清单（共 2 份）", text)
            self.assertIn("A02", text)
            self.assertIn("A05", text)
            self.assertEqual(set(pack["sources"]), {"A02", "A05"})
            self.assertEqual(trace[-1]["node"], "compare_policy_versions")

            cfg2, _, _ = self._config()
            text2, pack2 = await acompare_policy_versions(doc_ids=["A02", "A09"], config=cfg2)
            self.assertIn("A02", text2)
            self.assertIn("A09", text2)
            self.assertEqual(pack2["sources"], ["A02", "A09"])

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
