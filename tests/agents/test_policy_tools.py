"""多工具 Agent 单元测试：目录盘点、按编号精读、版本/制度对比与跨工具证据合并。"""

from __future__ import annotations

import asyncio
import unittest
from typing import Any, cast

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig

from src.agents.finalize_node import _derive_status
from src.agents.messages import best_evidence_pack
from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import ChunkRow
from src.retrieval.corpus import CorpusStore
from src.tools.contracts import MAX_STRUCTURED_TOOL_CALLS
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

    def test_not_found_returns_ok_with_empty_evidence_for_no_evidence_status(self):
        cfg, trace, _ = self._config()

        async def _run() -> None:
            # 传入明确不存在的编号：query_status 应为 ok、evidence 为空 → 终态判为 no_evidence
            text, pack = await aget_policy_document("A999", config=cfg)
            assert pack is not None
            self.assertIn("未找到编号为 A999", text)
            self.assertEqual(pack["query_status"], "ok")
            self.assertEqual(pack["evidence"], [])
            self.assertEqual(
                _derive_status("policy", trace, pack, "未找到相关制度。"),
                "no_evidence",
            )

            # 真正空入参才返回 empty_query
            _, empty_doc = await aget_policy_document("   ", config=cfg)
            assert empty_doc is not None
            self.assertEqual(empty_doc["query_status"], "empty_query")

            _, empty_cmp = await acompare_policy_versions(config=cfg)
            assert empty_cmp is not None
            self.assertEqual(empty_cmp["query_status"], "empty_query")

            # 目录盘点未匹配关键词时仍为 ok + 空 evidence
            _, no_cat = await alist_policy_catalog(keyword="不存在的业务", config=cfg)
            assert no_cat is not None
            self.assertEqual(no_cat["query_status"], "ok")
            self.assertEqual(no_cat["evidence"], [])

        asyncio.run(_run())

    def test_structured_tools_enforce_soft_per_turn_budget(self):
        cfg, trace, _ = self._config()
        cfg["configurable"]["tool_call_budget"] = {"used": 0}

        async def _run() -> None:
            for _ in range(MAX_STRUCTURED_TOOL_CALLS):
                _, pack = await aget_policy_document("A02", config=cfg)
                assert pack is not None
                self.assertEqual(pack["sources"], ["A02"])

            # 超出上限后返回软提示并保留累计证据包，不抛未捕获异常
            text, limited_pack = await aget_policy_document("A09", config=cfg)
            self.assertIn("已达上限", text)
            assert limited_pack is not None
            self.assertEqual(limited_pack["sources"], ["A02"])
            self.assertFalse(trace[-1]["ok"])
            self.assertEqual(trace[-1]["error"], "ToolCallLimitError")
            # 不消耗 rag_search 的 used 计数
            self.assertEqual(cfg["configurable"]["tool_call_budget"]["used"], 0)
            self.assertEqual(
                cfg["configurable"]["tool_call_budget"]["structured_used"],
                MAX_STRUCTURED_TOOL_CALLS,
            )

        asyncio.run(_run())

    def test_structured_tool_inputs_accept_explicit_null_optional_fields(self):
        from src.tools.policy_tools import CompareVersionsInput, GetDocumentInput, ListCatalogInput

        cat = ListCatalogInput.model_validate({"keyword": None, "status": None})
        self.assertEqual(cat.keyword, "")
        self.assertEqual(cat.status, "")

        doc = GetDocumentInput.model_validate({"doc_id": "A02", "section": None})
        self.assertEqual(doc.doc_id, "A02")
        self.assertEqual(doc.section, "")

        cmp_in = CompareVersionsInput.model_validate({"target": None, "doc_ids": None})
        self.assertEqual(cmp_in.target, "")
        self.assertEqual(cmp_in.doc_ids, [])


if __name__ == "__main__":
    unittest.main()
