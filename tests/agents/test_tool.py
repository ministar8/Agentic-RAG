"""rag_search 工具契约测试：渲染协议、TraceRecorder、错误分类。"""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import (
    ToolMessage,
)

from src.tools.agent_tools import (
    apolicy_search,
    merge_evidence_packs,
    rag_search,
    render_evidence,
    render_evidence_items,
)
from src.tools.contracts import (
    TraceRecorder,
)
from tests.agents._fakes import PACK


class ToolContractTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _one_pack(doc_id: str) -> dict:
        return {
            "query": {},
            "query_status": "ok",
            "sources": [doc_id],
            "stats": {},
            "evidence": [
                {
                    "rank": 1,
                    "chunk_id": f"{doc_id}#001",
                    "doc_id": doc_id,
                    "doc_title": doc_id,
                    "version": "V1",
                    "status": "现行有效",
                    "section": "节",
                    "page_start": 1,
                    "score": 1.0,
                    "hit_by": ["semantic"],
                    "content": f"{doc_id}正文",
                }
            ],
        }

    @staticmethod
    def _call(query: str, call_id: str) -> dict:
        return {
            "type": "tool_call",
            "id": call_id,
            "name": "rag_search",
            "args": {"query": query},
        }

    async def test_input_schema_only_exposes_query(self):
        schema = rag_search.get_input_schema()
        self.assertEqual(set(schema.model_fields), {"query"})
        self.assertEqual(schema.model_json_schema()["required"], ["query"])

    async def test_output_separates_model_content_from_artifact(self):
        self.assertEqual(rag_search.response_format, "content_and_artifact")
        recorder = []
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            message = await rag_search.ainvoke(
                {
                    "type": "tool_call",
                    "id": "contract-call",
                    "name": "rag_search",
                    "args": {"query": "开户材料"},
                },
                config={"configurable": {"trace_recorder": recorder}},
            )

        self.assertIsInstance(message, ToolMessage)
        content = str(message.content)
        self.assertIn("query_status=ok", content)
        self.assertIn("[1]", content)
        self.assertIn("doc_id=A09", content)
        self.assertIn("需营业执照", content)
        self.assertNotIn('"stats"', content)
        self.assertNotIn("top_score", content)
        self.assertNotIn('"query"', content)
        self.assertEqual(message.artifact, PACK)
        self.assertEqual(
            set(recorder[0]),
            {
                "node",
                "query",
                "ok",
                "query_status",
                "n_evidence",
                "sources",
                "top_score",
                "elapsed_ms",
            },
        )

    async def test_multiple_searches_use_global_citation_ranks(self):
        first = self._one_pack("A01")
        second = self._one_pack("A02")
        evidence_recorder = []
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": evidence_recorder,
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, second])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertIn("[2]", str(message.content))
        self.assertEqual([e["doc_id"] for e in message.artifact["evidence"]], ["A01", "A02"])
        self.assertEqual(message.artifact["sources"], ["A01", "A02"])
        self.assertEqual(len(evidence_recorder), 2)

    async def test_empty_second_search_keeps_previous_evidence(self):
        first = self._one_pack("A01")
        empty = {
            "query": {},
            "query_status": "empty_query",
            "sources": [],
            "stats": {},
            "evidence": [],
        }
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, empty])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertEqual(message.artifact["query_status"], "ok")
        self.assertEqual([e["doc_id"] for e in message.artifact["evidence"]], ["A01"])
        self.assertIn("empty_query", str(message.content))

    async def test_duplicate_chunks_are_not_renumbered_or_rerendered(self):
        first = self._one_pack("A01")
        second = self._one_pack("A02")
        second["evidence"].insert(0, dict(first["evidence"][0]))
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, second])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertIn("[2]", str(message.content))
        self.assertNotIn("[1]", str(message.content))
        self.assertEqual(
            [e["chunk_id"] for e in message.artifact["evidence"]], ["A01#001", "A02#001"]
        )
        self.assertEqual([e["rank"] for e in message.artifact["evidence"]], [1, 2])
        self.assertEqual(message.artifact["sources"], ["A01", "A02"])

    async def test_all_duplicate_search_returns_no_new_evidence_message(self):
        first = self._one_pack("A01")
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, first])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertIn("未返回新增证据", str(message.content))
        self.assertEqual(len(message.artifact["evidence"]), 1)
        self.assertEqual(message.artifact["evidence"][0]["rank"], 1)

    async def test_third_search_is_blocked_by_budget(self):
        packs = [self._one_pack(f"A0{i}") for i in range(1, 4)]
        retrieve = AsyncMock(side_effect=packs)
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=retrieve):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            await rag_search.ainvoke(self._call("乙", "c2"), config=config)
            message = await rag_search.ainvoke(self._call("丙", "c3"), config=config)

        self.assertEqual(retrieve.await_count, 2)
        self.assertIn("检索次数已达上限", str(message.content))
        self.assertEqual(len(message.artifact["evidence"]), 2)

    async def test_render_evidence_items_matches_tool_header(self):
        self.assertEqual(render_evidence_items([]), "（无）")
        tool_lines = render_evidence(PACK).splitlines()
        item_lines = render_evidence_items(PACK["evidence"]).splitlines()
        self.assertEqual(tool_lines[2], item_lines[0])

    async def test_failed_call_record_shape_is_frozen(self):
        recorder: TraceRecorder = []
        with patch(
            "src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=RuntimeError("boom"))
        ):
            with self.assertRaises(RuntimeError):
                await apolicy_search("开户材料", {"configurable": {"trace_recorder": recorder}})

        self.assertEqual(set(recorder[0]), {"node", "query", "ok", "error", "elapsed_ms"})
        self.assertIs(recorder[0]["ok"], False)
        self.assertEqual(recorder[0]["error"], "RuntimeError")

    async def test_empty_result_still_has_artifact(self):
        empty = {"evidence": [], "sources": [], "query_status": "empty_query", "stats": {}}
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=empty)):
            message = await rag_search.ainvoke(
                {
                    "type": "tool_call",
                    "id": "empty-call",
                    "name": "rag_search",
                    "args": {"query": ""},
                }
            )

        self.assertIsInstance(message, ToolMessage)
        self.assertIn("query_status=empty_query", str(message.content))
        self.assertIn("未检索到相关依据", str(message.content))
        self.assertEqual(message.artifact, empty)

    def test_merge_evidence_packs_rejects_empty(self):
        with self.assertRaises(ValueError):
            merge_evidence_packs([])

    async def test_empty_second_search_preserves_top_score_and_derives_sources(self):
        first = self._one_pack("A01")
        first["stats"] = {"top_score": 0.92}
        first["evidence"][0]["score"] = 0.92
        empty = {
            "query": {},
            "query_status": "empty_query",
            "sources": ["GHOST_DOC"],
            "stats": {"top_score": None},
            "evidence": [],
        }
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, empty])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertEqual(message.artifact["stats"]["top_score"], 0.92)
        self.assertEqual(message.artifact["sources"], ["A01"])

    async def test_budget_missing_used_key_and_isolated_hit_by(self):
        pack = self._one_pack("A01")
        budget: dict = {}
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": budget,
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=pack)):
            message = await rag_search.ainvoke(self._call("甲", "c1"), config=config)

        self.assertEqual(budget["used"], 1)
        message.artifact["evidence"][0]["hit_by"].append("keyword")
        self.assertEqual(pack["evidence"][0]["hit_by"], ["semantic"])

    async def test_three_parallel_searches_do_not_crash_on_empty_evidence_recorder(self):
        packs = {"甲": self._one_pack("A01"), "乙": self._one_pack("A02")}
        release = asyncio.Event()
        started_queries: list[str] = []

        async def slow_retrieve(query: str, **kwargs):
            started_queries.append(query)
            await release.wait()
            return packs[query]

        trace_recorder: TraceRecorder = []
        config = {
            "configurable": {
                "trace_recorder": trace_recorder,
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=slow_retrieve):
            t1 = asyncio.create_task(rag_search.ainvoke(self._call("甲", "c1"), config=config))
            t2 = asyncio.create_task(rag_search.ainvoke(self._call("乙", "c2"), config=config))
            await asyncio.sleep(0)
            m3 = await rag_search.ainvoke(self._call("丙", "c3"), config=config)
            release.set()
            m1, m2 = await asyncio.gather(t1, t2)

        self.assertEqual(started_queries, ["甲", "乙"])
        self.assertIn("检索次数已达上限", str(m3.content))
        self.assertIsNone(m3.artifact)
        self.assertEqual(len(m2.artifact["evidence"]), 2)
        self.assertEqual(len(m1.artifact["evidence"]), 1)
        failed = [item for item in trace_recorder if not item["ok"]]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["error"], "ToolCallLimitError")

    def test_render_evidence_appends_other_candidate_docs_hint(self):
        pack = self._one_pack("A09")
        pack["stats"]["other_candidate_docs"] = [
            "A11《上海自贸区基本存款账户操作规程》",
            "A14《全国企业一般存款账户操作规程》",
        ]
        rendered = render_evidence(pack)
        self.assertIn("其他相关制度（按需可用 get_policy_document 精读）", rendered)
        self.assertIn("A11《上海自贸区基本存款账户操作规程》", rendered)
        self.assertIn("A14《全国企业一般存款账户操作规程》", rendered)


if __name__ == "__main__":
    unittest.main()
