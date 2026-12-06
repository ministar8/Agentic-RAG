"""finalize 节点测试：终态判定（_derive_status / _record_trace）与 run 配置（_config）。"""

from __future__ import annotations

import unittest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.finalize_node import _derive_status, finalize_node
from src.agents.graph import RECURSION_LIMIT
from src.agents.response import to_response
from src.agents.run import _config, astream
from src.retrieval.bootstrap import build_retrieval_context
from src.tools.contracts import (
    TraceRecorder,
)


class StatusTests(unittest.TestCase):
    def test_no_answer_is_generate_error(self):
        self.assertEqual(_derive_status("policy", [], None, ""), "generate_error")

    def test_no_tool_call_is_no_retrieval(self):
        self.assertEqual(_derive_status("policy", [], None, "答"), "no_retrieval")

    def test_tool_failure_is_retrieval_error(self):
        self.assertEqual(_derive_status("policy", [{"ok": False}], None, "答"), "retrieval_error")

    def test_empty_query_status_is_propagated(self):
        self.assertEqual(
            _derive_status("policy", [{"ok": True}], {"query_status": "empty_query"}, "答"),
            "empty_query",
        )

    def test_smalltalk_is_ok(self):
        self.assertEqual(_derive_status("smalltalk", [], None, "答"), "ok")

    def test_explicit_insufficient_evidence_is_not_ok(self):
        pack = {"query_status": "ok", "evidence": [{"content": "正文"}], "sources": ["A01"]}
        records = [{"ok": True}]
        for answer in (
            "知识库中未检索到相关依据。",
            "现有证据不足，无法确认具体材料。",
            "资料未覆盖该问题。",
            "无法据以回答销户流程。",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    _derive_status("policy", records, pack, answer),
                    "insufficient_evidence",
                )

    def test_normal_answer_and_quoted_insufficiency_stay_ok(self):
        pack = {"query_status": "ok", "evidence": [{"content": "正文"}], "sources": ["A01"]}
        records = [{"ok": True}]
        for answer in (
            "需提交营业执照 [1]。",
            "制度规定证据不足时应补充材料 [1]。",
            "如客户无法确认受益所有人身份，银行应当拒绝开户 [1]。",
            "对不能确定实际控制人的情形，应开展强化尽职调查 [1]。",
            "请核验客户提交的资料。[1] 若企业风控措施不足，应中止服务。[1]",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(_derive_status("policy", records, pack, answer), "ok")

    def test_finalize_node_handles_partial_pack_without_sources_or_evidence(self):
        partial_pack = {"query_status": "empty_query"}
        messages = [
            HumanMessage(content="开户"),
            ToolMessage(
                content="空查询",
                tool_call_id="r1",
                name="rag_search",
                artifact=partial_pack,
            ),
            AIMessage(content="请补充问题。"),
        ]
        out = finalize_node(
            {"messages": messages, "turn": 1, "route": "policy", "trace": []},
            {
                "configurable": {
                    "trace_recorder": [
                        {
                            "ok": True,
                            "node": "rag_search",
                            "query": "",
                            "query_status": "empty_query",
                            "n_evidence": 0,
                            "sources": [],
                            "top_score": None,
                            "elapsed_ms": 1.0,
                        }
                    ]
                }
            },
        )
        self.assertEqual(out["status"], "empty_query")
        self.assertEqual(out["history"][0]["sources"], [])

    def test_empty_evidence_takes_priority_over_answer_text(self):
        pack = {"query_status": "ok", "evidence": [], "sources": []}
        self.assertEqual(
            _derive_status("policy", [{"ok": True}], pack, "知识库中未检索到相关依据。"),
            "no_evidence",
        )

    def test_out_of_range_citation_is_not_ok(self):
        pack = {
            "query_status": "ok",
            "evidence": [{"rank": i, "content": "正文"} for i in range(1, 13)],
            "sources": ["A01"],
        }
        self.assertEqual(
            _derive_status("policy", [{"ok": True}], pack, "结论见 [26]。"),
            "citation_invalid",
        )

    def test_citation_invalid_takes_priority_over_insufficient_evidence(self):
        pack = {
            "query_status": "ok",
            "evidence": [{"rank": 1, "content": "正文"}],
            "sources": ["A01"],
        }
        self.assertEqual(
            _derive_status("policy", [{"ok": True}], pack, "证据不足，结论见 [9]。"),
            "citation_invalid",
        )

    def test_citation_invalid_response_has_error_detail(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="问题"), AIMessage(content="结论见 [2]。")],
                "status": "citation_invalid",
                "route": "policy",
                "trace": [],
                "meta": {},
            }
        )
        self.assertEqual(response["errors"][0]["node"], "finalize")
        self.assertEqual(response["errors"][0]["type"], "CitationOutOfRange")


class ConfigTests(unittest.TestCase):
    def test_empty_optional_values_are_omitted(self):
        recorder: TraceRecorder = []
        self.assertEqual(
            _config("", recorder, "", None),
            {
                "configurable": {
                    "trace_recorder": recorder,
                    "evidence_recorder": [],
                    "tool_call_budget": {"used": 0},
                },
                "recursion_limit": RECURSION_LIMIT,
            },
        )

    def test_injected_objects_are_passed_through(self):
        recorder: TraceRecorder = []
        context = build_retrieval_context()
        config = _config("thread-1", recorder, "stub", context)
        configurable = config["configurable"]
        self.assertEqual(
            set(configurable),
            {
                "trace_recorder",
                "thread_id",
                "channel_id",
                "retrieval_context",
                "evidence_recorder",
                "tool_call_budget",
            },
        )
        self.assertIs(configurable["trace_recorder"], recorder)
        self.assertIs(configurable["retrieval_context"], context)
        self.assertEqual(configurable["thread_id"], "thread-1")
        self.assertEqual(configurable["channel_id"], "stub")
        self.assertEqual(config["recursion_limit"], RECURSION_LIMIT)

    def test_whitespace_optional_values_are_omitted(self):
        recorder: TraceRecorder = []
        config = _config("   ", recorder, "  ", None)
        self.assertNotIn("thread_id", config["configurable"])
        self.assertNotIn("channel_id", config["configurable"])


class RunGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_astream_rejects_checkpointer_without_session_id(self):
        with self.assertRaisesRegex(ValueError, "session_id"):
            async for _ in astream("开户材料", checkpointer=InMemorySaver(), session_id="   "):
                pass


if __name__ == "__main__":
    unittest.main()
