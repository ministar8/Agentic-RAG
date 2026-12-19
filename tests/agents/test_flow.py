"""端到端流转测试：build_graph 全路径（路由 → policy → finalize）与 astream 事件过滤。"""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from typing import get_args
from unittest.mock import AsyncMock, patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.contracts import AgentMeta
from src.agents.finalize_node import _record_trace, finalize_node
from src.agents.graph import _next_branch, build_graph
from src.agents.messages import last_answer_text
from src.agents.nodes import OFFTOPIC_REPLY, SMALLTALK_REPLY
from src.agents.response import ChatResponse, empty_response, to_response
from src.agents.route_node import make_route_node
from src.agents.router import (
    ROUTE_PROMPT_SHA,
    RouteResult,
)
from src.agents.run import arun, astream
from src.infra import settings as C
from src.infra.llm import StubChat
from src.memory.sessions import list_sessions
from src.prompts.templates import POLICY_ANSWER
from src.retrieval.bootstrap import build_retrieval_context
from src.retrieval.chain import PRODUCT_TIER
from src.tools.agent_tools import apolicy_search
from src.tools.contracts import (
    RouteTrace,
    ToolErrorRecord,
    ToolErrorTrace,
    ToolSuccessRecord,
    ToolSuccessTrace,
    ToolTrace,
    TraceRecorder,
)
from tests.agents._fakes import PACK, FakeRouter, FreeTextChat, NoToolChat, RecordingChat


class FlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_smalltalk_branch_uses_fixed_reply_without_retrieval(self):
        routed = AsyncMock(return_value=RouteResult(intent="smalltalk", reason="闲聊"))
        with (
            patch("src.agents.route_node.route", new=routed),
            patch("src.tools.agent_tools.aretrieve", new=AsyncMock()) as retrieve,
        ):
            out = await build_graph(StubChat()).ainvoke(
                {"messages": [HumanMessage(content="今天天气不错")]}
            )
        self.assertEqual(out["route"], "smalltalk")
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["messages"][-1].content, SMALLTALK_REPLY)
        self.assertEqual([item["node"] for item in out["trace"]], ["route"])
        routed.assert_awaited_once()
        retrieve.assert_not_awaited()

    async def test_offtopic_branch_uses_fixed_reply_without_retrieval(self):
        routed = AsyncMock(return_value=RouteResult(intent="offtopic", reason="其他专业领域"))
        with (
            patch("src.agents.route_node.route", new=routed),
            patch("src.tools.agent_tools.aretrieve", new=AsyncMock()) as retrieve,
        ):
            out = await build_graph(StubChat()).ainvoke(
                {"messages": [HumanMessage(content="请给我投资建议")]}
            )
        self.assertEqual(out["route"], "offtopic")
        self.assertEqual(out["status"], "offtopic")
        self.assertEqual(out["messages"][-1].content, OFFTOPIC_REPLY)
        self.assertEqual([item["node"] for item in out["trace"]], ["route"])
        routed.assert_awaited_once()
        retrieve.assert_not_awaited()

    def test_invalid_route_falls_back_to_policy(self):
        for state in ({}, {"route": None}, {"route": "bogus"}):
            with self.subTest(state=state):
                self.assertEqual(_next_branch(state), "policy")

    async def test_policy_flow_calls_tool_and_reports_evidence(self):
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            result = await arun("企业开立基本存款账户需要什么材料？", channel_id="stub")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(result["sources"], PACK["sources"])
        self.assertTrue(result["answer"])
        self.assertEqual([t.get("node") for t in result["trace"]], ["route", "rag_search"])
        self.assertEqual(set(result["trace"][0]), {"turn", "node", "action", "reason", "source"})
        self.assertEqual(
            set(result["trace"][1]),
            {
                "turn",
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
        self.assertTrue(all("turn" in t for t in result["trace"]))
        self.assertTrue(all("pack" not in t for t in result["trace"]))
        self.assertTrue(result["trace"][1]["ok"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["meta"]["route"], "policy")
        self.assertEqual(result["meta"]["route_source"], result["trace"][0]["source"])
        self.assertEqual(result["verdict"]["reason"], result["trace"][0]["reason"])

    async def test_policy_tool_message_keeps_pack_as_artifact(self):
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            out = await build_graph(StubChat()).ainvoke(
                {"messages": [HumanMessage(content="企业开立基本存款账户需要什么材料？")]},
                config={"configurable": {"trace_recorder": []}},
            )

        tool_messages = [m for m in out["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertNotIn('"stats"', str(tool_messages[0].content))
        self.assertEqual(tool_messages[0].artifact, PACK)
        for key in ("question", "route_reason", "answer", "last_pack", "errors"):
            self.assertNotIn(key, out)
        response = to_response(out)
        self.assertEqual(response["evidence"], PACK["evidence"])
        self.assertEqual(response["sources"], PACK["sources"])

    async def test_model_context_trims_turns_but_checkpoint_keeps_all(self):
        checkpointer = InMemorySaver()
        model = RecordingChat()
        graph = build_graph(model, checkpointer)
        # 每轮问题+回答约 25 tokens；高水位=80、低水位=45、保底=2 轮：
        # 第 1~3 轮 < 80 不压缩；第 4 轮达高水位批量压缩第 1~2 轮，回落留第 3~4 轮
        questions = [f"开户制度材料问题{i}说明" for i in range(1, 7)]
        config = {"configurable": {"thread_id": "context-thread"}}

        with (
            patch.object(C, "MEMORY_TRIGGER_TOKENS", 80),
            patch.object(C, "MEMORY_KEEP_TOKENS", 45),
            patch.object(C, "MEMORY_MIN_RECENT_TURNS", 2),
            patch.object(C, "MEMORY_SUMMARY_ENABLED", True),
            patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)),
        ):
            for question in questions:
                out = await graph.ainvoke(
                    {"messages": [HumanMessage(content=question)]},
                    {"configurable": {"thread_id": "context-thread", "trace_recorder": []}},
                )

        self.assertEqual(len(model.policy_inputs), len(questions) * 2)
        # 攒批压缩：6 轮对话只触发批量摘要（明显少于逐轮压缩），最后一轮滑窗只含未摘要轮次
        self.assertGreaterEqual(len(model.summary_inputs), 1)
        self.assertLess(len(model.summary_inputs), len(questions) - 2)
        last_seen_humans = [m.text for m in model.policy_inputs[-2] if m.type == "human"]
        self.assertEqual(last_seen_humans[-1], questions[-1])
        self.assertLess(len(last_seen_humans), len(questions))

        snapshot = await graph.aget_state(config)
        messages = snapshot.values["messages"]
        self.assertEqual(
            [message.text for message in messages if message.type == "human"], questions
        )
        self.assertEqual(len(messages), len(questions) * 4)
        self.assertEqual(len({message.id for message in messages}), len(messages))
        self.assertTrue(snapshot.values.get("summary"))
        self.assertGreaterEqual(snapshot.values.get("summarized_turn", 0), 2)

        response = to_response(out)
        self.assertEqual(response["answer"], f"回答：{questions[-1]}[1]")
        self.assertEqual(response["evidence"], PACK["evidence"])
        self.assertEqual([item["question"] for item in out["turns"]], questions)
        self.assertEqual([item["node"] for item in response["trace"]], ["route", "rag_search"])
        sessions = await list_sessions(checkpointer)
        self.assertEqual(sessions[0]["last_question"], questions[-1])

    async def test_policy_subgraph_does_not_write_checkpoints(self):
        checkpointer = InMemorySaver()
        graph = build_graph(StubChat(), checkpointer)
        config = {"configurable": {"thread_id": "outer-only", "trace_recorder": []}}
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            await graph.ainvoke({"messages": [HumanMessage(content="问题")]}, config)
        snapshots = [item async for item in checkpointer.alist(config)]
        self.assertTrue(snapshots)
        self.assertFalse(
            any(item.config["configurable"].get("checkpoint_ns") for item in snapshots)
        )

    async def test_policy_free_text_is_repaired_without_streaming(self):
        events = []
        async for event in astream(
            "开户材料", channel_id="stub", model_factory=lambda *_: FreeTextChat()
        ):
            events.append(event)
        tokens = [payload for kind, payload in events if kind == "token"]
        done = next(payload for kind, payload in events if kind == "done")
        self.assertEqual(tokens, [])
        self.assertIn("修复后的结论", to_response(done)["answer"])
        self.assertNotIn("未校验答案", to_response(done)["answer"])

    async def test_model_factory_is_injected(self):
        calls: list[tuple[str | None, str | None]] = []

        def factory(channel_id, model):
            calls.append((channel_id, model))
            return StubChat()

        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            result = await arun(
                "企业开立基本存款账户需要什么材料？",
                channel_id="stub",
                model="stub-model",
                model_factory=factory,
            )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(calls, [("stub", "stub-model")])

    async def test_tool_forwards_injected_retrieval_context(self):
        context = build_retrieval_context()
        retrieve = AsyncMock(return_value=PACK)
        with patch("src.tools.agent_tools.aretrieve", retrieve):
            await apolicy_search("开户材料", {"configurable": {"retrieval_context": context}})
        retrieve.assert_awaited_once_with("开户材料", context=context)

    async def test_structured_answer_does_not_stream_raw_tool_json(self):
        events = []
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            async for event in astream("开立基本户要什么材料", channel_id="stub"):
                events.append(event)
        tokens = [payload for kind, payload in events if kind == "token"]
        done = next(payload for kind, payload in events if kind == "done")
        answer = to_response(done)["answer"]
        streamed = "".join(tokens)
        self.assertEqual(streamed, answer)
        self.assertNotIn("claims", streamed)
        self.assertNotIn("evidence_ranks", streamed)
        self.assertIn("stub 答案", answer)
        self.assertNotIn("AnswerDraft", answer)

    async def test_model_never_calling_tool_is_visible(self):
        graph = build_graph(NoToolChat())
        out = await graph.ainvoke({"messages": [HumanMessage(content="开户材料")]})
        self.assertEqual(out["status"], "no_retrieval")
        self.assertNotIn("last_pack", out)
        self.assertNotIn("answer", out)
        self.assertNotIn("question", out)

    async def test_last_answer_skips_tool_call_message(self):
        messages = [
            AIMessage(content="", tool_calls=[{"name": "rag_search", "args": {}, "id": "c"}]),
            ToolMessage(content="{}", tool_call_id="c"),
            AIMessage(content="最终答案"),
        ]
        self.assertEqual(last_answer_text(messages), "最终答案")

    async def test_route_meta_carries_retrieval_tier(self):
        """A2：出口 meta 带检索档位，且与 pipeline 产品档同源。"""
        graph = build_graph(NoToolChat())
        out = await graph.ainvoke({"messages": [HumanMessage(content="开户材料")]})
        response = to_response(out)
        self.assertEqual(response["meta"]["retrieval_tier"], PRODUCT_TIER)
        self.assertIn(f"route:{ROUTE_PROMPT_SHA}", response["meta"]["prompt_sha"])
        self.assertIn(f"policy_answer:{POLICY_ANSWER.sha}", response["meta"]["prompt_sha"])
        self.assertEqual(set(response["meta"]), set(AgentMeta.__optional_keys__))
        self.assertNotIn("route", out["meta"])
        self.assertNotIn("route_source", out["meta"])

    async def test_route_node_records_start_time_and_explicit_channel(self):
        fixed = datetime(2020, 1, 1, tzinfo=UTC)
        node = make_route_node(FakeRouter('{"intent": "policy", "reason": "业务"}'))

        async def fake_route(question, model, *, context=""):
            clock.now.assert_called_once_with(UTC)
            return RouteResult(intent="policy", reason="业务")

        with (
            patch("src.agents.route_node.datetime") as clock,
            patch("src.agents.route_node.route", new=AsyncMock(side_effect=fake_route)) as routed,
        ):
            clock.now.return_value = fixed
            out = await node(
                {"messages": [HumanMessage(content="开户材料")]},
                {"configurable": {"channel_id": "stub"}},
            )
        self.assertEqual(out["meta"]["started_at"], fixed.isoformat())
        self.assertEqual(out["meta"]["channel_id"], "stub")
        routed.assert_awaited_once()

    async def test_route_node_does_not_write_invalid_status(self):
        node = make_route_node(FakeRouter('{"intent": "policy", "reason": "业务"}'))
        out = await node({"messages": [HumanMessage(content="开户材料")]}, {})
        self.assertNotIn("status", out)

    async def test_rule_route_verdict_is_attributed_to_rule(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="你好"), AIMessage(content="您好")],
                "status": "ok",
                "route": "smalltalk",
                "trace": [
                    {
                        "node": "route",
                        "turn": 1,
                        "action": "smalltalk",
                        "reason": "规则",
                        "source": "rule",
                    }
                ],
                "meta": {},
            }
        )
        self.assertEqual(response["verdict"]["judge"], "rule")

    async def test_missing_route_trace_uses_fallback_judge(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="问题"), AIMessage(content="答案")],
                "status": "ok",
                "route": "policy",
                "trace": [],
                "meta": {},
            }
        )
        self.assertEqual(response["verdict"]["judge"], "fallback")
        self.assertEqual(response["meta"]["route"], "policy")
        self.assertNotIn("route_source", response["meta"])

    def test_empty_response_uses_fallback_judge_and_stable_keys(self):
        response = empty_response()
        self.assertEqual(response["status"], "empty_query")
        self.assertEqual(response["verdict"]["judge"], "fallback")
        self.assertEqual(set(response), set(ChatResponse.__required_keys__))

    async def test_generate_error_response_has_error_detail(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="问题")],
                "status": "generate_error",
                "route": "policy",
                "trace": [],
                "meta": {},
            }
        )
        self.assertEqual(len(response["errors"]), 1)
        self.assertEqual(response["errors"][0]["node"], "policy")
        self.assertEqual(response["errors"][0]["type"], "EmptyAnswer")

    async def test_response_contract_keys_are_frozen(self):
        """前端字段契约不能因换代而变：键集写死，删改任一键都会失败。"""
        r = to_response(
            {
                "messages": [HumanMessage(content="q"), AIMessage(content="a")],
                "status": "ok",
                "route": "policy",
                "trace": [
                    {
                        "node": "route",
                        "action": "policy",
                        "reason": "业务问题",
                        "source": "model",
                    }
                ],
                "meta": {"model": "m"},
            }
        )
        self.assertEqual(r["answer"], "a")
        self.assertEqual(r["meta"]["route"], "policy")
        required = {
            "answer",
            "status",
            "sources",
            "evidence",
            "query",
            "trace",
            "errors",
            "meta",
            "verdict",
        }
        self.assertEqual(set(r), required)
        self.assertEqual(set(ChatResponse.__required_keys__), required)
        # session_id / run_id 由服务层补：CLI 的 arun 不需要它们
        self.assertEqual(set(ChatResponse.__optional_keys__), {"session_id", "run_id"})

    async def test_finalize_logs_evidence_chunk_count(self):
        pack = {**PACK, "sources": ["A09"]}
        messages = [
            HumanMessage(content="开户材料"),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=pack),
            AIMessage(content="结论 [1]。"),
        ]
        records: TraceRecorder = [
            {
                "node": "rag_search",
                "query": "开户材料",
                "ok": True,
                "query_status": "ok",
                "n_evidence": 2,
                "sources": ["A09"],
                "top_score": 0.9,
                "elapsed_ms": 1.0,
            }
        ]
        with self.assertLogs("src.agents.finalize_node", level="INFO") as logs:
            out = finalize_node(
                {"messages": messages, "turn": 1, "route": "policy", "trace": []},
                {"configurable": {"trace_recorder": records}},
            )
        self.assertIn("证据=2", "\n".join(logs.output))
        self.assertEqual(out["turns"][0]["sources"], ["A09"])

    async def test_tool_trace_contract_keys_are_frozen(self):
        self.assertEqual(set(get_args(ToolTrace)), {RouteTrace, ToolSuccessTrace, ToolErrorTrace})
        self.assertEqual(
            set(RouteTrace.__required_keys__), {"node", "turn", "action", "reason", "source"}
        )
        self.assertEqual(RouteTrace.__optional_keys__, set())
        self.assertEqual(
            set(ToolSuccessRecord.__required_keys__),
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
        self.assertEqual(
            set(ToolSuccessTrace.__required_keys__),
            {*ToolSuccessRecord.__required_keys__, "turn"},
        )
        self.assertEqual(
            set(ToolErrorRecord.__required_keys__), {"node", "query", "ok", "error", "elapsed_ms"}
        )
        self.assertEqual(
            set(ToolErrorTrace.__required_keys__), {*ToolErrorRecord.__required_keys__, "turn"}
        )

    async def test_failed_tool_trace_shape_is_frozen(self):
        records: TraceRecorder = [
            {
                "node": "rag_search",
                "query": "开户材料",
                "ok": False,
                "error": "RuntimeError",
                "elapsed_ms": 1.2,
            }
        ]
        self.assertEqual(
            _record_trace(records, 3),
            [
                {
                    "node": "rag_search",
                    "query": "开户材料",
                    "ok": False,
                    "error": "RuntimeError",
                    "elapsed_ms": 1.2,
                    "turn": 3,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
