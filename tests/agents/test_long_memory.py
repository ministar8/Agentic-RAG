"""同会话长记忆与滚动摘要测试：滑窗去冗余、增量摘要触发与多轮端到端验证。"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from src.agents.answer import AnswerClaim, AnswerDraft
from src.agents.contracts import HistoryItem
from src.agents.graph import build_graph
from src.agents.messages import project_turn_evidence
from src.agents.policy_node import make_policy_node
from src.agents.route_node import make_route_node
from src.agents.router import RouteResult
from src.agents.summarize import (
    build_fallback_summary,
    collect_overflow_turns,
    format_turns_for_summary,
    maybe_update_summary,
)
from src.infra import settings as C
from src.infra.llm import StubChat
from tests.agents._fakes import PACK, RecordingChat


class _FakeSummaryChat(BaseChatModel):
    """可控摘要测试替身：记录调用标签与输入，支持返回固定文本或模拟异常。"""

    reply: str = "客户公司位于北京，此前已确认基本户开立材料[1]。"
    boom: bool = False
    calls: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-summary"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError("同步调用已移除")

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        self.calls.append({"tags": list(self.tags or []), "messages": list(messages)})
        if self.boom:
            raise RuntimeError("模拟摘要接口超时")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


def _make_turns(count: int) -> list[HistoryItem]:
    return [
        {
            "turn": i,
            "question": f"问题{i}：基本户规则",
            "answer": f"结论{i}：需营业执照与印鉴 [1][2]。",
            "sources": ["A09"],
        }
        for i in range(1, count + 1)
    ]


class SummaryHelpersTests(unittest.TestCase):
    """纯函数单元测试：滑窗溢出筛选、文本清洗与规则降级摘要。"""

    def test_collect_overflow_turns_respects_window_and_cursor(self):
        turns = _make_turns(4)
        # 窗口=5 时前 4 轮均会留在下一轮滑窗内，不触发溢出
        self.assertEqual(
            collect_overflow_turns(turns, context_turns=5, summarized_turn=0),
            [],
        )
        # 窗口=4 时第 1 轮在下一轮掉出滑窗
        overflow = collect_overflow_turns(turns, context_turns=4, summarized_turn=0)
        self.assertEqual([t for t, _ in overflow], [1])
        # 已摘要至第 1 轮时不重复压缩
        self.assertEqual(
            collect_overflow_turns(turns, context_turns=4, summarized_turn=1),
            [],
        )
        # 窗口=3 时第 1、2 轮溢窗；若已摘要至第 1 轮，仅增量压缩第 2 轮
        inc = collect_overflow_turns(turns, context_turns=3, summarized_turn=1)
        self.assertEqual([t for t, _ in inc], [2])

    def test_collect_overflow_turns_edge_cases(self):
        turns: list[HistoryItem] = [
            {"question": "无轮次"},
            {"turn": True, "question": "布尔伪轮次"},  # type: ignore[typeddict-item]
            {"turn": 1, "question": "q1", "answer": "a1"},
            {"turn": 2, "question": "q2", "answer": "a2"},
        ]
        # context_turns=1 表示下一轮仅留新提问，所有已完成轮次均溢窗
        overflow = collect_overflow_turns(turns, context_turns=1, summarized_turn=0)
        self.assertEqual([t for t, _ in overflow], [1, 2])
        for bad in (0, -1, True):
            with self.subTest(context_turns=bad), self.assertRaises(ValueError):
                collect_overflow_turns(turns, context_turns=bad, summarized_turn=0)

    def test_format_and_fallback_strip_citations_and_honor_max_chars(self):
        overflow = [(1, _make_turns(1)[0])]
        formatted = format_turns_for_summary(overflow)
        self.assertIn("第 1 轮", formatted)
        self.assertNotIn("[1]", formatted)
        self.assertNotIn("[2]", formatted)

        first = build_fallback_summary("", overflow, max_chars=200)
        self.assertIn("第1轮", first)
        self.assertNotIn("[1]", first)

        # 增量拼接超出预算时优先保留最新溢窗轮次并截断旧摘要头部
        overflow_2 = [(2, _make_turns(2)[1])]
        capped = build_fallback_summary("旧摘要前缀" * 20, overflow_2, max_chars=60)
        self.assertLessEqual(len(capped), 60)
        self.assertIn("第2轮", capped)
        self.assertTrue(capped.startswith("…"))


class RollingSummaryAsyncTests(unittest.IsolatedAsyncioTestCase):
    """异步摘要更新：零开销短路、nostream 标签、stub 与异常降级。"""

    async def test_disabled_or_no_overflow_skips_model_completely(self):
        chat = _FakeSummaryChat()
        # 短对话不溢窗
        summary, cursor = await maybe_update_summary(
            _make_turns(3),
            existing_summary="",
            summarized_turn=0,
            model=chat,
            config={},
            context_turns=5,
            max_chars=400,
            enabled=True,
        )
        self.assertEqual((summary, cursor), ("", 0))
        self.assertEqual(chat.calls, [])

        # 关闭开关时不调用模型
        summary2, cursor2 = await maybe_update_summary(
            _make_turns(6),
            existing_summary="已有",
            summarized_turn=1,
            model=chat,
            config={},
            context_turns=3,
            max_chars=400,
            enabled=False,
        )
        self.assertEqual((summary2, cursor2), ("已有", 1))
        self.assertEqual(chat.calls, [])

    async def test_stub_model_uses_deterministic_fallback(self):
        summary, cursor = await maybe_update_summary(
            _make_turns(4),
            existing_summary="",
            summarized_turn=0,
            model=StubChat(),
            config={},
            context_turns=3,
            max_chars=400,
            enabled=True,
        )
        self.assertEqual(cursor, 2)
        self.assertIn("第1轮", summary)
        self.assertIn("第2轮", summary)
        self.assertNotIn("[1]", summary)

    async def test_real_model_uses_nostream_strips_citations_and_truncates(self):
        chat = _FakeSummaryChat(
            reply="客户咨询北京基本户开立所需材料[1]，结论为需营业执照原件与法人身份证件[2]。"
        )
        summary, cursor = await maybe_update_summary(
            _make_turns(4),
            existing_summary="",
            summarized_turn=0,
            model=chat,
            config={},
            context_turns=3,
            max_chars=24,
            enabled=True,
        )
        self.assertEqual(cursor, 2)
        self.assertEqual(len(chat.calls), 1)
        self.assertIn("nostream", chat.calls[0]["tags"])
        self.assertNotIn("[1]", summary)
        self.assertNotIn("[2]", summary)
        self.assertLessEqual(len(summary), 24)
        self.assertTrue(summary.endswith("…"))

    async def test_model_error_or_empty_output_falls_back_gracefully(self):
        for chat in (_FakeSummaryChat(boom=True), _FakeSummaryChat(reply="   ")):
            with self.subTest(boom=chat.boom, reply=chat.reply):
                summary, cursor = await maybe_update_summary(
                    _make_turns(4),
                    existing_summary="早期摘要",
                    summarized_turn=1,
                    model=chat,
                    config={},
                    context_turns=3,
                    max_chars=400,
                    enabled=True,
                )
                self.assertEqual(cursor, 2)
                self.assertIn("早期摘要", summary)
                self.assertIn("第2轮", summary)


class LongMemoryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """节点接线与多轮 LangGraph 端到端长记忆集成测试。"""

    async def test_policy_node_strips_old_tools_and_injects_summary(self):
        captured: list[list[BaseMessage]] = []

        class Policy:
            async def ainvoke(self, state, config):
                msgs = list(state["messages"])
                captured.append(msgs)
                return {
                    "messages": [
                        *msgs,
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "rag_search",
                                    "args": {"query": "那一般户呢？"},
                                    "id": "r2",
                                }
                            ],
                        ),
                        ToolMessage(
                            content="本轮证据", tool_call_id="r2", name="rag_search", artifact=PACK
                        ),
                    ],
                    "structured_response": AnswerDraft(
                        claims=[AnswerClaim(text="一般户需基本户信息。", evidence_ranks=[1])]
                    ),
                }

        history_messages: list[BaseMessage] = [
            HumanMessage(content="基本户怎么开？"),
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {"query": "基本户"}, "id": "r1"}],
            ),
            ToolMessage(content="旧检索块", tool_call_id="r1", name="rag_search", artifact=PACK),
            AIMessage(content="需营业执照[1]。"),
            HumanMessage(content="那一般户呢？"),
        ]
        node = make_policy_node(Policy(), StubChat())  # type: ignore[arg-type]
        out = await node(
            {"messages": history_messages, "summary": "客户在北京设立子公司。"},
            {},
        )
        self.assertEqual(out["messages"][-1].content, "一般户需基本户信息。[1]")
        self.assertEqual(len(captured), 1)
        sent = captured[0]
        self.assertIsInstance(sent[0], SystemMessage)
        self.assertIn("客户在北京设立子公司", sent[0].text)
        # 旧轮次的 ToolMessage 必须已被剥离
        self.assertFalse(any(isinstance(m, ToolMessage) for m in sent))
        self.assertEqual(
            [m.text for m in sent if isinstance(m, HumanMessage)],
            ["基本户怎么开？", "那一般户呢？"],
        )

    async def test_route_node_forwards_summary_to_router_context(self):
        seen_contexts: list[str] = []

        async def fake_route(question, model, *, context=""):
            seen_contexts.append(context)
            return RouteResult(intent="policy", reason="承接历史")

        node = make_route_node(StubChat())
        with patch("src.agents.route_node.route", new=AsyncMock(side_effect=fake_route)):
            await node(
                {
                    "messages": [
                        HumanMessage(content="基本户开立"),
                        AIMessage(content="需要营业执照"),
                        HumanMessage(content="它变更要多久？"),
                    ],
                    "summary": "客户此前明确主体为上海分公司。",
                },
                {},
            )
        self.assertEqual(len(seen_contexts), 1)
        self.assertIn("更早对话摘要：客户此前明确主体为上海分公司。", seen_contexts[0])
        self.assertIn("用户：基本户开立", seen_contexts[0])

    async def test_multiturn_graph_rolls_summary_strips_history_and_keeps_full_evidence(self):
        checkpointer = InMemorySaver()
        model = RecordingChat()
        graph = build_graph(model, checkpointer)
        config = {"configurable": {"thread_id": "long-memory-thread"}}
        questions = [f"第{i}轮开户问题" for i in range(1, 6)]

        with (
            patch.object(C, "MEMORY_CONTEXT_TURNS", 3),
            patch.object(C, "MEMORY_SUMMARY_ENABLED", True),
            patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)),
        ):
            for idx, q in enumerate(questions, start=1):
                out = await graph.ainvoke(
                    {"messages": [HumanMessage(content=q)]},
                    {"configurable": {"thread_id": "long-memory-thread", "trace_recorder": []}},
                )
                if idx <= 2:
                    # 前 2 轮未超过 context_turns - 1 (2)，零摘要开销
                    self.assertEqual(out.get("summary", ""), "")
                    self.assertEqual(out.get("summarized_turn", 0), 0)
                    self.assertEqual(model.summary_inputs, [])
                else:
                    self.assertEqual(out.get("summarized_turn"), idx - 2)
                    self.assertTrue(out.get("summary"))

        # 共 5 轮：第 3、4、5 轮各触发一次增量摘要
        self.assertEqual(len(model.summary_inputs), 3)

        # 第 5 轮首次进入 policy（尚未执行本轮工具）：
        # 应携带前 3 轮滚动摘要 + 最近 3 轮问题（第 3/4/5 轮），且不含旧轮次 ToolMessage
        turn5_first_call = model.policy_inputs[8]
        sys_texts = [m.text for m in turn5_first_call if m.type == "system"]
        self.assertTrue(any("更早对话摘要" in t for t in sys_texts))
        self.assertEqual(
            [m.text for m in turn5_first_call if m.type == "human"],
            ["第3轮开户问题", "第4轮开户问题", "第5轮开户问题"],
        )
        self.assertFalse(any(isinstance(m, ToolMessage) for m in turn5_first_call))

        # checkpoint 完整保留全部 5 轮消息与证据，历史接口仍可回填第 1~5 轮全部证据
        snapshot = await graph.aget_state(config)
        all_messages = snapshot.values["messages"]
        all_turns = snapshot.values["turns"]
        self.assertEqual(len(all_turns), 5)
        self.assertEqual(len([m for m in all_messages if isinstance(m, ToolMessage)]), 5)
        projected = project_turn_evidence(all_messages, all_turns)
        self.assertEqual(len(projected), 5)
        for row in projected:
            self.assertEqual(len(row.get("evidence", [])), 2)


if __name__ == "__main__":
    unittest.main()
