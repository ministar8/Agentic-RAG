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
from src.agents.nodes import OFFTOPIC_REPLY, SMALLTALK_REPLY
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


def _make_turns(count: int, *, pad_cjk: int = 0) -> list[HistoryItem]:
    pad = "款" * pad_cjk
    return [
        {
            "turn": i,
            "route": "policy",
            "question": f"问题{i}：基本户规则",
            "answer": f"结论{i}：需营业执照与印鉴{pad} [1][2]。",
            "sources": ["A09"],
        }
        for i in range(1, count + 1)
    ]


class SummaryHelpersTests(unittest.TestCase):
    """纯函数单元测试：Token 双水位线批量溢窗筛选、文本清洗与规则降级摘要。"""

    def test_collect_overflow_turns_batches_by_high_and_low_watermarks(self):
        # 6 轮，每轮精确构造为 500 tokens（全 CJK，每字 1 token）
        turns: list[HistoryItem] = [
            {
                "turn": i,
                "route": "policy",
                "question": "问" * 100,
                "answer": "答" * 400,
                "sources": ["A09"],
            }
            for i in range(1, 7)
        ]
        # 前 5 轮累计 2500 < 3000 高水位：不触发压缩
        self.assertEqual(
            collect_overflow_turns(
                turns[:5],
                summarized_turn=0,
                trigger_tokens=3000,
                keep_tokens=1500,
                min_recent_turns=2,
            ),
            [],
        )
        # 满 6 轮累计 3000 >= 3000 高水位：保留低水位 1500（第 4/5/6 轮），一次性打包第 1~3 轮
        batch1 = collect_overflow_turns(
            turns,
            summarized_turn=0,
            trigger_tokens=3000,
            keep_tokens=1500,
            min_recent_turns=2,
        )
        self.assertEqual([t for t, _ in batch1], [1, 2, 3])
        # 已摘要至第 3 轮后，剩余第 4~6 轮累计 1500 < 3000：零开销不再触发
        self.assertEqual(
            collect_overflow_turns(
                turns,
                summarized_turn=3,
                trigger_tokens=3000,
                keep_tokens=1500,
                min_recent_turns=2,
            ),
            [],
        )

    def test_collect_overflow_turns_always_keeps_min_recent_turns(self):
        # 仅 2 轮超长对话（每轮 2000 tokens，合计 4000 >= 3000），保底 2 轮 → 不压缩
        two_huge: list[HistoryItem] = [
            {"turn": 1, "route": "policy", "question": "问" * 500, "answer": "答" * 1500},
            {"turn": 2, "route": "policy", "question": "问" * 500, "answer": "答" * 1500},
        ]
        self.assertEqual(
            collect_overflow_turns(
                two_huge,
                summarized_turn=0,
                trigger_tokens=3000,
                keep_tokens=1500,
                min_recent_turns=2,
            ),
            [],
        )
        # 来了第 3 轮（合计 6000 >= 3000）：即使第 2+3 轮已超 1500，仍完整保留最近 2 轮，仅压第 1 轮
        three_huge = [
            *two_huge,
            {"turn": 3, "route": "policy", "question": "问" * 500, "answer": "答" * 1500},
        ]
        overflow = collect_overflow_turns(
            three_huge,
            summarized_turn=0,
            trigger_tokens=3000,
            keep_tokens=1500,
            min_recent_turns=2,
        )
        self.assertEqual([t for t, _ in overflow], [1])

    def test_collect_overflow_turns_edge_cases_and_max_turns_cap(self):
        turns: list[HistoryItem] = [
            {"question": "无轮次"},
            {"turn": True, "question": "布尔伪轮次"},  # type: ignore[typeddict-item]
            {"turn": 1, "question": "q1", "answer": "a1"},
            {"turn": 2, "question": "q2", "answer": "a2"},
            {"turn": 3, "question": "q3", "answer": "a3"},
            {"turn": 4, "question": "q4", "answer": "a4"},
            {"turn": 5, "question": "q5", "answer": "a5"},
        ]
        # 极短对话未到 token 高水位但超过 max_turns=4：批量回落至 max_turns // 2 = 2 轮，一次压 1~3
        overflow = collect_overflow_turns(
            turns,
            summarized_turn=0,
            trigger_tokens=3000,
            keep_tokens=1500,
            min_recent_turns=2,
            max_turns=4,
        )
        self.assertEqual([t for t, _ in overflow], [1, 2, 3])
        for bad in (0, -1, True):
            with self.subTest(trigger_tokens=bad), self.assertRaises(ValueError):
                collect_overflow_turns(turns, summarized_turn=0, trigger_tokens=bad)
        for bad_keep in (-1, True):
            with self.subTest(keep_tokens=bad_keep), self.assertRaises(ValueError):
                collect_overflow_turns(turns, summarized_turn=0, keep_tokens=bad_keep)

    def test_collect_overflow_turns_ignores_smalltalk_and_offtopic(self):
        turns: list[HistoryItem] = [
            {"turn": 1, "route": "policy", "question": "问" * 200, "answer": "答" * 800},
            {"turn": 2, "route": "smalltalk", "question": "你好", "answer": SMALLTALK_REPLY},
            {"turn": 3, "route": "policy", "question": "问" * 200, "answer": "答" * 800},
            {"turn": 4, "question": "帮我写代码", "answer": OFFTOPIC_REPLY},  # 旧快照无 route
            {"turn": 5, "route": "policy", "question": "问" * 200, "answer": "答" * 800},
        ]
        # 3 轮业务合计 3000 tokens，但若高水位 3500，穿插的寒暄/拒答绝不计入水位线，不触发压缩
        self.assertEqual(
            collect_overflow_turns(
                turns,
                summarized_turn=0,
                trigger_tokens=3500,
                keep_tokens=1500,
                min_recent_turns=2,
            ),
            [],
        )
        # 高水位 3000 时触发：保留最近 2 轮业务（3/5），仅第 1 轮业务进摘要，第 2/4 轮非业务跳过
        overflow = collect_overflow_turns(
            turns,
            summarized_turn=0,
            trigger_tokens=3000,
            keep_tokens=1500,
            min_recent_turns=2,
        )
        self.assertEqual([t for t, _ in overflow], [1])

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
        # 未达高水位不触发摘要
        summary, cursor = await maybe_update_summary(
            _make_turns(3),
            existing_summary="",
            summarized_turn=0,
            model=chat,
            config={},
            trigger_tokens=3000,
            keep_tokens=1500,
            min_recent_turns=2,
            max_chars=400,
            enabled=True,
        )
        self.assertEqual((summary, cursor), ("", 0))
        self.assertEqual(chat.calls, [])

        # 关闭开关时不调用模型
        summary2, cursor2 = await maybe_update_summary(
            _make_turns(6, pad_cjk=200),
            existing_summary="已有",
            summarized_turn=1,
            model=chat,
            config={},
            trigger_tokens=300,
            keep_tokens=150,
            min_recent_turns=2,
            max_chars=400,
            enabled=False,
        )
        self.assertEqual((summary2, cursor2), ("已有", 1))
        self.assertEqual(chat.calls, [])

    async def test_stub_model_uses_deterministic_fallback(self):
        # 4 轮，每轮约 120 tokens，合计 480 >= 400；保底 2 轮 → 一次性压缩第 1、2 轮
        summary, cursor = await maybe_update_summary(
            _make_turns(4, pad_cjk=100),
            existing_summary="",
            summarized_turn=0,
            model=StubChat(),
            config={},
            trigger_tokens=400,
            keep_tokens=200,
            min_recent_turns=2,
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
            _make_turns(4, pad_cjk=100),
            existing_summary="",
            summarized_turn=0,
            model=chat,
            config={},
            trigger_tokens=400,
            keep_tokens=200,
            min_recent_turns=2,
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
                    _make_turns(4, pad_cjk=100),
                    existing_summary="早期摘要",
                    summarized_turn=1,
                    model=chat,
                    config={},
                    trigger_tokens=300,
                    keep_tokens=200,
                    min_recent_turns=2,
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
        # 每轮 RecordingChat 问+答约 21 tokens：
        # trigger=80 / keep=45 / min_recent=2 → 第 1~3 轮（63 < 80）零摘要；
        # 第 4 轮（84 >= 80）批量压缩第 1~2 轮，回落至第 3~4 轮（42）；
        # 第 5 轮（63 < 80）零摘要；第 6 轮（84 >= 80）批量压缩第 3~4 轮！
        questions = [f"第{i}轮基本户开立问题" for i in range(1, 7)]

        with (
            patch.object(C, "MEMORY_TRIGGER_TOKENS", 80),
            patch.object(C, "MEMORY_KEEP_TOKENS", 45),
            patch.object(C, "MEMORY_MIN_RECENT_TURNS", 2),
            patch.object(C, "MEMORY_SUMMARY_ENABLED", True),
            patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)),
        ):
            for idx, q in enumerate(questions, start=1):
                out = await graph.ainvoke(
                    {"messages": [HumanMessage(content=q)]},
                    {"configurable": {"thread_id": "long-memory-thread", "trace_recorder": []}},
                )
                if idx <= 3:
                    self.assertEqual(out.get("summary", ""), "")
                    self.assertEqual(out.get("summarized_turn", 0), 0)
                    self.assertEqual(model.summary_inputs, [])
                elif idx in (4, 5):
                    # 第 4 轮批量压缩 1~2 轮，第 5 轮不重复触发
                    self.assertEqual(out.get("summarized_turn"), 2)
                    self.assertEqual(len(model.summary_inputs), 1)
                else:
                    # 第 6 轮再次触及高水位，批量压缩 3~4 轮
                    self.assertEqual(out.get("summarized_turn"), 4)
                    self.assertEqual(len(model.summary_inputs), 2)

        # 第 5 轮首次进入 policy：应携带第 1~2 轮批量摘要 + 第 3/4/5 轮原文，且不含旧 ToolMessage
        turn5_first_call = model.policy_inputs[8]
        sys_texts = [m.text for m in turn5_first_call if m.type == "system"]
        self.assertTrue(any("更早对话摘要" in t for t in sys_texts))
        self.assertEqual(
            [m.text for m in turn5_first_call if m.type == "human"],
            ["第3轮基本户开立问题", "第4轮基本户开立问题", "第5轮基本户开立问题"],
        )
        self.assertFalse(any(isinstance(m, ToolMessage) for m in turn5_first_call))

        # checkpoint 完整保留全部 6 轮消息与证据，历史接口仍可回填第 1~6 轮全部证据
        snapshot = await graph.aget_state(config)
        all_messages = snapshot.values["messages"]
        all_turns = snapshot.values["turns"]
        self.assertEqual(len(all_turns), 6)
        self.assertEqual(len([m for m in all_messages if isinstance(m, ToolMessage)]), 6)
        projected = project_turn_evidence(all_messages, all_turns)
        self.assertEqual(len(projected), 6)
        for row in projected:
            self.assertEqual(len(row.get("evidence", [])), 2)

    async def test_multiturn_graph_excludes_smalltalk_from_memory_and_summary(self):
        checkpointer = InMemorySaver()
        model = RecordingChat()
        graph = build_graph(model, checkpointer)
        config = {"configurable": {"thread_id": "filter-smalltalk-thread"}}

        # 3 轮业务（每轮约 20 tokens）穿插 2 轮寒暄；trigger=55 / keep=40 / min_recent=2：
        # 前 2 轮业务（~40 < 55）与 2 轮寒暄均不触发摘要；第 5 轮（~60 >= 55）触发压第 1 轮
        inputs = ["第1轮基本户问题", "你好", "第2轮一般户问题", "谢谢", "第3轮销户问题"]
        with (
            patch.object(C, "MEMORY_TRIGGER_TOKENS", 55),
            patch.object(C, "MEMORY_KEEP_TOKENS", 40),
            patch.object(C, "MEMORY_MIN_RECENT_TURNS", 2),
            patch.object(C, "MEMORY_SUMMARY_ENABLED", True),
            patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)),
        ):
            for idx, q in enumerate(inputs, start=1):
                out = await graph.ainvoke(
                    {"messages": [HumanMessage(content=q)]},
                    {
                        "configurable": {
                            "thread_id": "filter-smalltalk-thread",
                            "trace_recorder": [],
                        }
                    },
                )
                if idx <= 4:
                    # 第 1~4 轮中只有 2 轮业务（1/3），未达高水位且寒暄不计 token，不触发摘要
                    self.assertEqual(out.get("summary", ""), "")
                    self.assertEqual(out.get("summarized_turn", 0), 0)
                    self.assertEqual(model.summary_inputs, [])
                else:
                    # 第 5 轮结束后业务累计超 55 tokens，保底留最近 2 轮业务（3/5），仅第 1 轮进摘要
                    self.assertEqual(out.get("summarized_turn"), 1)
                    self.assertTrue(out.get("summary"))

        # 第 5 轮进入 policy 时（第 3 次业务首呼），模型应看到第 1/3/5 轮业务问题，不含「你好/谢谢」
        turn5_first_call = model.policy_inputs[4]
        self.assertEqual(
            [m.text for m in turn5_first_call if m.type == "human"],
            ["第1轮基本户问题", "第2轮一般户问题", "第3轮销户问题"],
        )
        # 仅触发 1 次摘要，且输入中不含寒暄
        self.assertEqual(len(model.summary_inputs), 1)
        summary_prompt_text = "\n".join(m.text for m in model.summary_inputs[0])
        self.assertIn("第1轮基本户问题", summary_prompt_text)
        self.assertNotIn("你好", summary_prompt_text)
        self.assertNotIn("谢谢", summary_prompt_text)

        # 但完整会话历史 turns 仍保留全部 5 轮（含 route 标记），前端历史页完整可见
        snapshot = await graph.aget_state(config)
        all_turns = snapshot.values["turns"]
        self.assertEqual(len(all_turns), 5)
        self.assertEqual(
            [t.get("route") for t in all_turns],
            ["policy", "smalltalk", "policy", "smalltalk", "policy"],
        )


if __name__ == "__main__":
    unittest.main()
