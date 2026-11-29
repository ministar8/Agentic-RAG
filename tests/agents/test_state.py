"""Agent 状态契约的测试：`history` 窗口 reducer。

旧编排的 `test_state.py` 随 workflow 删除后，这一段 reducer 一度没有测试覆盖。
这里补回，并钉住 2026-11-28 修的两处边界：无轮次条目不挤有效轮次、`bool` 不算轮次。
"""

from __future__ import annotations

import unittest

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from src.agents.contracts import (
    AgentConfigurable,
    AgentMeta,
    HistoryItem,
    ResponseError,
    ResponseQuery,
    ResponseQueryClues,
)
from src.agents.messages import (
    MODEL_CONTEXT_TURNS,
    current_turn_messages,
    last_answer_text,
    latest_evidence_pack,
    recent_turn_messages,
)
from src.agents.schemas import HISTORY_TURNS, AgentState, keep_recent_turns
from src.tools.contracts import ToolConfigurable


class RemainingContractTests(unittest.TestCase):
    def test_configurable_contract_keys_are_frozen(self):
        self.assertEqual(set(ToolConfigurable.__required_keys__), set())
        self.assertEqual(
            set(ToolConfigurable.__optional_keys__),
            {
                "trace_recorder",
                "retrieval_context",
                "evidence_recorder",
                "tool_call_budget",
            },
        )
        self.assertEqual(set(AgentConfigurable.__required_keys__), set())
        self.assertEqual(
            set(AgentConfigurable.__optional_keys__),
            {
                "trace_recorder",
                "retrieval_context",
                "evidence_recorder",
                "tool_call_budget",
                "thread_id",
                "channel_id",
            },
        )

    def test_history_and_meta_allow_legacy_partial_dicts(self):
        self.assertEqual(set(HistoryItem.__required_keys__), set())
        self.assertEqual(
            set(HistoryItem.__optional_keys__), {"turn", "question", "answer", "sources"}
        )
        self.assertEqual(set(AgentMeta.__required_keys__), set())
        self.assertEqual(
            set(AgentMeta.__optional_keys__),
            {
                "route",
                "route_source",
                "model",
                "channel_id",
                "retrieval_tier",
                "prompt_sha",
                "started_at",
            },
        )

    def test_response_query_allows_empty_and_partial_shapes(self):
        self.assertEqual(set(ResponseQuery.__required_keys__), set())
        self.assertEqual(
            set(ResponseQuery.__optional_keys__),
            {"raw", "normalized", "clues", "filters_applied", "sub_queries", "group_docs"},
        )
        self.assertEqual(
            set(ResponseQueryClues.__optional_keys__),
            {"account_type", "region", "time_mode", "date_hint"},
        )

    def test_error_shape_is_frozen(self):
        self.assertEqual(set(ResponseError.__required_keys__), {"turn", "node", "type"})
        self.assertEqual(set(ResponseError.__optional_keys__), set())


class StateProjectionTests(unittest.TestCase):
    def test_agent_state_keys_are_minimal(self):
        self.assertEqual(set(AgentState.__required_keys__), {"messages"})
        self.assertEqual(
            set(AgentState.__optional_keys__),
            {"turn", "route", "status", "trace", "meta", "history"},
        )

    def test_current_turn_does_not_reuse_previous_evidence_or_answer(self):
        old_pack = {"sources": ["旧文档"], "evidence": [], "query": {}}
        messages = [
            HumanMessage(content="旧问题"),
            ToolMessage(content="旧证据", tool_call_id="old", name="rag_search", artifact=old_pack),
            AIMessage(content="旧答案"),
            HumanMessage(content="新问题"),
        ]
        self.assertIsNone(latest_evidence_pack(messages))
        self.assertEqual(last_answer_text(current_turn_messages(messages)), "")

    def test_latest_current_turn_artifact_wins(self):
        first = {"sources": ["A"], "evidence": [], "query": {}}
        second = {"sources": ["B"], "evidence": [], "query": {}}
        messages = [
            HumanMessage(content="问题"),
            ToolMessage(content="证据 A", tool_call_id="a", name="rag_search", artifact=first),
            ToolMessage(content="证据 B", tool_call_id="b", name="rag_search", artifact=second),
            AIMessage(content="答案"),
        ]
        self.assertIs(latest_evidence_pack(messages), second)
        self.assertEqual(last_answer_text(current_turn_messages(messages)), "答案")


class ModelContextTests(unittest.TestCase):
    @staticmethod
    def _turns(count: int) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        for index in range(count):
            call_id = f"call-{index}"
            messages.extend(
                [
                    HumanMessage(content=f"q{index}"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "rag_search", "args": {"query": f"q{index}"}, "id": call_id}
                        ],
                    ),
                    ToolMessage(content="证据", tool_call_id=call_id, name="rag_search"),
                    AIMessage(content=f"a{index}"),
                ]
            )
        return messages

    def test_default_window_keeps_last_three_complete_turns(self):
        messages = self._turns(5)
        window = recent_turn_messages(messages)
        self.assertEqual(
            [message.text for message in window if isinstance(message, HumanMessage)],
            ["q2", "q3", "q4"],
        )
        self.assertEqual(len(window), MODEL_CONTEXT_TURNS * 4)
        self.assertEqual(window[1].tool_calls[0]["id"], window[2].tool_call_id)
        self.assertEqual(len(messages), 20)

    def test_short_context_is_not_padded_or_truncated(self):
        messages = self._turns(2)
        self.assertEqual(recent_turn_messages(messages, 3), messages)

    def test_missing_human_boundary_is_rejected(self):
        for messages in ([], [AIMessage(content="只有答案")]):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                recent_turn_messages(messages)

    def test_non_positive_window_is_rejected(self):
        with self.assertRaises(ValueError):
            recent_turn_messages(self._turns(1), 0)


class RecentTurnsTests(unittest.TestCase):
    """按轮去重 + 窗口截断的边界行为。"""

    def test_same_turn_later_write_wins(self):
        out = keep_recent_turns([{"turn": 1, "answer": "旧"}], [{"turn": 1, "answer": "新"}])
        self.assertEqual(out, [{"turn": 1, "answer": "新"}])

    def test_keeps_latest_window(self):
        out = keep_recent_turns([{"turn": i} for i in range(1, 6)], [{"turn": 6}])
        self.assertEqual([h["turn"] for h in out], [4, 5, 6])

    def test_untagged_never_evicts_tagged(self):
        """回归：旧实现把 untagged 拼在尾部统一截断，有效轮次会被整体挤掉。"""
        untagged = [{"question": "无 turn"}] * 5
        tagged = [{"turn": 1}, {"turn": 2}, {"turn": 3}]
        out = keep_recent_turns(untagged + tagged, [])
        self.assertEqual([h.get("turn") for h in out], [1, 2, 3])

    def test_untagged_fills_only_spare_slots(self):
        untagged = [{"question": "旧"}, {"question": "更旧"}]
        out = keep_recent_turns(untagged + [{"turn": 5}], [])
        self.assertEqual(len(out), HISTORY_TURNS)
        self.assertEqual(out[-1]["turn"], 5)
        self.assertEqual(out[0]["question"], "旧")

    def test_bool_is_not_a_turn(self):
        """`bool` 是 `int` 子类：若被当成轮次，两条会挤进同一个 by_turn[1]。"""
        out = keep_recent_turns([], [{"turn": True, "answer": "a"}, {"turn": True, "answer": "b"}])
        self.assertEqual(len(out), 2)

    def test_none_inputs(self):
        self.assertEqual(keep_recent_turns(None, None), [])


if __name__ == "__main__":
    unittest.main()
