"""Agent 状态契约的测试：`history` 窗口 reducer。

旧编排的 `test_state.py` 随 workflow 删除后，这一段 reducer 一度没有测试覆盖。
这里补回，并钉住 2026-11-28 修的两处边界：无轮次条目不挤有效轮次、`bool` 不算轮次。
"""

from __future__ import annotations

import unittest

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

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
    build_policy_context_messages,
    current_turn_messages,
    last_answer_text,
    last_human_text,
    latest_evidence_pack,
    project_turn_evidence,
    recent_dialogue_context,
    recent_turn_messages,
)
from src.agents.schemas import HISTORY_TURNS, AgentState, keep_recent_turns, merge_turns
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
            {
                "turn",
                "route",
                "status",
                "trace",
                "meta",
                "history",
                "turns",
                "summary",
                "summarized_turn",
            },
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

    def test_richest_current_turn_artifact_wins_over_trailing_empty(self):
        rich = {"sources": ["A"], "evidence": [{"chunk_id": "A#001", "rank": 1}], "query": {}}
        trailing_empty = {"sources": [], "evidence": [], "query": {}}
        messages = [
            HumanMessage(content="问题"),
            ToolMessage(content="证据 A", tool_call_id="a", name="rag_search", artifact=rich),
            ToolMessage(
                content="上限", tool_call_id="b", name="rag_search", artifact=trailing_empty
            ),
            AIMessage(content="答案"),
        ]
        self.assertIs(latest_evidence_pack(messages), rich)


class MessageBoundaryTests(unittest.TestCase):
    def test_current_turn_without_human_is_empty(self):
        messages = [
            AIMessage(content="旧答案"),
            ToolMessage(
                content="旧证据",
                tool_call_id="old",
                name="rag_search",
                artifact={"evidence": []},
            ),
        ]
        self.assertEqual(current_turn_messages(messages), [])
        self.assertIsNone(latest_evidence_pack(messages))
        self.assertEqual(last_answer_text(current_turn_messages(messages)), "")
        self.assertEqual(last_human_text(messages), "")

    def test_recent_dialogue_context_excludes_tools_and_current_question(self):
        messages = [
            HumanMessage(content="基本户怎么开？"),
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {}, "id": "call-1"}],
            ),
            ToolMessage(content="内部证据", tool_call_id="call-1", name="rag_search"),
            AIMessage(content="需要营业执照。"),
            HumanMessage(content="那材料呢？"),
        ]
        context = recent_dialogue_context(messages)
        self.assertEqual(context, "用户：基本户怎么开？\n助手：需要营业执照。")
        self.assertNotIn("内部证据", context)
        self.assertNotIn("那材料呢", context)

    def test_recent_dialogue_context_limits_turns_and_characters(self):
        messages = []
        for index in range(4):
            messages.extend([HumanMessage(content=f"q{index}"), AIMessage(content=f"a{index}")])
        context = recent_dialogue_context(messages, n=2, max_chars=2000)
        self.assertNotIn("q0", context)
        self.assertIn("q1", context)
        self.assertIn("q2", context)
        limited = recent_dialogue_context(messages, n=2, max_chars=12)
        self.assertLessEqual(len(limited), 12)
        self.assertEqual(limited, "用户：q2\n助手：a2")

    def test_recent_dialogue_context_preserves_question_and_prefix_for_long_answer(self):
        messages = [
            HumanMessage(content="企业开立基本户要什么材料？"),
            AIMessage(content="需提供营业执照原件与法定代表人身份证件。" + "补充说明" * 700),
            HumanMessage(content="那变更呢？"),
        ]
        context = recent_dialogue_context(messages, max_chars=100)
        self.assertLessEqual(len(context), 100)
        self.assertTrue(
            context.startswith("用户：企业开立基本户要什么材料？\n助手：需提供营业执照")
        )
        self.assertTrue(context.endswith("…"))

    def test_recent_dialogue_context_rejects_non_positive_or_bool_limits(self):
        messages = [HumanMessage(content="q1"), AIMessage(content="a1"), HumanMessage(content="q2")]
        for bad in (0, -10, False, True):
            with self.subTest(max_chars=bad), self.assertRaises(ValueError):
                recent_dialogue_context(messages, max_chars=bad)  # type: ignore[arg-type]
        for bad_n in (0, -1, False, True):
            with self.subTest(n=bad_n), self.assertRaises(ValueError):
                recent_dialogue_context(messages, n=bad_n)  # type: ignore[arg-type]

    def test_recent_dialogue_context_requires_two_user_turns(self):
        self.assertEqual(recent_dialogue_context([]), "")
        self.assertEqual(recent_dialogue_context([HumanMessage(content="只有一个问题")]), "")

    def test_recent_dialogue_context_prepends_summary_within_budget(self):
        messages = [
            HumanMessage(content="基本户怎么开？"),
            AIMessage(content="需要营业执照。"),
            HumanMessage(content="那一般户呢？"),
        ]
        context = recent_dialogue_context(
            messages, max_chars=200, summary="客户公司注册在北京，前期咨询过基本户。"
        )
        self.assertTrue(context.startswith("更早对话摘要：客户公司注册在北京"))
        self.assertIn("用户：基本户怎么开？\n助手：需要营业执照。", context)
        self.assertLessEqual(len(context), 200)

        # 预算紧张时优先保住最近轮次，不强行挤掉近期问答
        tight = recent_dialogue_context(
            messages, max_chars=24, summary="很长很长的更早对话摘要内容"
        )
        self.assertLessEqual(len(tight), 24)
        self.assertIn("基本户怎么开？", tight)
        self.assertNotIn("更早对话摘要：", tight)

    def test_latest_evidence_pack_ignores_other_tools_and_non_dict_artifacts(self):
        messages = [
            HumanMessage(content="问题"),
            ToolMessage(
                content="其他工具",
                tool_call_id="other",
                name="other_tool",
                artifact={"evidence": ["错误证据"]},
            ),
            ToolMessage(
                content="坏 artifact",
                tool_call_id="bad",
                name="rag_search",
                artifact="not-a-dict",
            ),
        ]
        self.assertIsNone(latest_evidence_pack(messages))
        pack = {"evidence": [{"chunk_id": "A01#001"}], "sources": ["A01"]}
        messages.append(
            ToolMessage(content="证据", tool_call_id="good", name="rag_search", artifact=pack)
        )
        self.assertIs(latest_evidence_pack(messages), pack)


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

    def test_default_window_keeps_last_model_context_turns(self):
        total = MODEL_CONTEXT_TURNS + 2
        messages = self._turns(total)
        window = recent_turn_messages(messages)
        self.assertEqual(
            [message.text for message in window if isinstance(message, HumanMessage)],
            [f"q{i}" for i in range(total - MODEL_CONTEXT_TURNS, total)],
        )
        self.assertEqual(len(window), MODEL_CONTEXT_TURNS * 4)
        self.assertEqual(window[1].tool_calls[0]["id"], window[2].tool_call_id)
        self.assertEqual(len(messages), total * 4)

    def test_explicit_window_keeps_last_three_complete_turns(self):
        messages = self._turns(5)
        window = recent_turn_messages(messages, 3)
        self.assertEqual(
            [message.text for message in window if isinstance(message, HumanMessage)],
            ["q2", "q3", "q4"],
        )
        self.assertEqual(len(window), 12)

    def test_build_policy_context_strips_prior_tools_and_injects_summary(self):
        messages = self._turns(4)
        # 模拟当前第 5 轮已发起一次检索
        messages.extend(
            [
                HumanMessage(content="q4"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "rag_search", "args": {"query": "q4"}, "id": "call-4"}],
                ),
                ToolMessage(content="本轮证据", tool_call_id="call-4", name="rag_search"),
            ]
        )
        built = build_policy_context_messages(messages, n=3, summary="前两轮讨论了北京基本户开立。")
        self.assertIsInstance(built[0], SystemMessage)
        self.assertIn("更早对话摘要", built[0].text)
        self.assertIn("北京基本户开立", built[0].text)
        # 窗口保留最近 3 轮：q2（净问答）、q3（净问答）、q4（当前轮完整工具消息）
        self.assertEqual(
            [m.text for m in built if isinstance(m, HumanMessage)],
            ["q2", "q3", "q4"],
        )
        tool_msgs = [m for m in built if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].tool_call_id, "call-4")
        # 原消息列表保持完整，不被原地修改
        self.assertEqual(len([m for m in messages if isinstance(m, ToolMessage)]), 5)

    def test_build_policy_context_rejects_invalid_window_and_missing_human(self):
        with self.assertRaises(ValueError):
            build_policy_context_messages(self._turns(1), n=0)
        with self.assertRaises(ValueError):
            build_policy_context_messages(self._turns(1), n=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_policy_context_messages([AIMessage(content="无用户消息")])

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

    def test_merge_turns_keeps_all_and_deduplicates_same_turn(self):
        out = merge_turns(
            [{"turn": 1, "answer": "旧1"}, {"turn": 2, "answer": "答2"}],
            [
                {"turn": 1, "answer": "新1"},
                {"turn": 3, "answer": "答3"},
                {"turn": 4, "answer": "答4"},
            ],
        )
        self.assertEqual([item["turn"] for item in out], [1, 2, 3, 4])
        self.assertEqual(out[0]["answer"], "新1")

    def test_project_turn_evidence_isolates_nested_hit_by(self):
        ev = [{"chunk_id": "A01#001", "rank": 1, "doc_id": "A01", "hit_by": ["semantic"]}]
        messages = [
            HumanMessage(content="问题"),
            ToolMessage(
                content="证据",
                name="rag_search",
                tool_call_id="c1",
                artifact={"evidence": ev, "sources": ["A01"]},
            ),
            AIMessage(content="答案[1]"),
        ]
        turns = [{"turn": 1, "question": "问题", "answer": "答案[1]", "sources": ["A01"]}]
        projected = project_turn_evidence(messages, turns)
        projected[0]["evidence"][0]["hit_by"].append("keyword")
        self.assertEqual(ev[0]["hit_by"], ["semantic"])


if __name__ == "__main__":
    unittest.main()
