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
    build_policy_context_messages,
    current_turn_messages,
    last_answer_text,
    last_human_text,
    latest_evidence_pack,
    project_turn_evidence,
    turn_tokens,
)
from src.agents.nodes import OFFTOPIC_REPLY, SMALLTALK_REPLY
from src.agents.schemas import AgentState, merge_turns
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
            set(HistoryItem.__optional_keys__), {"turn", "route", "question", "answer", "sources"}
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

    def test_token_budget_and_min_recent_turns_cap_history(self):
        # 每轮中文约 40 tokens（问 20 字 + 答 20 字），共 6 轮（5 轮历史 + 当前第 6 轮）
        messages: list[BaseMessage] = []
        for idx in range(6):
            messages.extend(
                [
                    HumanMessage(content=f"问题{idx}" + "甲" * 17),
                    AIMessage(content=f"回答{idx}" + "乙" * 17),
                ]
            )
        # 预算 85 tokens：最多装 2 轮历史（80 <= 85）+ 当前第 6 轮
        window = build_policy_context_messages(messages, max_tokens=85, min_recent_turns=1)
        self.assertEqual(
            [m.text[:3] for m in window if isinstance(m, HumanMessage)],
            ["问题3", "问题4", "问题5"],
        )

        # 即使单轮超预算，min_recent_turns=2 仍保底保留最近 2 轮完整历史 + 当前轮
        guaranteed = build_policy_context_messages(messages, max_tokens=10, min_recent_turns=2)
        self.assertEqual(
            [m.text[:3] for m in guaranteed if isinstance(m, HumanMessage)],
            ["问题3", "问题4", "问题5"],
        )

        # max_turns 限制历史业务轮上限
        capped = build_policy_context_messages(
            messages, max_tokens=10000, min_recent_turns=1, max_turns=2
        )
        self.assertEqual(
            [m.text[:3] for m in capped if isinstance(m, HumanMessage)],
            ["问题3", "问题4", "问题5"],
        )

    def test_build_policy_context_strips_prior_tools_and_skips_summarized_turns(self):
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
        turns: list[HistoryItem] = [
            {"turn": i + 1, "route": "policy", "question": f"q{i}", "answer": f"a{i}"}
            for i in range(4)
        ]
        built = build_policy_context_messages(
            messages,
            max_tokens=3000,
            summary="前两轮讨论了北京基本户开立。",
            summarized_turn=2,
            turns=turns,
        )
        self.assertIsInstance(built[0], SystemMessage)
        self.assertIn("更早对话摘要", built[0].text)
        self.assertIn("北京基本户开立", built[0].text)
        # 前两轮（q0/q1）已进摘要被跳过，滑窗保留 q2/q3（净问答）+ q4（当前轮完整工具消息）
        self.assertEqual(
            [m.text for m in built if isinstance(m, HumanMessage)],
            ["q2", "q3", "q4"],
        )
        tool_msgs = [m for m in built if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].tool_call_id, "call-4")
        # 原消息列表保持完整，不被原地修改
        self.assertEqual(len([m for m in messages if isinstance(m, ToolMessage)]), 5)

    def test_build_policy_context_rejects_invalid_budget_and_missing_human(self):
        with self.assertRaises(ValueError):
            build_policy_context_messages(self._turns(1), max_tokens=0)
        with self.assertRaises(ValueError):
            build_policy_context_messages(self._turns(1), max_tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_policy_context_messages(self._turns(1), min_recent_turns=-1)
        with self.assertRaises(ValueError):
            build_policy_context_messages(self._turns(1), max_turns=0)
        for bad_messages in ([], [AIMessage(content="无用户消息")]):
            with self.subTest(messages=bad_messages), self.assertRaises(ValueError):
                build_policy_context_messages(bad_messages)

    def test_short_context_keeps_all_turns(self):
        messages = self._turns(2)
        built = build_policy_context_messages(messages, max_tokens=3000)
        self.assertEqual(
            [m.text for m in built if isinstance(m, HumanMessage)],
            ["q0", "q1"],
        )
        self.assertGreater(turn_tokens("开立基本户", "需营业执照"), 0)

    def test_build_policy_context_skips_smalltalk_and_offtopic_turns(self):
        messages: list[BaseMessage] = [
            HumanMessage(content="q1 基本户"),
            AIMessage(content="a1 营业执照"),
            HumanMessage(content="你好"),
            AIMessage(content=SMALLTALK_REPLY, additional_kwargs={"route": "smalltalk"}),
            HumanMessage(content="q2 一般户"),
            AIMessage(content="a2 基本户开户许可证"),
            HumanMessage(content="推荐股票"),
            AIMessage(content=OFFTOPIC_REPLY),  # 兼容无 route 标记的旧消息
            HumanMessage(content="q3 销户"),
        ]
        # 2 轮业务历史（q1/q2）应完整保住，不被闲聊与拒答挤出
        built = build_policy_context_messages(
            messages, max_tokens=3000, min_recent_turns=2, max_turns=2
        )
        self.assertEqual(
            [m.text for m in built if isinstance(m, HumanMessage)],
            ["q1 基本户", "q2 一般户", "q3 销户"],
        )
        self.assertEqual(
            [m.text for m in built if isinstance(m, AIMessage)],
            ["a1 营业执照", "a2 基本户开户许可证"],
        )
        # min_recent_turns=0 且预算极小时，仅保留当前轮不带历史
        only_current = build_policy_context_messages(messages, max_tokens=1, min_recent_turns=0)
        self.assertEqual([m.text for m in only_current], ["q3 销户"])


class RecentTurnsTests(unittest.TestCase):
    """按轮去重合并的边界行为。"""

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

    def test_merge_turns_bool_is_not_a_turn(self):
        """`bool` 是 `int` 子类：若被当成轮次，两条会挤进同一个 by_turn[1]。"""
        out = merge_turns([], [{"turn": True, "answer": "a"}, {"turn": True, "answer": "b"}])
        self.assertEqual(len(out), 2)

    def test_merge_turns_none_inputs(self):
        self.assertEqual(merge_turns(None, None), [])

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
