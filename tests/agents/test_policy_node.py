"""policy 节点测试：AnswerDraft 结构化答案校验与无检索修复。"""

from __future__ import annotations

import unittest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from src.agents.answer import AnswerClaim, AnswerDraft, AnswerValidationError
from src.agents.policy_node import make_policy_node
from src.infra.llm import StubChat
from tests.agents._fakes import PACK


class PolicyStructuredAnswerTests(unittest.IsolatedAsyncioTestCase):
    async def test_renders_structured_answer_and_drops_raw_tool_messages(self):
        window = [HumanMessage(content="问题")]
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {"query": "问题"}, "id": "r1"}],
            ),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=PACK),
            AIMessage(
                content="",
                tool_calls=[{"name": "AnswerDraft", "args": {}, "id": "a1"}],
            ),
            ToolMessage(content="structured", tool_call_id="a1", name="AnswerDraft"),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {
                    "messages": [*window, *new_messages],
                    "structured_response": AnswerDraft(
                        claims=[AnswerClaim(text="最终结论。", evidence_ranks=[1])]
                    ),
                }

        node = make_policy_node(Policy(), StubChat())  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(len(out["messages"]), 3)
        self.assertEqual(out["messages"][0].tool_calls[0]["name"], "rag_search")
        self.assertIsInstance(out["messages"][1], ToolMessage)
        self.assertEqual(out["messages"][2].content, "最终结论。[1]")

    async def test_missing_structured_answer_is_repaired_once(self):
        window = [HumanMessage(content="那销户呢？")]
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {"query": "销户"}, "id": "r1"}],
            ),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=PACK),
            AIMessage(content="只找到销户触发条件，未找到材料清单。"),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {"messages": [*window, *new_messages]}

        class Repair:
            def __init__(self):
                self.inputs = []
                self.schema = None

            def with_structured_output(self, schema):
                self.schema = schema
                parent = self

                class Structured:
                    async def ainvoke(self, messages, config):
                        parent.inputs.append(list(messages))
                        return AnswerDraft(
                            claims=[
                                AnswerClaim(
                                    text="只找到销户触发条件，未找到材料清单。",
                                    evidence_ranks=[1],
                                )
                            ]
                        )

                return Structured()

        repair = Repair()
        node = make_policy_node(Policy(), repair)  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertIs(repair.schema, AnswerDraft)
        self.assertEqual(len(repair.inputs), 1)
        self.assertIsInstance(repair.inputs[0][-1], HumanMessage)
        self.assertEqual(len(out["messages"]), 3)
        self.assertEqual(out["messages"][-1].content, "只找到销户触发条件，未找到材料清单。[1]")
        self.assertNotIn("上一轮未返回", str(out["messages"]))

    async def test_failed_repair_remains_controlled_validation_error(self):
        window = [HumanMessage(content="问题")]

        class Policy:
            async def ainvoke(self, state, config):
                return {"messages": [*window, AIMessage(content="未校验答案")]}

        class Repair:
            def with_structured_output(self, schema):
                class Structured:
                    async def ainvoke(self, messages, config):
                        return "不是 AnswerDraft"

                return Structured()

        node = make_policy_node(Policy(), Repair())  # type: ignore[arg-type]
        with self.assertRaisesRegex(AnswerValidationError, "修复未返回 AnswerDraft"):
            await node({"messages": window}, {})

    async def test_invalid_structured_rank_is_repaired_once(self):
        window = [HumanMessage(content="问题")]
        tool_message = ToolMessage(
            content="证据", tool_call_id="r1", name="rag_search", artifact=PACK
        )

        class Policy:
            async def ainvoke(self, state, config):
                return {
                    "messages": [*window, tool_message],
                    "structured_response": AnswerDraft(
                        claims=[AnswerClaim(text="错误结论。", evidence_ranks=[3])]
                    ),
                }

        class Repair:
            def __init__(self):
                self.inputs = []

            def with_structured_output(self, schema):
                parent = self

                class Structured:
                    async def ainvoke(self, messages, config):
                        parent.inputs.append(list(messages))
                        return AnswerDraft(
                            claims=[AnswerClaim(text="修正结论。", evidence_ranks=[1])]
                        )

                return Structured()

        repair = Repair()
        node = make_policy_node(Policy(), repair)  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(len(repair.inputs), 1)
        self.assertIn("合法 rank 范围为 1..2", repair.inputs[0][-1].content)
        self.assertEqual(out["messages"][-1].content, "修正结论。[1]")

    async def test_invalid_repair_is_not_retried_again(self):
        window = [HumanMessage(content="问题")]
        tool_message = ToolMessage(
            content="证据", tool_call_id="r1", name="rag_search", artifact=PACK
        )

        class Policy:
            async def ainvoke(self, state, config):
                return {
                    "messages": [*window, tool_message],
                    "structured_response": AnswerDraft(
                        claims=[AnswerClaim(text="错误结论。", evidence_ranks=[3])]
                    ),
                }

        class Repair:
            def __init__(self):
                self.calls = 0

            def with_structured_output(self, schema):
                parent = self

                class Structured:
                    async def ainvoke(self, messages, config):
                        parent.calls += 1
                        return AnswerDraft(
                            claims=[AnswerClaim(text="仍越界。", evidence_ranks=[9])]
                        )

                return Structured()

        repair = Repair()
        node = make_policy_node(Policy(), repair)  # type: ignore[arg-type]
        with self.assertRaisesRegex(AnswerValidationError, "引用越界"):
            await node({"messages": window}, {})
        self.assertEqual(repair.calls, 1)

    async def test_mixed_tool_calls_strips_non_rag_calls_from_persisted_ai_message(self):
        window = [HumanMessage(content="问题")]
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "rag_search", "args": {"query": "问题"}, "id": "r1"},
                    {"name": "AnswerDraft", "args": {}, "id": "a1"},
                ],
                additional_kwargs={"tool_calls": [{"id": "r1"}, {"id": "a1"}]},
            ),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=PACK),
            ToolMessage(content="structured", tool_call_id="a1", name="AnswerDraft"),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {
                    "messages": [*window, *new_messages],
                    "structured_response": AnswerDraft(
                        claims=[AnswerClaim(text="最终结论。", evidence_ranks=[1])]
                    ),
                }

        node = make_policy_node(Policy(), StubChat())  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(len(out["messages"]), 3)
        persisted_ai = out["messages"][0]
        self.assertIsInstance(persisted_ai, AIMessage)
        self.assertEqual([call["id"] for call in persisted_ai.tool_calls], ["r1"])
        self.assertNotIn("tool_calls", persisted_ai.additional_kwargs)

    async def test_interleaved_tool_artifacts_use_max_evidence_count(self):
        window = [HumanMessage(content="问题")]
        smaller_pack = {**PACK, "evidence": [PACK["evidence"][0]]}
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "rag_search", "args": {"query": "甲"}, "id": "r1"},
                    {"name": "rag_search", "args": {"query": "乙"}, "id": "r2"},
                    {"name": "rag_search", "args": {"query": "丙"}, "id": "r3"},
                ],
            ),
            ToolMessage(content="证据2条", tool_call_id="r1", name="rag_search", artifact=PACK),
            ToolMessage(
                content="证据1条", tool_call_id="r2", name="rag_search", artifact=smaller_pack
            ),
            ToolMessage(content="达上限", tool_call_id="r3", name="rag_search", artifact=None),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {
                    "messages": [*window, *new_messages],
                    "structured_response": AnswerDraft(
                        claims=[AnswerClaim(text="引用第二条。", evidence_ranks=[2])]
                    ),
                }

        node = make_policy_node(Policy(), StubChat())  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(out["messages"][-1].content, "引用第二条。[2]")

    async def test_missing_draft_repair_with_invalid_rank_gets_validation_repair(self):
        window = [HumanMessage(content="问题")]
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {"query": "问题"}, "id": "r1"}],
            ),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=PACK),
            AIMessage(content="纯文本回复"),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {"messages": [*window, *new_messages]}

        class Repair:
            def __init__(self):
                self.inputs = []

            def with_structured_output(self, schema):
                parent = self

                class Structured:
                    async def ainvoke(self, messages, config):
                        parent.inputs.append(list(messages))
                        if len(parent.inputs) == 1:
                            return AnswerDraft(
                                claims=[AnswerClaim(text="首次修复越界。", evidence_ranks=[9])]
                            )
                        return AnswerDraft(
                            claims=[AnswerClaim(text="二次修复合法。", evidence_ranks=[2])]
                        )

                return Structured()

        repair = Repair()
        node = make_policy_node(Policy(), repair)  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(len(repair.inputs), 2)
        self.assertIn("合法 rank 范围为 1..2", repair.inputs[1][-1].content)
        self.assertEqual(out["messages"][-1].content, "二次修复合法。[2]")

    async def test_repair_still_prepends_system_prompt_when_summary_present(self):
        """长对话带滚动摘要 SystemMessage 时，修复调用仍必须注入主系统提示词。"""
        from src.agents.policy_node import answer_system_prompt

        window = [HumanMessage(content="问题")]

        class Policy:
            async def ainvoke(self, state, config):
                return {
                    "messages": [
                        *state["messages"],
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "rag_search", "args": {"query": "问题"}, "id": "r1"}
                            ],
                        ),
                        ToolMessage(
                            content="证据", tool_call_id="r1", name="rag_search", artifact=PACK
                        ),
                        AIMessage(content="未走结构化"),
                    ]
                }

        class Repair:
            def __init__(self):
                self.seen_messages = []

            def with_structured_output(self, schema):
                parent = self

                class Structured:
                    async def ainvoke(self, messages, config):
                        parent.seen_messages = list(messages)
                        return AnswerDraft(
                            claims=[AnswerClaim(text="修复后结论。", evidence_ranks=[1])]
                        )

                return Structured()

        repair = Repair()
        node = make_policy_node(Policy(), repair)  # type: ignore[arg-type]
        out = await node({"messages": window, "summary": "前八轮讨论了北京基本户。"}, {})
        self.assertEqual(out["messages"][-1].content, "修复后结论。[1]")
        sys_msgs = [m for m in repair.seen_messages if m.type == "system"]
        self.assertEqual(len(sys_msgs), 2)
        self.assertEqual(sys_msgs[0].content, answer_system_prompt())
        self.assertIn("北京基本户", sys_msgs[1].content)


if __name__ == "__main__":
    unittest.main()
