"""policy 节点测试：自然 Markdown 答案提取、孤立工具裁剪、状态流推送与取消清理。"""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)

from src.agents.policy_node import make_policy_node
from src.infra.llm import StubChat
from tests.agents._fakes import PACK


class PolicyNodeTests(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_markdown_answer_normalizes_citations_and_keeps_rag_messages(self):
        window = [HumanMessage(content="开立基本户要什么材料？")]
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {"query": "基本户材料"}, "id": "r1"}],
            ),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=PACK),
            AIMessage(content="需提交营业执照【1】及身份证明[1, 2]。"),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {"messages": [*window, *new_messages]}

        node = make_policy_node(Policy(), model=StubChat())  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(out["turn"], 1)
        self.assertEqual(out["route"], "policy")
        self.assertEqual(len(out["messages"]), 3)
        self.assertEqual(out["messages"][0].tool_calls[0]["name"], "rag_search")
        self.assertIsInstance(out["messages"][1], ToolMessage)
        self.assertEqual(out["messages"][2].content, "需提交营业执照[1]及身份证明[1][2]。")

    async def test_mixed_tool_calls_strips_unpaired_calls_from_persisted_ai_message(self):
        window = [HumanMessage(content="问题")]
        new_messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "rag_search", "args": {"query": "问题"}, "id": "r1"},
                    {"name": "other_tool", "args": {}, "id": "orphan-1"},
                ],
            ),
            ToolMessage(content="证据", tool_call_id="r1", name="rag_search", artifact=PACK),
            AIMessage(content="最终结论。[1]"),
        ]

        class Policy:
            async def ainvoke(self, state, config):
                return {"messages": [*window, *new_messages]}

        node = make_policy_node(Policy(), model=StubChat())  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        ai_with_tools = out["messages"][0]
        self.assertEqual(len(ai_with_tools.tool_calls), 1)
        self.assertEqual(ai_with_tools.tool_calls[0]["name"], "rag_search")
        self.assertEqual(out["messages"][-1].content, "最终结论。[1]")

    async def test_empty_answer_omits_blank_ai_message(self):
        window = [HumanMessage(content="问题")]

        class Policy:
            async def ainvoke(self, state, config):
                return {"messages": [*window, AIMessage(content="   ")]}

        node = make_policy_node(Policy(), model=StubChat())  # type: ignore[arg-type]
        out = await node({"messages": window}, {})
        self.assertEqual(out["messages"], [])

    async def test_emits_tool_and_retrieved_status_events(self):
        window = [HumanMessage(content="问题")]
        events: list[dict[str, object]] = []

        class Policy:
            def astream(self, state, config, stream_mode=None):
                async def gen():
                    yield (
                        "messages",
                        (
                            AIMessageChunk(
                                content="",
                                tool_call_chunks=[
                                    {"name": "rag_search", "args": "{}", "id": "r1", "index": 0}
                                ],
                            ),
                            {},
                        ),
                    )
                    yield (
                        "messages",
                        (
                            ToolMessage(
                                content="证据", tool_call_id="r1", name="rag_search", artifact=PACK
                            ),
                            {},
                        ),
                    )
                    yield (
                        "values",
                        {
                            "messages": [
                                *window,
                                AIMessage(
                                    content="",
                                    tool_calls=[{"name": "rag_search", "args": {}, "id": "r1"}],
                                ),
                                ToolMessage(
                                    content="证据",
                                    tool_call_id="r1",
                                    name="rag_search",
                                    artifact=PACK,
                                ),
                                AIMessage(content="结论[1]"),
                            ]
                        },
                    )

                return gen()

        node = make_policy_node(Policy(), model=StubChat())  # type: ignore[arg-type]
        with patch("src.agents.policy_node.emit_stream_event", side_effect=events.append):
            out = await node({"messages": window}, {})

        self.assertEqual(out["messages"][-1].content, "结论[1]")
        stages = [e.get("stage") for e in events]
        self.assertEqual(stages, ["retrieving", "retrieved"])

    async def test_reasoning_chunk_emits_single_thinking_status_and_closes_on_cancel(self):
        window = [HumanMessage(content="问题")]
        events: list[dict[str, object]] = []
        closed = False

        class Policy:
            def astream(self, state, config, stream_mode=None):
                async def gen():
                    nonlocal closed
                    try:
                        yield (
                            "messages",
                            (AIMessageChunk(content="", additional_kwargs={"reasoning": True}), {}),
                        )
                        yield (
                            "messages",
                            (AIMessageChunk(content="", additional_kwargs={"reasoning": True}), {}),
                        )
                        await asyncio.sleep(10)
                    finally:
                        closed = True

                return gen()

        node = make_policy_node(Policy(), model=StubChat())  # type: ignore[arg-type]
        with patch("src.agents.policy_node.emit_stream_event", side_effect=events.append):
            task = asyncio.create_task(node({"messages": window}, {}))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        thinking_events = [e for e in events if e.get("stage") == "thinking"]
        self.assertEqual(len(thinking_events), 1)
        self.assertTrue(closed)


if __name__ == "__main__":
    unittest.main()
