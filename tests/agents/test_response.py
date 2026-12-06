"""出口契约测试：payload 投影（_payload_messages）与 to_response 的 query/evidence 投影。"""

from __future__ import annotations

import unittest

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from pydantic import SecretStr

from src.agents.response import to_response
from src.infra.llm import LLMError, OpenAICompatibleChat, StubChat, _payload_messages


class PayloadTests(unittest.TestCase):
    """自研 ChatModel 的协议层：工具调用必须能被正确序列化，否则 create_agent 静默失效。"""

    def test_assistant_tool_calls_and_tool_message(self):
        messages: list[BaseMessage] = [
            HumanMessage(content="开立基本户要什么材料"),
            AIMessage(
                content="",
                tool_calls=[{"name": "rag_search", "args": {"query": "材料"}, "id": "c1"}],
            ),
            ToolMessage(content='{"ok": true}', tool_call_id="c1"),
        ]
        payload = _payload_messages(messages)
        self.assertEqual(payload[0], {"role": "user", "content": "开立基本户要什么材料"})
        # content 必须是 null 而不是 ""
        self.assertIsNone(payload[1]["content"])
        self.assertEqual(payload[1]["tool_calls"][0]["function"]["name"], "rag_search")
        self.assertEqual(payload[1]["tool_calls"][0]["function"]["arguments"], '{"query": "材料"}')
        self.assertEqual(payload[2]["role"], "tool")
        self.assertEqual(payload[2]["tool_call_id"], "c1")

    def test_tool_message_without_id_is_rejected(self):
        with self.assertRaises(LLMError):
            _payload_messages([ToolMessage(content="x", tool_call_id="")])

    def test_bind_tools_rejects_tool_choice(self):
        with self.assertRaises(LLMError):
            StubChat().bind_tools([], tool_choice="auto")

    def test_bind_tools_keeps_instance_type(self):
        model = StubChat().bind_tools([])
        self.assertIsInstance(model, StubChat)

    def test_parse_tool_calls_rejects_broken_arguments(self):
        client = OpenAICompatibleChat(
            model="m", base_url="http://localhost:1", api_key=SecretStr("k")
        )
        with self.assertRaises(LLMError):
            client._parse_tool_calls([{"function": {"name": "t", "arguments": "{oops"}}])

    def test_parse_tool_calls_empty_arguments_is_empty_dict(self):
        client = OpenAICompatibleChat(
            model="m", base_url="http://localhost:1", api_key=SecretStr("k")
        )
        self.assertEqual(
            client._parse_tool_calls([{"function": {"name": "t", "arguments": ""}}])[0]["args"],
            {},
        )


class ResponseQueryTests(unittest.TestCase):
    """B5：出口必须带 query（含 clues 与 filters_applied）。"""

    @staticmethod
    def _state(pack=None):
        messages = [HumanMessage(content="原始问题")]
        if pack is not None:
            messages.append(
                ToolMessage(content="证据", tool_call_id="c", name="rag_search", artifact=pack)
            )
        messages.append(AIMessage(content="a"))
        return {"messages": messages, "status": "ok"}

    def test_query_projected_from_pack(self):
        pack = {
            "evidence": [],
            "sources": [],
            "query": {
                "raw": "原始问题",
                "normalized": "归一后",
                "clues": {"time_mode": "current"},
                "filters_applied": {"status": "现行有效"},
            },
        }
        r = to_response(self._state(pack))
        self.assertEqual(r["query"]["filters_applied"], {"status": "现行有效"})
        self.assertEqual(r["query"]["clues"]["time_mode"], "current")
        self.assertEqual(r["query"]["normalized"], "归一后")

    def test_no_filter_is_visible_as_empty(self):
        pack = {"query": {"filters_applied": {}, "clues": {"time_mode": "historical"}}}
        r = to_response(self._state(pack))
        self.assertEqual(r["query"]["filters_applied"], {})
        self.assertEqual(r["query"]["clues"]["time_mode"], "historical")

    def test_missing_pack_degrades_to_empty_dict(self):
        r = to_response(self._state())
        self.assertEqual(r["query"], {})
        self.assertEqual(r["evidence"], [])

    def test_stale_ok_status_with_empty_current_turn_answer_becomes_generate_error(self):
        state = {
            "messages": [
                HumanMessage(content="第1轮问题"),
                AIMessage(content="第1轮答案"),
                HumanMessage(content="第2轮中断问题"),
            ],
            "turn": 2,
            "route": "policy",
            "status": "ok",
            "trace": [],
            "meta": {},
        }
        r = to_response(state)
        self.assertEqual(r["answer"], "")
        self.assertEqual(r["status"], "generate_error")
        self.assertEqual(r["errors"], [{"turn": 2, "node": "policy", "type": "EmptyAnswer"}])

    def test_generate_error_attributes_empty_answer_even_with_failed_tool_trace(self):
        state = {
            "messages": [HumanMessage(content="问题")],
            "turn": 1,
            "route": "policy",
            "status": "generate_error",
            "trace": [
                {
                    "turn": 1,
                    "node": "rag_search",
                    "query": "丙",
                    "ok": False,
                    "error": "ToolCallLimitError",
                    "elapsed_ms": 0.1,
                }
            ],
            "meta": {},
        }
        r = to_response(state)
        self.assertEqual(r["errors"], [{"turn": 1, "node": "policy", "type": "EmptyAnswer"}])


if __name__ == "__main__":
    unittest.main()
