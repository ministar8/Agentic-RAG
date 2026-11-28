"""模型驱动编排层的测试：工具协议 / 路由 / 状态判定 / 流式过滤。

这些用例的共同目标：**在不联网、不连 Qdrant 的前提下，把新编排的行为钉住**。
stub 模型负责「模型会不会调工具」，检索打桩负责「工具返回什么」，
两者分离，失败时能立刻判断是协议问题还是检索问题。
"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import SecretStr

from src.agents.graph import build_graph
from src.agents.nodes import _derive_status, last_answer_text
from src.agents.response import to_response
from src.agents.router import match_social, route
from src.agents.run import arun, astream
from src.infra.llm import LLMError, OpenAICompatibleChat, StubChat, _payload_messages
from src.retrieval.pipeline import PRODUCT_TIER

PACK = {
    "evidence": [
        {"doc_id": "A09", "rank": 1, "section": "申请材料", "content": "需营业执照"},
        {"doc_id": "A14", "rank": 2, "section": "材料", "content": "需身份证明"},
    ],
    "sources": ["A09《账户管理》", "A14《开户规程》"],
    "query_status": "ok",
    "stats": {"top_score": 0.9},
}


class NoToolChat(BaseChatModel):
    """一次工具都不调的模型：用来复现「自主驱动下最尴尬的失败形态」。"""

    model: str = "no-tool"

    @property
    def _llm_type(self) -> str:
        return "no-tool"

    def bind_tools(self, tools, **kwargs) -> NoToolChat:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        """墓碑：测试模型也只走异步出口。"""
        raise NotImplementedError("同步调用已移除")

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="直接回答，未查制度。"))]
        )


class FakeRouter:
    """只实现 router 用到的两个方法：with_config / ainvoke。"""

    def __init__(self, text: str = "", boom: bool = False) -> None:
        self.text = text
        self.boom = boom
        self.calls = 0

    def with_config(self, *args, **kwargs) -> FakeRouter:
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls += 1
        if self.boom:
            raise RuntimeError("模拟路由模型故障")
        return AIMessage(content=self.text)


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


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_rule_shortcircuits_without_calling_model(self):
        model = FakeRouter(boom=True)
        result = await route("你好", model)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "chitchat")
        self.assertEqual(model.calls, 0, "寒暄应走规则短路，不该花一次模型调用")

    async def test_greeting_with_real_question_is_not_chitchat(self):
        model = FakeRouter('{"intent": "policy_qa", "reason": "问的是办理材料"}')
        result = await route("你好，开立基本户要什么材料", model)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy_qa")
        self.assertEqual(match_social("你好，开立基本户要什么材料"), None)

    async def test_unparsable_output_escalates_to_policy(self):
        result = await route("随便说说", FakeRouter("我觉得是闲聊"))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy_qa", "解析失败必须升格到检索分支")
        self.assertIn("不可解析", result.reason)

    async def test_model_failure_escalates_to_policy(self):
        result = await route("开户材料", FakeRouter(boom=True))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy_qa")
        self.assertIn("路由异常", result.reason)
        self.assertEqual(result.source, "fallback", "兜底升格必须在 source 里可归因")

    async def test_greeting_with_emoji_still_shortcircuits(self):
        """归一化要清掉 emoji 与破折号，否则「你好🙂——」会被白送进模型。"""
        model = FakeRouter(boom=True)
        result = await route("你好🙂——", model)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "chitchat")
        self.assertEqual(result.source, "rule")
        self.assertEqual(model.calls, 0)

    async def test_two_json_objects_use_the_first(self):
        """贪婪匹配会把两段 JSON 一起吞下、解析失败；应取第一个完整对象。"""
        text = '{"intent": "chitchat", "reason": "寒暄"} 附注：{"intent": "policy_qa"}'
        result = await route("随便说说", FakeRouter(text))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "chitchat")
        self.assertEqual(result.source, "model")

    async def test_reason_is_truncated_to_single_line(self):
        text = '{"intent": "policy_qa", "reason": "' + "很" * 200 + '"}'
        result = await route("开户", FakeRouter(text))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy_qa")
        self.assertLessEqual(len(result.reason), 120)
        self.assertNotIn("\n", result.reason)


class StatusTests(unittest.TestCase):
    def test_no_answer_is_generate_error(self):
        self.assertEqual(_derive_status("policy_qa", [], None, ""), "generate_error")

    def test_no_tool_call_is_no_retrieval(self):
        self.assertEqual(_derive_status("policy_qa", [], None, "答"), "no_retrieval")

    def test_tool_failure_is_retrieval_error(self):
        self.assertEqual(
            _derive_status("policy_qa", [{"ok": False}], None, "答"), "retrieval_error"
        )

    def test_empty_query_status_is_propagated(self):
        self.assertEqual(
            _derive_status("policy_qa", [{"ok": True}], {"query_status": "empty_query"}, "答"),
            "empty_query",
        )

    def test_chitchat_is_ok(self):
        self.assertEqual(_derive_status("chitchat", [], None, "答"), "ok")


class FlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_flow_calls_tool_and_reports_evidence(self):
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            result = await arun("企业开立基本存款账户需要什么材料？", channel_id="stub")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(result["sources"], PACK["sources"])
        self.assertTrue(result["answer"])
        self.assertEqual([t.get("node") for t in result["trace"]], ["route", "rag_search"])

    async def test_stream_tokens_carry_only_answer_text(self):
        tokens: list[str] = []
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            async for kind, payload in astream("开立基本户要什么材料", channel_id="stub"):
                if kind == "token":
                    tokens.append(payload)
        text = "".join(tokens)
        self.assertTrue(text.strip())
        # 工具返回的 JSON 不能当 token 推给前端（曾出现整段证据原文流入 delta）
        self.assertNotIn("evidence", text)
        self.assertNotIn('{"intent"', text)
        self.assertNotIn("[{", text)

    async def test_model_never_calling_tool_is_visible(self):
        graph = build_graph(NoToolChat())
        out = await graph.ainvoke({"messages": [HumanMessage(content="开户材料")]})
        self.assertEqual(out["status"], "no_retrieval")
        self.assertIsNone(out.get("last_pack"))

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
        self.assertEqual(out["meta"]["retrieval_tier"], PRODUCT_TIER)

    async def test_response_contract_keys_are_frozen(self):
        """前端字段契约不能因换代而变：键集写死，删改任一键都会失败。"""
        r = to_response({"last_pack": PACK, "answer": "a", "status": "ok"})
        self.assertEqual(
            set(r),
            {
                "answer",
                "status",
                "sources",
                "evidence",
                "query",
                "trace",
                "errors",
                "meta",
                "verdict",
            },
        )


if __name__ == "__main__":
    unittest.main()
