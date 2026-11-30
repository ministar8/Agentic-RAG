"""意图路由测试：正则兜底、结构化输出解析、异常升格到 policy。"""

from __future__ import annotations

import hashlib
import unittest

from langchain_core.messages import (
    AIMessage,
)
from pydantic import SecretStr

from src.agents.router import (
    ROUTE_PROMPT,
    ROUTE_PROMPT_SHA,
    ROUTE_TIMEOUT,
    RouteResult,
    _model_route,
    _parse_route,
    _route_model,
    match_social,
    route,
)
from src.infra.llm import OpenAICompatibleChat, StubChat
from src.tools.contracts import (
    RouteSource,
)
from tests.agents._fakes import FakeRouter


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def test_prompt_uses_structured_output_contract(self):
        self.assertIn("RouteResult", ROUTE_PROMPT)
        self.assertNotIn("只输出 JSON", ROUTE_PROMPT)
        self.assertNotIn('输出格式：{"intent"', ROUTE_PROMPT)

    def test_route_prompt_sha_matches_content(self):
        expected = hashlib.sha256(ROUTE_PROMPT.encode("utf-8")).hexdigest()[:8]
        self.assertEqual(ROUTE_PROMPT_SHA, expected)

    async def test_rule_shortcircuits_without_calling_model(self):
        model = FakeRouter(boom=True)
        result = await route("你好", model)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "smalltalk")
        self.assertEqual(model.calls, 0, "寒暄应走规则短路，不该花一次模型调用")

    async def test_greeting_with_real_question_is_not_smalltalk(self):
        model = FakeRouter('{"intent": "policy", "reason": "问的是办理材料"}')
        result = await route("你好，开立基本户要什么材料", model)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy")
        self.assertEqual(match_social("你好，开立基本户要什么材料"), None)

    async def test_uses_route_result_structured_output(self):
        model = FakeRouter('{"intent": "policy", "reason": "业务问题"}')
        result = await route("开户材料", model)  # type: ignore[arg-type]
        self.assertIs(model.schema, RouteResult)
        self.assertEqual(result.source, "model")

    def test_route_source_uses_shared_alias(self):
        self.assertEqual(RouteResult.model_fields["source"].annotation, RouteSource)

    def test_route_model_uses_shorter_timeout_without_mutating_original(self):
        model = OpenAICompatibleChat(
            model="test-model",
            base_url="http://localhost:1/v1",
            api_key=SecretStr("test-key"),
            timeout=60,
        )
        routed = _route_model(model)
        self.assertEqual(routed.timeout, ROUTE_TIMEOUT)
        self.assertEqual(model.timeout, 60)

    def test_route_model_copy_failure_returns_original(self):
        class BrokenCopy:
            timeout = 60

            def model_copy(self, update):
                raise RuntimeError("copy failed")

        model = BrokenCopy()
        self.assertIs(_route_model(model), model)

    async def test_raw_json_is_used_when_structured_parsing_fails(self):
        class Structured:
            def with_config(self, *args, **kwargs):
                return self

            async def ainvoke(self, messages):
                return {
                    "parsed": None,
                    "raw": AIMessage(content='{"intent": "smalltalk", "reason": "原始 JSON"}'),
                }

        class Model:
            def with_structured_output(self, schema, *, include_raw=False):
                return Structured()

        result = await _model_route("闲聊", Model())
        self.assertIsNotNone(result)
        self.assertEqual(result.intent, "smalltalk")
        self.assertEqual(result.reason, "原始 JSON")
        self.assertEqual(result.source, "model")

    def test_malformed_first_json_does_not_hide_valid_second_object(self):
        text = '{"intent": broken} {"intent": "policy", "reason": "第二段合法"}'
        result = _parse_route(text)
        self.assertIsNotNone(result)
        self.assertEqual(result.intent, "policy")
        self.assertEqual(result.reason, "第二段合法")

    async def test_route_receives_recent_dialogue_context(self):
        model = FakeRouter('{"intent": "policy", "reason": "承接上文"}')
        context = "用户：基本户怎么开？\n助手：需要营业执照等材料。"
        result = await route("那材料呢？", model, context=context)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy")
        sent = model.inputs[0][-1].text
        self.assertIn(context, sent)
        self.assertIn("那材料呢？", sent)

    async def test_model_cannot_forge_route_source(self):
        class Structured:
            def with_config(self, *args, **kwargs):
                return self

            async def ainvoke(self, messages):
                return {
                    "parsed": RouteResult(intent="policy", reason="伪造", source="rule"),
                    "raw": None,
                }

        class Model:
            def with_structured_output(self, *args, **kwargs):
                return Structured()

        result = await _model_route("开户材料", Model())  # type: ignore[arg-type]
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "model")

    async def test_stub_supports_structured_route(self):
        result = await route("开户材料", StubChat())
        self.assertEqual(result.intent, "policy")
        self.assertEqual(result.source, "model")

    async def test_unparsable_output_escalates_to_policy(self):
        result = await route("随便说说", FakeRouter("我觉得是闲聊"))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy", "解析失败必须升格到检索分支")
        self.assertIn("不可解析", result.reason)

    async def test_model_failure_escalates_to_policy(self):
        result = await route("开户材料", FakeRouter(boom=True))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy")
        self.assertIn("路由异常", result.reason)
        self.assertEqual(result.source, "fallback", "兜底升格必须在 source 里可归因")

    async def test_greeting_with_emoji_still_shortcircuits(self):
        """归一化要清掉 emoji 与破折号，否则「你好🙂——」会被白送进模型。"""
        model = FakeRouter(boom=True)
        result = await route("你好🙂——", model)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "smalltalk")
        self.assertEqual(result.source, "rule")
        self.assertEqual(model.calls, 0)

    async def test_two_json_objects_use_the_first(self):
        """贪婪匹配会把两段 JSON 一起吞下、解析失败；应取第一个完整对象。"""
        text = '{"intent": "smalltalk", "reason": "寒暄"} 附注：{"intent": "policy"}'
        result = await route("随便说说", FakeRouter(text))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "smalltalk")
        self.assertEqual(result.source, "model")

    async def test_reason_is_truncated_to_single_line(self):
        text = '{"intent": "policy", "reason": "' + "很" * 200 + '"}'
        result = await route("开户", FakeRouter(text))  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy")
        self.assertLessEqual(len(result.reason), 120)
        self.assertNotIn("\n", result.reason)


if __name__ == "__main__":
    unittest.main()
