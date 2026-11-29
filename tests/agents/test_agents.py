"""模型驱动编排层的测试：工具协议 / 路由 / 状态判定 / 流式过滤。

这些用例的共同目标：**在不联网、不连 Qdrant 的前提下，把新编排的行为钉住**。
stub 模型负责「模型会不会调工具」，检索打桩负责「工具返回什么」，
两者分离，失败时能立刻判断是协议问题还是检索问题。
"""

from __future__ import annotations

import json
import unittest
from typing import get_args
from unittest.mock import AsyncMock, patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, SecretStr

from src.agents.answer import AnswerClaim, AnswerDraft, AnswerValidationError
from src.agents.contracts import AgentMeta
from src.agents.finalize_node import _derive_status, _record_trace
from src.agents.graph import RECURSION_LIMIT, build_graph
from src.agents.messages import MODEL_CONTEXT_TURNS, current_turn_messages, last_answer_text
from src.agents.metrics import render_evidence as render_metric_evidence
from src.agents.policy_node import make_policy_node
from src.agents.response import ChatResponse, to_response
from src.agents.route_node import make_route_node
from src.agents.router import (
    ROUTE_PROMPT,
    RouteResult,
    _model_route,
    _parse_route,
    match_social,
    route,
)
from src.agents.run import _config, arun, astream
from src.infra.llm import LLMError, OpenAICompatibleChat, StubChat, _payload_messages
from src.memory.sessions import list_sessions
from src.retrieval.bootstrap import build_retrieval_context
from src.retrieval.chain import PRODUCT_TIER
from src.tools.agent_tools import apolicy_search, rag_search, render_evidence
from src.tools.contracts import (
    RouteTrace,
    ToolErrorRecord,
    ToolErrorTrace,
    ToolSuccessRecord,
    ToolSuccessTrace,
    ToolTrace,
    TraceRecorder,
)

PACK = {
    "evidence": [
        {
            "chunk_id": "A09#001",
            "doc_id": "A09",
            "rank": 1,
            "section": "申请材料",
            "content": "需营业执照",
        },
        {
            "chunk_id": "A14#001",
            "doc_id": "A14",
            "rank": 2,
            "section": "材料",
            "content": "需身份证明",
        },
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
        system = "\n".join(str(message.content) for message in messages if message.type == "system")
        if "意图路由节点" in system:
            content = '{"intent": "policy_qa", "reason": "no-tool 业务问题"}'
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "AnswerDraft",
                                "args": {
                                    "claims": [
                                        {"text": "直接回答，未查制度。", "evidence_ranks": []}
                                    ]
                                },
                                "id": "no-tool-answer",
                            }
                        ],
                    )
                )
            ]
        )


class FreeTextChat(BaseChatModel):
    """首次 policy 返回自由文本，结构化修复调用再返回 AnswerDraft。"""

    model: str = "free-text"
    tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "free-text"

    def bind_tools(self, tools, **kwargs) -> FreeTextChat:
        self.tool_names = [getattr(tool, "name", getattr(tool, "__name__", "")) for tool in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError("同步调用已移除")

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        system = "\n".join(str(message.content) for message in messages if message.type == "system")
        if "意图路由节点" in system:
            content = '{"intent": "policy_qa", "reason": "free-text 业务问题"}'
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        if "AnswerDraft" in self.tool_names and "rag_search" not in self.tool_names:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "AnswerDraft",
                                    "args": {
                                        "claims": [
                                            {
                                                "text": "修复后的结论。",
                                                "evidence_ranks": [],
                                            }
                                        ]
                                    },
                                    "id": "repaired-answer",
                                }
                            ],
                        )
                    )
                ]
            )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="未校验答案 [99]"))]
        )

    async def _astream(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        system = "\n".join(str(message.content) for message in messages if message.type == "system")
        if "意图路由节点" in system:
            return
        if "AnswerDraft" in self.tool_names and "rag_search" not in self.tool_names:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": "AnswerDraft",
                            "args": json.dumps(
                                {"claims": [{"text": "修复后的结论。", "evidence_ranks": []}]},
                                ensure_ascii=False,
                            ),
                            "id": "repaired-answer",
                            "index": 0,
                        }
                    ],
                )
            )
            return
        yield ChatGenerationChunk(message=AIMessageChunk(content="未校验答案 [99]"))


class RecordingChat(BaseChatModel):
    """记录 policy 模型输入，并按当前轮是否已有工具结果决定是否检索。"""

    model: str = "recording"
    policy_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording"

    def bind_tools(self, tools, **kwargs) -> RecordingChat:
        self.tool_names = [getattr(tool, "name", "") for tool in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError("同步调用已移除")

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        system = "\n".join(str(message.content) for message in messages if message.type == "system")
        if "意图路由节点" in system:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content='{"intent": "policy_qa", "reason": "recording 业务问题"}'
                        )
                    )
                ]
            )

        self.policy_inputs.append(list(messages))
        question = next(message.text for message in reversed(messages) if message.type == "human")
        if not any(isinstance(message, ToolMessage) for message in current_turn_messages(messages)):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "rag_search",
                                    "args": {"query": question},
                                    "id": f"recording-{len(self.policy_inputs)}",
                                }
                            ],
                        )
                    )
                ]
            )
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "AnswerDraft",
                                "args": {
                                    "claims": [{"text": f"回答：{question}", "evidence_ranks": [1]}]
                                },
                                "id": f"recording-answer-{len(self.policy_inputs)}",
                            }
                        ],
                    )
                )
            ]
        )


class _FakeStructuredOutput:
    def __init__(self, parent):
        self.parent = parent

    def with_config(self, *args, **kwargs):
        return self

    async def ainvoke(self, messages):
        raw = await self.parent.ainvoke(messages)
        parsed = _parse_route(raw.text)
        return {
            "raw": raw,
            "parsed": parsed,
            "parsing_error": None if parsed is not None else ValueError("无法解析"),
        }


class FakeRouter:
    """模拟 LangChain Structured Output 的路由模型。"""

    def __init__(self, text: str = "", boom: bool = False) -> None:
        self.text = text
        self.boom = boom
        self.calls = 0
        self.schema = None
        self.inputs: list[list[BaseMessage]] = []

    def with_config(self, *args, **kwargs) -> FakeRouter:
        return self

    def with_structured_output(self, schema, *, include_raw=False):
        self.schema = schema
        return _FakeStructuredOutput(self)

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls += 1
        self.inputs.append(list(messages))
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
    def test_prompt_uses_structured_output_contract(self):
        self.assertIn("RouteResult", ROUTE_PROMPT)
        self.assertNotIn("只输出 JSON", ROUTE_PROMPT)
        self.assertNotIn('输出格式：{"intent"', ROUTE_PROMPT)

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

    async def test_uses_route_result_structured_output(self):
        model = FakeRouter('{"intent": "policy_qa", "reason": "业务问题"}')
        result = await route("开户材料", model)  # type: ignore[arg-type]
        self.assertIs(model.schema, RouteResult)
        self.assertEqual(result.source, "model")

    async def test_route_receives_recent_dialogue_context(self):
        model = FakeRouter('{"intent": "policy_qa", "reason": "承接上文"}')
        context = "用户：基本户怎么开？\n助手：需要营业执照等材料。"
        result = await route("那材料呢？", model, context=context)  # type: ignore[arg-type]
        self.assertEqual(result.intent, "policy_qa")
        sent = model.inputs[0][-1].text
        self.assertIn(context, sent)
        self.assertIn("那材料呢？", sent)

    async def test_model_cannot_forge_route_source(self):
        class Structured:
            def with_config(self, *args, **kwargs):
                return self

            async def ainvoke(self, messages):
                return {
                    "parsed": RouteResult(intent="policy_qa", reason="伪造", source="rule"),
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
        self.assertEqual(result.intent, "policy_qa")
        self.assertEqual(result.source, "model")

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

    def test_explicit_insufficient_evidence_is_not_ok(self):
        pack = {"query_status": "ok", "evidence": [{"content": "正文"}], "sources": ["A01"]}
        records = [{"ok": True}]
        for answer in (
            "知识库中未检索到相关依据。",
            "现有证据不足，无法确认具体材料。",
            "资料未覆盖该问题。",
            "无法据以回答销户流程。",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    _derive_status("policy_qa", records, pack, answer),
                    "insufficient_evidence",
                )

    def test_normal_answer_and_quoted_insufficiency_stay_ok(self):
        pack = {"query_status": "ok", "evidence": [{"content": "正文"}], "sources": ["A01"]}
        records = [{"ok": True}]
        for answer in (
            "需提交营业执照 [1]。",
            "制度规定证据不足时应补充材料 [1]。",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(_derive_status("policy_qa", records, pack, answer), "ok")

    def test_empty_evidence_takes_priority_over_answer_text(self):
        pack = {"query_status": "ok", "evidence": [], "sources": []}
        self.assertEqual(
            _derive_status("policy_qa", [{"ok": True}], pack, "知识库中未检索到相关依据。"),
            "no_evidence",
        )

    def test_out_of_range_citation_is_not_ok(self):
        pack = {
            "query_status": "ok",
            "evidence": [{"rank": i, "content": "正文"} for i in range(1, 13)],
            "sources": ["A01"],
        }
        self.assertEqual(
            _derive_status("policy_qa", [{"ok": True}], pack, "结论见 [26]。"),
            "citation_invalid",
        )

    def test_citation_invalid_takes_priority_over_insufficient_evidence(self):
        pack = {
            "query_status": "ok",
            "evidence": [{"rank": 1, "content": "正文"}],
            "sources": ["A01"],
        }
        self.assertEqual(
            _derive_status("policy_qa", [{"ok": True}], pack, "证据不足，结论见 [9]。"),
            "citation_invalid",
        )

    def test_citation_invalid_response_has_error_detail(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="问题"), AIMessage(content="结论见 [2]。")],
                "status": "citation_invalid",
                "route": "policy_qa",
                "trace": [],
                "meta": {},
            }
        )
        self.assertEqual(response["errors"][0]["node"], "finalize")
        self.assertEqual(response["errors"][0]["type"], "CitationOutOfRange")


class ConfigTests(unittest.TestCase):
    def test_empty_optional_values_are_omitted(self):
        recorder: TraceRecorder = []
        self.assertEqual(
            _config("", recorder, "", None),
            {
                "configurable": {
                    "trace_recorder": recorder,
                    "evidence_recorder": [],
                    "tool_call_budget": {"used": 0},
                },
                "recursion_limit": RECURSION_LIMIT,
            },
        )

    def test_injected_objects_are_passed_through(self):
        recorder: TraceRecorder = []
        context = build_retrieval_context()
        config = _config("thread-1", recorder, "stub", context)
        configurable = config["configurable"]
        self.assertEqual(
            set(configurable),
            {
                "trace_recorder",
                "thread_id",
                "channel_id",
                "retrieval_context",
                "evidence_recorder",
                "tool_call_budget",
            },
        )
        self.assertIs(configurable["trace_recorder"], recorder)
        self.assertIs(configurable["retrieval_context"], context)
        self.assertEqual(configurable["thread_id"], "thread-1")
        self.assertEqual(configurable["channel_id"], "stub")
        self.assertEqual(config["recursion_limit"], RECURSION_LIMIT)


class ToolContractTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _one_pack(doc_id: str) -> dict:
        return {
            "query": {},
            "query_status": "ok",
            "sources": [doc_id],
            "stats": {},
            "evidence": [
                {
                    "rank": 1,
                    "chunk_id": f"{doc_id}#001",
                    "doc_id": doc_id,
                    "doc_title": doc_id,
                    "version": "V1",
                    "status": "现行有效",
                    "section": "节",
                    "page_start": 1,
                    "score": 1.0,
                    "hit_by": ["semantic"],
                    "content": f"{doc_id}正文",
                }
            ],
        }

    @staticmethod
    def _call(query: str, call_id: str) -> dict:
        return {
            "type": "tool_call",
            "id": call_id,
            "name": "rag_search",
            "args": {"query": query},
        }

    async def test_input_schema_only_exposes_query(self):
        schema = rag_search.get_input_schema()
        self.assertEqual(set(schema.model_fields), {"query"})
        self.assertEqual(schema.model_json_schema()["required"], ["query"])

    async def test_output_separates_model_content_from_artifact(self):
        self.assertEqual(rag_search.response_format, "content_and_artifact")
        recorder = []
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            message = await rag_search.ainvoke(
                {
                    "type": "tool_call",
                    "id": "contract-call",
                    "name": "rag_search",
                    "args": {"query": "开户材料"},
                },
                config={"configurable": {"trace_recorder": recorder}},
            )

        self.assertIsInstance(message, ToolMessage)
        content = str(message.content)
        self.assertIn("query_status=ok", content)
        self.assertIn("[1]", content)
        self.assertIn("doc_id=A09", content)
        self.assertIn("需营业执照", content)
        self.assertNotIn('"stats"', content)
        self.assertNotIn("top_score", content)
        self.assertNotIn('"query"', content)
        self.assertEqual(message.artifact, PACK)
        self.assertEqual(
            set(recorder[0]),
            {
                "node",
                "query",
                "ok",
                "query_status",
                "n_evidence",
                "sources",
                "top_score",
                "elapsed_ms",
            },
        )

    async def test_multiple_searches_use_global_citation_ranks(self):
        first = self._one_pack("A01")
        second = self._one_pack("A02")
        evidence_recorder = []
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": evidence_recorder,
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, second])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertIn("[2]", str(message.content))
        self.assertEqual([e["doc_id"] for e in message.artifact["evidence"]], ["A01", "A02"])
        self.assertEqual(message.artifact["sources"], ["A01", "A02"])
        self.assertEqual(len(evidence_recorder), 2)

    async def test_empty_second_search_keeps_previous_evidence(self):
        first = self._one_pack("A01")
        empty = {
            "query": {},
            "query_status": "empty_query",
            "sources": [],
            "stats": {},
            "evidence": [],
        }
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, empty])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertEqual(message.artifact["query_status"], "ok")
        self.assertEqual([e["doc_id"] for e in message.artifact["evidence"]], ["A01"])
        self.assertIn("empty_query", str(message.content))

    async def test_duplicate_chunks_are_not_renumbered_or_rerendered(self):
        first = self._one_pack("A01")
        second = self._one_pack("A02")
        second["evidence"].insert(0, dict(first["evidence"][0]))
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, second])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertIn("[2]", str(message.content))
        self.assertNotIn("[1]", str(message.content))
        self.assertEqual(
            [e["chunk_id"] for e in message.artifact["evidence"]], ["A01#001", "A02#001"]
        )
        self.assertEqual([e["rank"] for e in message.artifact["evidence"]], [1, 2])
        self.assertEqual(message.artifact["sources"], ["A01", "A02"])

    async def test_all_duplicate_search_returns_no_new_evidence_message(self):
        first = self._one_pack("A01")
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=[first, first])):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            message = await rag_search.ainvoke(self._call("乙", "c2"), config=config)

        self.assertIn("未返回新增证据", str(message.content))
        self.assertEqual(len(message.artifact["evidence"]), 1)
        self.assertEqual(message.artifact["evidence"][0]["rank"], 1)

    async def test_third_search_is_blocked_by_budget(self):
        packs = [self._one_pack(f"A0{i}") for i in range(1, 4)]
        retrieve = AsyncMock(side_effect=packs)
        config = {
            "configurable": {
                "trace_recorder": [],
                "evidence_recorder": [],
                "tool_call_budget": {"used": 0},
            }
        }
        with patch("src.tools.agent_tools.aretrieve", new=retrieve):
            await rag_search.ainvoke(self._call("甲", "c1"), config=config)
            await rag_search.ainvoke(self._call("乙", "c2"), config=config)
            message = await rag_search.ainvoke(self._call("丙", "c3"), config=config)

        self.assertEqual(retrieve.await_count, 2)
        self.assertIn("检索次数已达上限", str(message.content))
        self.assertEqual(len(message.artifact["evidence"]), 2)

    async def test_metric_renderer_matches_tool_header(self):
        tool_lines = render_evidence(PACK).splitlines()
        metric_lines = render_metric_evidence(PACK["evidence"]).splitlines()
        self.assertEqual(tool_lines[2], metric_lines[0])

    async def test_failed_call_record_shape_is_frozen(self):
        recorder: TraceRecorder = []
        with patch(
            "src.tools.agent_tools.aretrieve", new=AsyncMock(side_effect=RuntimeError("boom"))
        ):
            with self.assertRaises(RuntimeError):
                await apolicy_search("开户材料", {"configurable": {"trace_recorder": recorder}})

        self.assertEqual(set(recorder[0]), {"node", "query", "ok", "error", "elapsed_ms"})
        self.assertIs(recorder[0]["ok"], False)
        self.assertEqual(recorder[0]["error"], "RuntimeError")

    async def test_empty_result_still_has_artifact(self):
        empty = {"evidence": [], "sources": [], "query_status": "empty_query", "stats": {}}
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=empty)):
            message = await rag_search.ainvoke(
                {
                    "type": "tool_call",
                    "id": "empty-call",
                    "name": "rag_search",
                    "args": {"query": ""},
                }
            )

        self.assertIsInstance(message, ToolMessage)
        self.assertIn("query_status=empty_query", str(message.content))
        self.assertIn("未检索到相关依据", str(message.content))
        self.assertEqual(message.artifact, empty)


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


class FlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_flow_calls_tool_and_reports_evidence(self):
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            result = await arun("企业开立基本存款账户需要什么材料？", channel_id="stub")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(result["sources"], PACK["sources"])
        self.assertTrue(result["answer"])
        self.assertEqual([t.get("node") for t in result["trace"]], ["route", "rag_search"])
        self.assertEqual(set(result["trace"][0]), {"turn", "node", "action", "reason", "source"})
        self.assertEqual(
            set(result["trace"][1]),
            {
                "turn",
                "node",
                "query",
                "ok",
                "query_status",
                "n_evidence",
                "sources",
                "top_score",
                "elapsed_ms",
            },
        )
        self.assertTrue(all("turn" in t for t in result["trace"]))
        self.assertTrue(all("pack" not in t for t in result["trace"]))
        self.assertTrue(result["trace"][1]["ok"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["meta"]["route"], "policy_qa")
        self.assertEqual(result["meta"]["route_source"], result["trace"][0]["source"])
        self.assertEqual(result["verdict"]["reason"], result["trace"][0]["reason"])

    async def test_policy_tool_message_keeps_pack_as_artifact(self):
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            out = await build_graph(StubChat()).ainvoke(
                {"messages": [HumanMessage(content="企业开立基本存款账户需要什么材料？")]},
                config={"configurable": {"trace_recorder": []}},
            )

        tool_messages = [m for m in out["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertNotIn('"stats"', str(tool_messages[0].content))
        self.assertEqual(tool_messages[0].artifact, PACK)
        for key in ("question", "route_reason", "answer", "last_pack", "errors"):
            self.assertNotIn(key, out)
        response = to_response(out)
        self.assertEqual(response["evidence"], PACK["evidence"])
        self.assertEqual(response["sources"], PACK["sources"])

    async def test_model_context_trims_turns_but_checkpoint_keeps_all(self):
        checkpointer = InMemorySaver()
        model = RecordingChat()
        graph = build_graph(model, checkpointer)
        questions = [f"开户问题{i}" for i in range(1, 6)]
        config = {"configurable": {"thread_id": "context-thread"}}

        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            for question in questions:
                out = await graph.ainvoke(
                    {"messages": [HumanMessage(content=question)]},
                    {"configurable": {"thread_id": "context-thread", "trace_recorder": []}},
                )

        self.assertEqual(len(model.policy_inputs), len(questions) * 2)
        for index, seen in enumerate(model.policy_inputs):
            turn_index = index // 2
            expected = questions[max(0, turn_index - MODEL_CONTEXT_TURNS + 1) : turn_index + 1]
            self.assertEqual(
                [message.text for message in seen if message.type == "human"], expected
            )

        snapshot = await graph.aget_state(config)
        messages = snapshot.values["messages"]
        self.assertEqual(
            [message.text for message in messages if message.type == "human"], questions
        )
        self.assertEqual(len(messages), len(questions) * 4)
        self.assertEqual(len({message.id for message in messages}), len(messages))

        response = to_response(out)
        self.assertEqual(response["answer"], f"回答：{questions[-1]}[1]")
        self.assertEqual(response["evidence"], PACK["evidence"])
        self.assertEqual([item["question"] for item in out["history"]], questions[-3:])
        self.assertEqual([item["node"] for item in response["trace"]], ["route", "rag_search"])
        sessions = await list_sessions(checkpointer)
        self.assertEqual(sessions[0]["last_question"], questions[-1])

    async def test_policy_subgraph_does_not_write_checkpoints(self):
        checkpointer = InMemorySaver()
        graph = build_graph(StubChat(), checkpointer)
        config = {"configurable": {"thread_id": "outer-only", "trace_recorder": []}}
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            await graph.ainvoke({"messages": [HumanMessage(content="问题")]}, config)
        snapshots = [item async for item in checkpointer.alist(config)]
        self.assertTrue(snapshots)
        self.assertFalse(
            any(item.config["configurable"].get("checkpoint_ns") for item in snapshots)
        )

    async def test_policy_free_text_is_repaired_without_streaming(self):
        events = []
        async for event in astream(
            "开户材料", channel_id="stub", model_factory=lambda *_: FreeTextChat()
        ):
            events.append(event)
        tokens = [payload for kind, payload in events if kind == "token"]
        done = next(payload for kind, payload in events if kind == "done")
        self.assertEqual(tokens, [])
        self.assertIn("修复后的结论", to_response(done)["answer"])
        self.assertNotIn("未校验答案", to_response(done)["answer"])

    async def test_model_factory_is_injected(self):
        calls: list[tuple[str | None, str | None]] = []

        def factory(channel_id, model):
            calls.append((channel_id, model))
            return StubChat()

        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            result = await arun(
                "企业开立基本存款账户需要什么材料？",
                channel_id="stub",
                model="stub-model",
                model_factory=factory,
            )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(calls, [("stub", "stub-model")])

    async def test_tool_forwards_injected_retrieval_context(self):
        context = build_retrieval_context()
        retrieve = AsyncMock(return_value=PACK)
        with patch("src.tools.agent_tools.aretrieve", retrieve):
            await apolicy_search("开户材料", {"configurable": {"retrieval_context": context}})
        retrieve.assert_awaited_once_with("开户材料", context=context)

    async def test_structured_answer_does_not_stream_raw_tool_json(self):
        events = []
        with patch("src.tools.agent_tools.aretrieve", new=AsyncMock(return_value=PACK)):
            async for event in astream("开立基本户要什么材料", channel_id="stub"):
                events.append(event)
        tokens = [payload for kind, payload in events if kind == "token"]
        done = next(payload for kind, payload in events if kind == "done")
        self.assertEqual(tokens, [])
        self.assertIn("stub 答案", to_response(done)["answer"])
        self.assertNotIn("AnswerDraft", to_response(done)["answer"])

    async def test_model_never_calling_tool_is_visible(self):
        graph = build_graph(NoToolChat())
        out = await graph.ainvoke({"messages": [HumanMessage(content="开户材料")]})
        self.assertEqual(out["status"], "no_retrieval")
        self.assertNotIn("last_pack", out)
        self.assertNotIn("answer", out)
        self.assertNotIn("question", out)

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
        response = to_response(out)
        self.assertEqual(response["meta"]["retrieval_tier"], PRODUCT_TIER)
        self.assertEqual(set(response["meta"]), set(AgentMeta.__optional_keys__))
        self.assertNotIn("route", out["meta"])
        self.assertNotIn("route_source", out["meta"])

    async def test_route_node_does_not_write_invalid_status(self):
        node = make_route_node(FakeRouter('{"intent": "policy_qa", "reason": "业务"}'))
        out = await node({"messages": [HumanMessage(content="开户材料")]}, {})
        self.assertNotIn("status", out)

    async def test_rule_route_verdict_is_attributed_to_rule(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="你好"), AIMessage(content="您好")],
                "status": "ok",
                "route": "chitchat",
                "trace": [
                    {
                        "node": "route",
                        "turn": 1,
                        "action": "chitchat",
                        "reason": "规则",
                        "source": "rule",
                    }
                ],
                "meta": {},
            }
        )
        self.assertEqual(response["verdict"]["judge"], "rule")

    async def test_generate_error_response_has_error_detail(self):
        response = to_response(
            {
                "messages": [HumanMessage(content="问题")],
                "status": "generate_error",
                "route": "policy_qa",
                "trace": [],
                "meta": {},
            }
        )
        self.assertEqual(len(response["errors"]), 1)
        self.assertEqual(response["errors"][0]["node"], "policy_qa")
        self.assertEqual(response["errors"][0]["type"], "EmptyAnswer")

    async def test_response_contract_keys_are_frozen(self):
        """前端字段契约不能因换代而变：键集写死，删改任一键都会失败。"""
        r = to_response(
            {
                "messages": [HumanMessage(content="q"), AIMessage(content="a")],
                "status": "ok",
                "route": "policy_qa",
                "trace": [
                    {
                        "node": "route",
                        "action": "policy_qa",
                        "reason": "业务问题",
                        "source": "model",
                    }
                ],
                "meta": {"model": "m"},
            }
        )
        self.assertEqual(r["answer"], "a")
        self.assertEqual(r["meta"]["route"], "policy_qa")
        required = {
            "answer",
            "status",
            "sources",
            "evidence",
            "query",
            "trace",
            "errors",
            "meta",
            "verdict",
        }
        self.assertEqual(set(r), required)
        self.assertEqual(set(ChatResponse.__required_keys__), required)
        self.assertEqual(set(ChatResponse.__optional_keys__), {"thread_id"})

    async def test_tool_trace_contract_keys_are_frozen(self):
        self.assertEqual(set(get_args(ToolTrace)), {RouteTrace, ToolSuccessTrace, ToolErrorTrace})
        self.assertEqual(
            set(RouteTrace.__required_keys__), {"node", "turn", "action", "reason", "source"}
        )
        self.assertEqual(RouteTrace.__optional_keys__, set())
        self.assertEqual(
            set(ToolSuccessRecord.__required_keys__),
            {
                "node",
                "query",
                "ok",
                "query_status",
                "n_evidence",
                "sources",
                "top_score",
                "elapsed_ms",
            },
        )
        self.assertEqual(
            set(ToolSuccessTrace.__required_keys__),
            {*ToolSuccessRecord.__required_keys__, "turn"},
        )
        self.assertEqual(
            set(ToolErrorRecord.__required_keys__), {"node", "query", "ok", "error", "elapsed_ms"}
        )
        self.assertEqual(
            set(ToolErrorTrace.__required_keys__), {*ToolErrorRecord.__required_keys__, "turn"}
        )

    async def test_failed_tool_trace_shape_is_frozen(self):
        records: TraceRecorder = [
            {
                "node": "rag_search",
                "query": "开户材料",
                "ok": False,
                "error": "RuntimeError",
                "elapsed_ms": 1.2,
            }
        ]
        self.assertEqual(
            _record_trace(records, 3),
            [
                {
                    "node": "rag_search",
                    "query": "开户材料",
                    "ok": False,
                    "error": "RuntimeError",
                    "elapsed_ms": 1.2,
                    "turn": 3,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
