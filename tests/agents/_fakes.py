"""编排层测试共享替身：假模型、假路由、固定检索包。

只放被两个以上测试文件共用的东西；单一文件私有的替身留在该文件。
"""

from __future__ import annotations

import json
import unittest

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from src.agents.messages import current_turn_messages
from src.agents.router import (
    _parse_route,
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
            content = '{"intent": "policy", "reason": "no-tool 业务问题"}'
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
            content = '{"intent": "policy", "reason": "free-text 业务问题"}'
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
    summary_inputs: list[list[BaseMessage]] = Field(default_factory=list)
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
                            content='{"intent": "policy", "reason": "recording 业务问题"}'
                        )
                    )
                ]
            )
        if "对话记忆压缩器" in system:
            self.summary_inputs.append(list(messages))
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=f"滚动摘要第{len(self.summary_inputs)}版：涵盖早期开户问题。"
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


if __name__ == "__main__":
    unittest.main()
