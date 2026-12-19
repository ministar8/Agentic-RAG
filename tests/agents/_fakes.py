"""编排层测试共享替身：假模型、固定检索包。

只放被两个以上测试文件共用的东西；单一文件私有的替身留在该文件。
"""

from __future__ import annotations

import unittest

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from src.agents.messages import current_turn_messages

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
    """一次工具都不调的模型：用来复现「自主驱动下跳过检索」的可观测状态。"""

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
            generations=[ChatGeneration(message=AIMessage(content=f"回答：{question}[1]"))]
        )


if __name__ == "__main__":
    unittest.main()
