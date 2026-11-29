"""聊天应用服务：会话访问、Agent 执行与响应投影，不依赖 HTTP/SSE。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, cast

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.contracts import ChatModelFactory
from src.agents.response import ChatResponse, to_response
from src.agents.run import astream
from src.agents.schemas import AgentState
from src.retrieval.context import RetrievalContext
from src.service.errors import SessionBusy, SessionNotFound
from src.service.session_access import authorize_session, release, try_claim
from src.service.store import DEFAULT_OWNER, SessionStore

ChatEvent = (
    tuple[Literal["token"], str]
    | tuple[Literal["done"], ChatResponse]
    | tuple[Literal["error"], Exception]
)


@dataclass(frozen=True)
class ChatCommand:
    """一次聊天应用命令。"""

    question: str
    thread_id: str
    channel_id: str | None = None
    model: str | None = None


class ChatService:
    """编排聊天用例，输出与传输无关的 token/done/error 事件。"""

    def __init__(
        self,
        *,
        checkpointer: BaseCheckpointSaver[str] | None,
        sessions: SessionStore | None,
        retrieval_context: RetrievalContext,
        model_factory: ChatModelFactory,
    ) -> None:
        """接收已组装的会话、检索与模型依赖。"""
        self.checkpointer = checkpointer
        self.sessions = sessions
        self.retrieval_context = retrieval_context
        self.model_factory = model_factory

    async def stream(
        self, command: ChatCommand, *, owner: str = DEFAULT_OWNER
    ) -> AsyncIterator[ChatEvent]:
        """先占用再裁决归属与登记会话，执行 Agent 并始终释放占用。"""
        if not try_claim(command.thread_id):
            yield ("error", SessionBusy())
            return

        try:
            if self.sessions is not None:
                await authorize_session(self.sessions, self.checkpointer, owner, command.thread_id)
                meta = self.sessions.touch(owner, command.thread_id, command.question)
                if meta.owner != owner:
                    raise SessionNotFound
            async for _, payload in astream(
                command.question,
                checkpointer=self.checkpointer,
                thread_id=command.thread_id,
                channel_id=command.channel_id,
                model=command.model,
                retrieval_context=self.retrieval_context,
                model_factory=self.model_factory,
            ):
                if isinstance(payload, str):
                    yield ("token", payload)
                    continue
                response = to_response(cast(AgentState, payload))
                response["thread_id"] = command.thread_id
                yield ("done", response)
        except Exception as exc:
            yield ("error", exc)
        finally:
            release(command.thread_id)
