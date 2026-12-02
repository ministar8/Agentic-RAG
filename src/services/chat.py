"""聊天应用服务：会话访问、Agent 执行与响应投影，不依赖 HTTP/SSE。"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, cast

import anyio
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agents.contracts import ChatModelFactory
from src.agents.response import ChatResponse, to_response
from src.agents.run import astream
from src.agents.schemas import AgentState
from src.infra.llm import LLMError
from src.retrieval.context import RetrievalContext
from src.services import run_control
from src.services.access import authorize_session, release, try_claim
from src.services.errors import BadRequest, RunCancelled, SessionBusy, SessionNotFound
from src.services.run_control import RunHandle
from src.services.threads import run_db
from src.stores.runs import (
    RunRecord,
    RunStore,
    record_cancelled,
    record_from_failure,
    record_from_state,
    record_interrupted,
    record_started,
)
from src.stores.sessions import DEFAULT_OWNER, SessionStore

# `ChatResponse` / `LLMError` 是 `ChatService.stream` 的对外产物：api 只认 services，
# 不直接依赖 agents / infra，所以在这里显式转出。
__all__ = [
    "ChatCommand",
    "ChatEvent",
    "ChatResponse",
    "ChatService",
    "ChatStart",
    "LLMError",
    "validate_model_choice",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatStart:
    """流开始的运行身份；`request_id` 与 `protocol_version` 由传输层补齐。

    三个 id 分工不同，不要互相替代：

    - `run_id`：runs 表主键，可反查、可取消，贯穿 `start` → `error`/`done`，日志也用它；
    - `user_message_id`：提问那条消息的 id。客户端带了就原样回显（乐观更新的锚点），
      没带则在这里生成；
    - `assistant_message_id`：本轮回答的 id，在这里生成，供前端绑定流式卡片。

    两条消息 id 都是**传输层标识**：不写 checkpoint（同 id 会被 `add_messages` 当成
    同一条消息覆盖，重复提交就会静默改写历史）、不落 runs 表，只保证一次流内稳定。
    想定位「这是哪一轮」，用 `run_id`。
    """

    session_id: str
    run_id: str
    user_message_id: str
    assistant_message_id: str
    model: str


# 与传输无关的事件；`start` 恰好一次，`token` 零到多次，`done` / `error` 恰好一次收尾。
# 注意别名在 ChatStart 之后定义：类型别名是运行时表达式，前向引用不存在。
ChatEvent = (
    tuple[Literal["start"], ChatStart]
    | tuple[Literal["token"], str]
    | tuple[Literal["done"], ChatResponse]
    | tuple[Literal["error"], Exception]
)


def validate_model_choice(
    factory: ChatModelFactory,
    channel_id: str | None,
    model: str | None,
) -> None:
    """渠道 / 模型必须能构造出来，否则抛 `BadRequest`。

    放在服务层而不是路由里：这是「这个选择能不能用」的业务判断，api 只负责把
    结果翻成 400。提前构造一次也只是试连配置——渠道名或模型名写错要在开流之前暴露，
    而不是等已经发出 200 与 SSE 头之后才在流里报错。
    """
    try:
        factory(channel_id, model)
    except LLMError as e:
        raise BadRequest(str(e)) from e


def _client_label(model: BaseChatModel) -> str:
    """`start` 帧里的模型标识：真实客户端取 `model` 字段，stub 没有这个字段就报 stub。

    模块级函数只管「从客户端实例读标签」；要不要构造客户端、构造失败怎么办，是
    `ChatService._model_label` 的事。两者同名过一段时间，读代码容易误认为递归。
    """
    label = getattr(model, "model", None)
    return str(label) if label else "stub"


@dataclass(frozen=True)
class ChatCommand:
    """一次聊天应用命令。"""

    question: str
    session_id: str
    channel_id: str | None = None
    model: str | None = None
    # 客户端生成的提问消息 id（可选）：非空时原样回显到 `start`，让前端认领乐观气泡
    user_message_id: str | None = None


class ChatService:
    """编排聊天用例，输出与传输无关的 token/done/error 事件。"""

    def __init__(
        self,
        *,
        checkpointer: BaseCheckpointSaver[str] | None,
        sessions: SessionStore | None,
        retrieval_context: RetrievalContext,
        model_factory: ChatModelFactory,
        runs: RunStore | None = None,
    ) -> None:
        """接收已组装的会话、检索、模型与运行记录依赖；`runs` 为 None 时不落运行记录。"""
        self.checkpointer = checkpointer
        self.sessions = sessions
        self.retrieval_context = retrieval_context
        self.model_factory = model_factory
        self.runs = runs

    async def stream(
        self,
        command: ChatCommand,
        *,
        owner: str = DEFAULT_OWNER,
        claim: bool = True,
    ) -> AsyncIterator[ChatEvent]:
        """先占用再裁决归属与登记会话，执行 Agent，占用由发起方释放。

        事件序：占用与归属都通过后先发 `start`（恰好一帧），随后 `token*`，
        最后恰好一帧 `done` 或 `error`。

        `claim=False` 表示调用方（HTTP 层的路由依赖）已经在响应构建前占住了会话：
        HTTP 端点要靠这一点把 `SESSION_BUSY` 变成真正的 409，而不是流内 error 帧。
        此时本方法**既不占用也不释放**——谁占用谁释放，避免「服务提前放开、依赖又放一次」
        造成占用提前失效。
        """
        if claim and not try_claim(command.session_id):
            yield ("error", SessionBusy())
            return

        started = time.perf_counter()
        run_id = str(uuid.uuid4())
        # 两条消息 id 只在本轮流内有效：不写 checkpoint（同 id 会被 add_messages 当成同一条
        # 消息覆盖，重复提交会静默改写历史）、不落 runs 表。客户端带了 user_message_id
        # 就原样回显，它是前端认领乐观气泡的锚点。
        user_message_id = command.user_message_id or str(uuid.uuid4())
        assistant_message_id = str(uuid.uuid4())
        # 预先给默认值：下面 try 里如果还没走到赋标签就抛异常，except 分支要能用它
        model_label = "unknown"
        # done 一旦发出，这一轮就已经有终态了：此时再被取消不能把 ok 改写成 cancelled
        completed = False
        # 占位行是否已落库。准入阶段（占用/归属/补标题）失败不写 runs——那说明这一轮
        # 根本没开跑；只有开跑之后的失败才值得统计。用阶段判断代替按异常类型判断，
        # 免得新增一种准入异常就被记成一次「运行失败」。
        run_started = False
        try:
            if self.sessions is not None:
                await authorize_session(self.sessions, self.checkpointer, owner, command.session_id)
                # 首问补标题：同步 SQLite，必须离开事件循环——这段代码在 SSE 生成器里跑，
                # 一旦阻塞，正在推送的这条流自己也会停。
                meta = await run_db(
                    self.sessions.touch, owner, command.session_id, command.question
                )
                if meta.owner != owner:
                    raise SessionNotFound
            model_label = self._model_label(command)
            # 先落占位行再发 start：start 一出去，客户端就能拿 run_id 来查，此时库里必须有这一行，
            # 否则整段流式期间「按 run_id 反查」都是空。终态由下面的 upsert 覆盖成真实状态。
            await self._save_run(
                record_started(
                    run_id=run_id,
                    session_id=command.session_id,
                    model=None if model_label == "unknown" else model_label,
                    channel_id=command.channel_id,
                )
            )
            run_started = True
            # 取消句柄必须在 start 之前登记：客户端拿到 run_id 的第一时间就可能来点停止
            run_control.register(
                RunHandle(
                    run_id=run_id,
                    session_id=command.session_id,
                    owner=owner,
                    scope=anyio.CancelScope(),
                )
            )
            handle = cast(RunHandle, run_control.lookup(run_id))
            with handle.scope:
                yield (
                    "start",
                    ChatStart(
                        session_id=command.session_id,
                        run_id=run_id,
                        user_message_id=user_message_id,
                        assistant_message_id=assistant_message_id,
                        model=model_label,
                    ),
                )
                async for _, payload in astream(
                    command.question,
                    checkpointer=self.checkpointer,
                    session_id=command.session_id,
                    channel_id=command.channel_id,
                    model=command.model,
                    retrieval_context=self.retrieval_context,
                    model_factory=self.model_factory,
                ):
                    if isinstance(payload, str):
                        yield ("token", payload)
                        continue
                    state = cast(AgentState, payload)
                    response = to_response(state)
                    response["session_id"] = command.session_id
                    response["run_id"] = run_id
                    # 先落记录再发 done：客户端收到 done 时，这轮已经可以被统计到
                    await self._save_run(
                        record_from_state(
                            state,
                            run_id=run_id,
                            session_id=command.session_id,
                            latency_ms=self._elapsed_ms(started),
                        )
                    )
                    yield ("done", response)
                    completed = True
            # 正常跑完与被取消都会走到这里；被取消时 CancelScope 已在退出时吞掉了 CancelledError，
            # 所以还能补一帧终止事件，让前端把气泡收尾成「已停止」而不是「连接断了」。
            # 判据用 `cancelled_caught`（取消确实被本作用域吞下）而不是 `cancel_called`
            # （有人请求过取消）：用户点了停止、但图恰好先跑完时，前者是 False，
            # 不会把一个 ok 的结果改写成 cancelled。
            if handle.scope.cancelled_caught and not completed:
                await self._save_run(
                    record_cancelled(
                        run_id=run_id,
                        session_id=command.session_id,
                        latency_ms=self._elapsed_ms(started),
                        model=None if model_label == "unknown" else model_label,
                        channel_id=command.channel_id,
                    )
                )
                yield ("error", RunCancelled())
        except anyio.get_cancelled_exc_class():
            # 连接层取消（客户端断连）：没有机会再发帧，只能把记录收尾成 `interrupted`——
            # 与「用户点停止」分开记，那条走上面的 `cancelled_caught` 分支。
            # 只有开跑之后才写：准入阶段断连没有占位行，补一条 interrupted 只是噪音。
            if run_started:
                # `shield=True` 是防御性的：实测 asyncio 后端下去掉它，`run_sync` 也会先等
                # 线程写完再抛取消，记录并不会丢；但取消已在进行中时，后续每个 await 检查点
                # 都可能被再次投递，shield 让「等这次写入结束」这段等待不被二次打断。
                with anyio.CancelScope(shield=True):
                    await self._save_run(
                        record_interrupted(
                            run_id=run_id,
                            session_id=command.session_id,
                            latency_ms=self._elapsed_ms(started),
                            model=None if model_label == "unknown" else model_label,
                            channel_id=command.channel_id,
                        )
                    )
            raise
        except Exception as exc:
            # 同样的阶段判断：准入失败没开跑，不写；开跑后的失败才留记录
            if run_started:
                await self._save_run(
                    record_from_failure(
                        session_id=command.session_id,
                        latency_ms=self._elapsed_ms(started),
                        error=type(exc).__name__,
                        run_id=run_id,
                        model=None if model_label == "unknown" else model_label,
                        channel_id=command.channel_id,
                    )
                )
            yield ("error", exc)
        finally:
            run_control.unregister(run_id)
            if claim:
                release(command.session_id)

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        """自 `started` 起经过的毫秒数，取整即可——运行记录不做微秒级分析。"""
        return round((time.perf_counter() - started) * 1000)

    def _model_label(self, command: ChatCommand) -> str:
        """`start` 帧要的模型名：构造客户端并读标签，失败降级为 `unknown`。

        构造失败不在这里抛：紧接着 `astream` 会用同一份配置报出真正的错误，
        这里提前失败只会把「配置错」伪装成「流开始失败」，还少一帧上下文。
        `get_chat_model` 带 cache，这里的构造不会产生第二个客户端。
        """
        try:
            return _client_label(self.model_factory(command.channel_id, command.model))
        except Exception:  # noqa: BLE001 - 配置错误交给 astream 报，start 只负责标识
            return "unknown"

    async def _save_run(self, record: RunRecord) -> None:
        """写运行记录；写失败只记日志，不能让已经算出的答案发不出去。

        走 `run_db`：每轮 2–3 次写入，单次只占微秒，但它在流式生成器里执行，
        同步写会把这条流和同进程的其它请求一起卡住。
        """
        if self.runs is None:
            return
        try:
            await run_db(self.runs.add, record)
        except Exception:  # noqa: BLE001 - 观测写入不能影响主流程，任何异常都只记日志
            logger.exception("运行记录写入失败 session=%s", record.session_id)
