"""模型客户端：基于 `langchain-core` 的异步 `BaseChatModel` 实现（OpenAI 兼容 + stub）。

不引入 `langchain-openai` / `openai` SDK，阿里云百炼、DeepSeek、小米 MiMo 等
OpenAI 兼容端点共用 `OpenAICompatibleChat`；`StubChat` 供离线流程验证与单测使用。
本模块依赖框架，检索链严禁导入（由 `scripts/check_deps.py` 静态拦截）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field, SecretStr

from src.infra import settings as C

logger = logging.getLogger(__name__)
_monotonic = time.monotonic

ToolInput = Mapping[str, Any] | type | Callable[..., Any] | BaseTool
JsonDict = dict[str, Any]


def _structured_output_requested(kwargs: Mapping[str, object], tools: Iterable[ToolInput]) -> bool:
    """识别 LangChain 的结构化输出绑定：单一 schema 工具或原生元数据。"""
    return kwargs.get("ls_structured_output_format") is not None or any(
        isinstance(tool, BaseTool) and isinstance(getattr(tool, "args_schema", None), dict)
        for tool in tools
    )


def _tool_name(tool: ToolInput) -> str:
    """取 LangChain 工具或 Pydantic schema 的可见名称。"""
    if isinstance(tool, type):
        return tool.__name__
    return str(getattr(tool, "name", "rag_search"))


class LLMError(RuntimeError):
    """模型调用失败。`retryable=True` 仅用于重试耗尽或流式中断等明确瞬时故障。"""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        """初始化异常；默认不可重试，瞬时失败点须显式传入 `retryable=True`。"""
        self.retryable = retryable
        super().__init__(message)


class _Transient(Exception):
    """可重试的瞬时失败：429 / 5xx / 网络错误（4xx 与结构异常不重试）。"""


_ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def _text_of(content: object) -> str:
    """提取消息文本。LangChain 1.x 的 `content` 可能是字符串，也可能是内容块列表。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return "" if content is None else str(content)


def _chunk_text(chunk: ChatGenerationChunk) -> str:
    """取一帧要上报的 token 文本；工具调用帧的 content 合法为空串。"""
    content = chunk.message.content
    return content if isinstance(content, str) else ""


@dataclass(slots=True)
class _SSEStep:
    """单行 SSE 的解析结果：待下发增量帧及流结束/内容状态标记。"""

    chunks: list[ChatGenerationChunk] = field(default_factory=list)
    done: bool = False
    stop_stream: bool = False
    content: bool = False
    tool_call: bool = False
    reasoning: bool = False


def _payload_messages(messages: list[BaseMessage]) -> list[JsonDict]:
    """将 LangChain 消息列表转为 OpenAI chat 格式（`tool` 消息必须带 `tool_call_id`）。"""
    out: list[JsonDict] = []
    for m in messages:
        if m.type == "tool":
            call_id = getattr(m, "tool_call_id", "") or ""
            if not call_id:
                raise LLMError("tool 消息缺少 tool_call_id")
            out.append({"role": "tool", "tool_call_id": call_id, "content": _text_of(m.content)})
            continue
        role = _ROLE.get(m.type)
        if role is None:
            raise LLMError(f"不支持的消息类型 {m.type!r}（支持 system/human/ai/tool）")
        item: JsonDict = {"role": role, "content": _text_of(m.content)}
        if m.type == "ai":
            calls = list(getattr(m, "tool_calls", None) or [])
            if calls:
                # 协议要求：只带 tool_calls 时 content 可为 null，不能是 ""
                item["content"] = item["content"] or None
                item["tool_calls"] = [
                    {
                        "id": c.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c.get("args") or {}, ensure_ascii=False),
                        },
                    }
                    for i, c in enumerate(calls)
                ]
        out.append(item)
    return out


class _AsyncConn:
    """封装已建立的异步 HTTP 响应与所属 `AsyncClient`，统一生命周期关闭。"""

    def __init__(self, client: httpx.AsyncClient, response: httpx.Response) -> None:
        self._client = client
        self._response = response

    async def aread(self) -> bytes:
        """读取完整响应体（非流式路径）。"""
        return await self._response.aread()

    def aiter_lines(self) -> AsyncIterator[str]:
        """逐行迭代 SSE 响应体。"""
        return self._response.aiter_lines()

    async def aclose(self) -> None:
        """依次关闭响应与底层客户端。"""
        try:
            await self._response.aclose()
        finally:
            await self._client.aclose()


class OpenAICompatibleChat(BaseChatModel):
    """OpenAI 兼容 `/chat/completions` 异步客户端。

    连接阶段对 429 / 5xx / 网络错误按 `backoff × 2^n` 指数退避重试；4xx 与结构异常立即失败。
    """

    model: str
    base_url: str
    api_key: SecretStr = Field(repr=False, exclude=True)
    temperature: float = 0.0
    timeout: int = 60
    retries: int = 2
    backoff: float = 1.0
    extra_body: JsonDict = Field(default_factory=dict)
    # 由 bind_tools() 固化到实例副本，保证单轮对话内工具集稳定
    tools_schema: list[JsonDict] | None = None
    tool_choice: str | None = None

    @property
    def _llm_type(self) -> str:
        return "openai-compatible"

    def bind_tools(
        self,
        tools: Iterable[ToolInput],
        *,
        tool_choice: str | None = None,
        **kwargs: object,
    ) -> OpenAICompatibleChat:
        """将工具 schema 固化进新实例副本（`model_copy`），避免嵌套图丢工具 schema。

        普通工具调用禁止指定 `tool_choice`（由模型自主决策）；仅 Structured Output
        允许 `tool_choice="any"`。
        """
        from langchain_core.utils.function_calling import convert_to_openai_tool

        tool_list = list(tools)
        structured = _structured_output_requested(kwargs, tool_list)
        if tool_choice is not None and not (structured and tool_choice in ("any", "required")):
            raise LLMError("不支持 tool_choice：工具选择必须由模型自主决定")
        schema = [convert_to_openai_tool(t) for t in tool_list] if tool_list else None
        return self.model_copy(update={"tools_schema": schema, "tool_choice": tool_choice})

    def _body(
        self, messages: list[BaseMessage], stop: list[str] | None, *, stream: bool
    ) -> JsonDict:
        body: JsonDict = {
            **self.extra_body,
            "model": self.model,
            "messages": _payload_messages(messages),
        }
        if "temperature" in self.extra_body:
            # extra_body 显式声明 temperature=null 表示请求体不发送该字段（适配拒收温度的推理端点）
            body.pop("temperature", None)
        else:
            body["temperature"] = self.temperature
        if self.tools_schema:
            body["tools"] = self.tools_schema
            if self.tool_choice:
                # LangChain 内部用 "any" 表示强制调工具，OpenAI/百炼兼容协议标准值为 "required"
                body["tool_choice"] = "required" if self.tool_choice == "any" else self.tool_choice
        if stop:
            body["stop"] = list(stop)
        if stream:
            body["stream"] = True
        return body

    def _error_detail(self, value: object) -> str:
        """错误详情脱敏：密钥替换成 ***，再截断到 300 字。"""
        text = str(value)
        secret = self.api_key.get_secret_value()
        if secret:
            text = text.replace(secret, "***")
        return text[:300]

    def _check_finish(self, reason: str | None, *, allow_tool_calls: bool = False) -> None:
        """校验 `finish_reason`：仅接受 `stop` 与（允许时的）`tool_calls`，其余视为截断。"""
        if reason is None:
            return
        if reason == "stop":
            return
        if reason == "tool_calls" and allow_tool_calls:
            return
        raise LLMError(f"模型未完整生成答案：finish_reason={reason}")

    def _parse_tool_calls(self, raw_calls: object) -> list[JsonDict]:
        """将 OpenAI `message.tool_calls` 转为 LangChain 形状；参数非合法 JSON 对象即抛错。"""
        if raw_calls is None:
            return []
        if not isinstance(raw_calls, list):
            raise LLMError("tool_calls 不是数组")
        calls: list[JsonDict] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                raise LLMError("tool_calls 结构异常：期望对象")
            call_id = item.get("id")
            if call_id is not None and not isinstance(call_id, str):
                raise LLMError("tool_calls id 不是文本")
            fn = item.get("function") or {}
            if not isinstance(fn, dict):
                raise LLMError("tool_calls.function 结构异常")
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                raise LLMError("tool_calls 缺少函数名")
            arguments = fn.get("arguments")
            if arguments is None or arguments == "":
                args: object = {}
            elif isinstance(arguments, str):
                try:
                    args = json.loads(arguments)
                except ValueError as e:
                    raise LLMError(f"工具 {name} 的参数不是合法 JSON") from e
            else:
                args = arguments
            if not isinstance(args, dict):
                raise LLMError(f"工具 {name} 的参数必须是 JSON 对象")
            calls.append({"name": name, "args": args, "id": call_id or "", "type": "tool_call"})
        return calls

    def _parse_completion(self, raw: bytes) -> tuple[str, list[JsonDict]]:
        """解析非流式响应体，返回 `(文本, tool_calls)`；结构异常或两者皆空抛 `LLMError`。"""
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise LLMError("返回结构异常：期望 JSON 对象")
            if data.get("error"):
                raise LLMError(f"模型接口错误：{self._error_detail(data['error'])}")
            choice = data["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") is None:
                raise LLMError("非流式响应缺少结束原因")
            text = _text_of(message.get("content"))
            calls = self._parse_tool_calls(message.get("tool_calls"))
            self._check_finish(choice.get("finish_reason"), allow_tool_calls=True)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError("返回结构异常：缺少有效的 choices/message/content") from e
        # 有工具调用时 content 合法为空；两者都空才是异常
        if not text.strip() and not calls:
            raise LLMError("模型返回空内容（reasoning_content 不作为答案）")
        return text.strip(), calls

    async def _read_error_detail(self, resp: httpx.Response) -> str:
        """读取非 2xx 响应体并脱敏；读取自身出错时返回可读降级说明。"""
        try:
            return self._error_detail((await resp.aread()).decode("utf-8", "replace"))
        except httpx.HTTPError as e:
            return f"读取错误详情失败: {type(e).__name__}"

    async def _aopen(self, body: JsonDict) -> _AsyncConn:
        """建立异步流式连接，仅在连接阶段对 429 / 5xx / 网络错误重试。

        按调用新建 `AsyncClient` 避免跨事件循环绑定报错；`trust_env=False` 不读取环境代理，
        需要经代理访问公网端点时须显式调整此处。
        """
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
        }
        content = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            client = httpx.AsyncClient(timeout=self.timeout, trust_env=False)
            resp: httpx.Response | None = None
            handed_off = False
            try:
                try:
                    req = client.build_request("POST", url, headers=headers, content=content)
                except httpx.InvalidURL as e:
                    raise LLMError(f"模型请求地址非法（{self.base_url}）：{e}") from e
                try:
                    resp = await client.send(req, stream=True)
                except httpx.HTTPError as e:
                    last = _Transient(f"连接失败（{self.base_url}）: {type(e).__name__}")
                else:
                    if resp.status_code == 429 or 500 <= resp.status_code < 600:
                        detail = await self._read_error_detail(resp)
                        last = _Transient(f"HTTP {resp.status_code}: {detail}")
                    elif resp.status_code >= 400:
                        detail = await self._read_error_detail(resp)
                        raise LLMError(f"HTTP {resp.status_code}: {detail}")
                    else:
                        conn = _AsyncConn(client, resp)
                        handed_off = True
                        return conn
            finally:
                if not handed_off:
                    if resp is not None:
                        await _AsyncConn(client, resp).aclose()
                    else:
                        await client.aclose()
            if attempt < self.retries:
                delay = self.backoff * (2**attempt)
                logger.warning(
                    "模型请求瞬时失败，%.1fs 后重试（%d/%d，model=%s）：%s",
                    delay,
                    attempt + 1,
                    self.retries,
                    self.model,
                    last,
                )
                await asyncio.sleep(delay)
        raise LLMError(f"重试 {self.retries} 次仍失败：{last}", retryable=True) from last

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """禁用同步路径，避免误用时隐式回退线程池；请使用 `ainvoke` / `astream`。"""
        raise LLMError("同步调用已移除：请使用 ainvoke / astream")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """原生异步非流式调用。"""
        conn = await self._aopen(self._body(messages, stop, stream=False))
        try:
            raw = await conn.aread()
        except httpx.HTTPError as e:
            raise LLMError("读取模型响应失败", retryable=True) from e
        finally:
            await conn.aclose()
        text, calls = self._parse_completion(raw)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=text, tool_calls=calls))]
        )

    def _parse_sse_line(self, line: str) -> _SSEStep | None:
        """解析单行 SSE 数据，返回增量帧与终止状态；非 `data:` 行或空载荷返回 `None`。"""
        line = line.strip()
        if not line.startswith("data:"):
            return None
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            return _SSEStep(chunks=[], done=True, stop_stream=True)
        if not payload:
            return None
        try:
            data = json.loads(payload)
            if not isinstance(data, dict):
                raise LLMError("流式响应结构异常：期望 JSON 对象")
            if data.get("error"):
                raise LLMError(f"模型接口错误：{self._error_detail(data['error'])}")
            choices = data["choices"]
            if choices == []:
                return _SSEStep(chunks=[])
            choice = choices[0]
            reason = choice.get("finish_reason")
            self._check_finish(reason, allow_tool_calls=True)
            # stop 与 tool_calls 均为合法终止，避免不发 [DONE] 的端点被误判为流中断
            done = reason in ("stop", "tool_calls")
            delta = choice.get("delta") or {}
            fragments = delta.get("tool_calls") or []
            if not isinstance(fragments, list):
                raise LLMError("流式 tool_calls 不是数组")
            text = delta.get("content")
            reasoning_text = delta.get("reasoning_content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError("流式响应结构异常") from e
        step = _SSEStep(
            chunks=[],
            done=done,
            reasoning=isinstance(reasoning_text, str) and bool(reasoning_text),
        )
        # 增量 tool_calls 原样透传为 tool_call_chunks，由 LangGraph 合并完整参数
        for frag in fragments:
            if not isinstance(frag, dict):
                raise LLMError("流式 tool_calls 结构异常")
            fn = frag.get("function") or {}
            if not isinstance(fn, dict):
                raise LLMError("流式 tool_calls.function 结构异常")
            name = fn.get("name")
            if name is not None and (not isinstance(name, str) or not name):
                raise LLMError("流式 tool_calls 函数名无效")
            arguments = fn.get("arguments")
            if arguments is not None and not isinstance(arguments, str):
                raise LLMError("流式 tool_calls 参数片段不是文本")
            index = frag.get("index", 0)
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise LLMError("流式 tool_calls index 非负整数")
            call_id = frag.get("id")
            if call_id is not None and not isinstance(call_id, str):
                raise LLMError("流式 tool_calls id 不是文本")
            step.tool_call = True
            step.chunks.append(
                ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": name,
                                "args": arguments or "",
                                "id": call_id,
                                "index": index,
                            }
                        ],
                    )
                )
            )
        if text is None or text == "":
            return step
        if not isinstance(text, str):
            raise LLMError("流式 content 不是文本")
        step.content = bool(text.strip())
        step.chunks.append(ChatGenerationChunk(message=AIMessageChunk(content=text)))
        return step

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """原生异步 SSE 流式输出（`stream: true`），流中断不自动重试。"""
        finished = False
        has_content = False
        has_tool_call = False
        emitted_reasoning_signal = False
        started = _monotonic()
        total_deadline = max(float(self.timeout) * 2.5, 90.0)
        conn = await self._aopen(self._body(messages, stop, stream=True))
        try:
            async with asyncio.timeout(total_deadline):
                async for line in conn.aiter_lines():
                    step = self._parse_sse_line(line)
                    if step is None:
                        continue
                    finished = finished or step.done
                    has_content = has_content or step.content
                    has_tool_call = has_tool_call or step.tool_call
                    if step.reasoning and not has_content and not has_tool_call:
                        if not emitted_reasoning_signal:
                            emitted_reasoning_signal = True
                            yield ChatGenerationChunk(
                                message=AIMessageChunk(
                                    content="", additional_kwargs={"reasoning": True}
                                )
                            )
                        if (_monotonic() - started) > float(self.timeout):
                            raise LLMError(
                                f"模型思考超过 {self.timeout}s 未输出正文或工具调用",
                                retryable=True,
                            )
                    for chunk in step.chunks:
                        if run_manager:
                            await run_manager.on_llm_new_token(_chunk_text(chunk), chunk=chunk)
                        yield chunk
                    if step.stop_stream:
                        break
        except TimeoutError as e:
            raise LLMError(f"模型流式响应总耗时超过 {int(total_deadline)}s", retryable=True) from e
        except httpx.HTTPError as e:
            raise LLMError("模型流式响应中断，未自动重试", retryable=True) from e
        finally:
            await conn.aclose()
        if not finished:
            raise LLMError("模型流式响应缺少结束标记，可能已中断", retryable=True)
        if not has_content and not has_tool_call:
            raise LLMError("模型返回空内容（reasoning_content 不作为答案）")


class StubChat(BaseChatModel):
    """确定性无状态假模型：供离线验证编排流转与单测使用，不得持有累积型实例状态。"""

    model: str = "stub"
    tools_schema: list[JsonDict] | None = None
    tool_choice: str | None = None

    @property
    def _llm_type(self) -> str:
        return "stub"

    def bind_tools(
        self,
        tools: Iterable[ToolInput],
        *,
        tool_choice: str | None = None,
        **kwargs: object,
    ) -> StubChat:
        """Stub 记下工具名与选择策略；结构化输出允许强制工具。"""
        tool_list = list(tools)
        structured = _structured_output_requested(kwargs, tool_list)
        if tool_choice is not None and not (structured and tool_choice == "any"):
            raise LLMError("不支持 tool_choice：工具选择必须由模型自主决定")
        schema = [{"type": "function", "function": {"name": _tool_name(t)}} for t in tool_list]
        return self.model_copy(update={"tools_schema": schema or None, "tool_choice": tool_choice})

    def _scripted_tool_call(self, messages: list[BaseMessage]) -> list[JsonDict]:
        """工具剧本：当前轮未调工具时触发首轮调用，已有 tool 返回时交给 `_answer` 输出自然正文。"""
        if not self.tools_schema:
            return []
        names = [(item.get("function") or {}).get("name") or "" for item in self.tools_schema]
        last_human = next(
            (idx for idx in range(len(messages) - 1, -1, -1) if messages[idx].type == "human"),
            None,
        )
        current_turn = messages[last_human + 1 :] if last_human is not None else messages
        if any(m.type == "tool" for m in current_turn):
            return []
        if last_human is None:
            return []
        question = _text_of(messages[last_human].content)
        name = "rag_search" if "rag_search" in names else names[0]
        return [
            {
                "name": name,
                "args": {"query": question},
                "id": "stub-call-1",
                "type": "tool_call",
            }
        ]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """禁用同步路径；请使用 `ainvoke` / `astream`。"""
        raise LLMError("同步调用已移除：请使用 ainvoke / astream")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """返回确定性工具调用或固定文本响应。"""
        calls = self._scripted_tool_call(messages)
        if calls:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))]
            )
        text, system_text = self._scope(messages)
        content = self._dispatch(text, system_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """按标点分段流式输出，用于端到端验证 SSE 链路。"""
        calls = self._scripted_tool_call(messages)
        if calls:
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": c["name"],
                            "args": json.dumps(c["args"], ensure_ascii=False),
                            "id": c["id"],
                            "index": i,
                        }
                        for i, c in enumerate(calls)
                    ],
                )
            )
            if run_manager:
                await run_manager.on_llm_new_token("", chunk=chunk)
            yield chunk
            return
        text, system_text = self._scope(messages)
        content = self._dispatch(text, system_text)
        for piece in re.split(r"(?<=[，。])", content):
            if not piece:
                continue
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                await run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk

    @staticmethod
    def _scope(messages: list[BaseMessage]) -> tuple[str, str]:
        """返回 (全部文本, 仅 system 段文本)，供任务分派使用。"""
        full = "\n".join(str(m.content) for m in messages)
        system = "\n".join(str(m.content) for m in messages if m.type == "system")
        return full, system

    @classmethod
    def _dispatch(cls, text: str, system_text: str = "") -> str:
        """返回确定性离线答案文本。"""
        del system_text
        return cls._answer(text)

    @staticmethod
    def _answer(text: str) -> str:
        return "（stub 答案）依据 [1] 与 [2]，办理前应完成客户身份识别与材料核验。"


def build_chat_model(channel_id: str | None = None, model: str | None = None) -> BaseChatModel:
    """按渠道和 API 模型名构造客户端；均省略时使用默认配置。"""
    extra_body: object
    if channel_id == "stub":
        if model is not None:
            raise LLMError("stub 不接受 model 参数")
        return StubChat()
    if channel_id is None:
        if model is not None:
            raise LLMError("指定 model 时必须同时指定 channel_id")
        provider = (C.LLM_PROVIDER or "stub").strip().lower()
        if provider == "stub":
            return StubChat()
        provider_field = "LLM_PROVIDER"
        base_field, model_field, key_env = "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"
        base_url, model, api_key = C.LLM_BASE_URL, C.LLM_MODEL, C.LLM_API_KEY
        extra_field = "LLM_EXTRA_BODY"
        try:
            extra_body = json.loads(C.LLM_EXTRA_BODY)
        except ValueError as e:
            raise LLMError(f"{extra_field} 必须是有效的 JSON 对象") from e
    else:
        if channel_id not in C.CHANNEL_CONFIGS:
            raise LLMError(f"未知模型渠道：{channel_id!r}")
        config = C.CHANNEL_CONFIGS[channel_id]
        location = f"CHANNEL_CONFIGS[{channel_id!r}]"
        if model is None or not model.strip():
            raise LLMError(f"渠道 {channel_id!r} 必须指定 model")
        if model not in config["models"]:
            raise LLMError(f"模型 {model!r} 未在 {location}.models 中启用")
        provider = config["provider"].strip().lower()
        provider_field = f"{location}.provider"
        base_field, model_field = f"{location}.base_url", "model"
        key_env = config["api_key_env"]
        base_url = config["base_url"]
        api_key = os.environ.get(key_env, "")
        extra_field = f"{location}.models[{model!r}].extra_body"
        extra_body = config["models"][model].get("extra_body", {})

    if provider != "openai":
        raise LLMError(f"不支持 {provider_field}={provider!r}；真实模型统一使用 openai")
    base_url, model, api_key = base_url.strip().rstrip("/"), model.strip(), api_key.strip()
    missing = [
        key
        for key, value in ((base_field, base_url), (model_field, model), (key_env, api_key))
        if not value
    ]
    if missing:
        raise LLMError(f"模型配置缺少 {', '.join(missing)}（请检查本机 .env 与模型映射）")
    try:
        url = urlsplit(base_url)
    except ValueError as e:
        raise LLMError(f"{base_field} 不是有效的 API 根地址") from e
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise LLMError(f"{base_field} 必须是无凭据、查询参数和片段的 HTTP(S) API 根地址")
    if url.path.endswith("/chat/completions"):
        raise LLMError(f"{base_field} 不应包含 /chat/completions，客户端会自动追加")
    if not isinstance(extra_body, dict):
        raise LLMError(f"{extra_field} 必须是 JSON 对象")
    reserved = {"model", "messages", "stream", "stop", "tools", "tool_choice"} & extra_body.keys()
    if reserved:
        raise LLMError(f"{extra_field} 不得覆盖 {', '.join(sorted(reserved))}")
    if "temperature" in extra_body and extra_body["temperature"] is not None:
        raise LLMError(
            f"{extra_field}.temperature 只允许 null（表示请求体不发送该字段）；"
            "要设置温度请改用 LLM_TEMPERATURE"
        )
    n = extra_body.get("n", 1)
    if isinstance(n, bool) or n != 1:
        raise LLMError(f"{extra_field} 仅支持 n=1，避免流式混合多个候选答案")
    return OpenAICompatibleChat(
        model=model,
        base_url=base_url,
        api_key=SecretStr(api_key),
        temperature=C.LLM_TEMPERATURE,
        timeout=C.LLM_TIMEOUT,
        retries=C.LLM_RETRIES,
        backoff=C.LLM_RETRY_BACKOFF,
        extra_body=dict(extra_body),
    )
