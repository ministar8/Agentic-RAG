"""模型客户端：LangChain 的 ChatModel 抽象 + 两种实现（stub / OpenAI 兼容）。

**为什么 `infra/__init__.py` 是空的**：本模块依赖 `langchain-core`，而同一个包里
还有零框架的 `settings` / `vectorstore`。`retrieval/` 要 import 后者，只要
`infra/__init__.py` 里出现一次 `from .llm import ...`，`import src.infra.vectorstore`
就会把 langchain 拖进检索链，R20 被静默绕过。所以依赖一律显式到模块。

依赖方向是单向的：`agents → infra.llm → infra.settings`，检索链不碰本模块
（`scripts/check_deps.py` 有一条规则专门拦这个）。

为什么不用 langchain-openai：只依赖 langchain-core，不额外引 openai SDK 与
tiktoken；阿里云 / DeepSeek / 小米 MiMo 与其他 OpenAI 兼容端点共用实现。

`stub` 是闸门 2a 用的确定性假模型：把「图是否正确」与「模型是否好用」
两个变量分开，图跑不通时不必怀疑模型返回了怪东西。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field, SecretStr

from src.infra import settings as C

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
    """模型调用失败。宁可停下，也不返回空答案让上层误判成「证据不足」。"""


class _Transient(Exception):
    """可重试的失败：429 / 5xx / 网络错误。

    4xx（密钥错、模型名错、参数非法）与返回结构异常**不在此列**——重试它们
    只是把同一个错误等三倍超时，还会把「配置错」伪装成「服务抖动」。
    """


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
    """一行 SSE 的解析结果：这一行要下发的增量帧 + 它暴露出的状态。

    把状态和帧放在一起，是为了让流式循环只做「取行 → 下发 → 记状态」，
    不必每次重新判断 finish_reason 与空内容。
    """

    chunks: list[ChatGenerationChunk] = field(default_factory=list)
    done: bool = False
    stop_stream: bool = False
    content: bool = False
    tool_call: bool = False


def _payload_messages(messages: list[BaseMessage]) -> list[JsonDict]:
    """LangChain 消息 → OpenAI chat 格式，含 `tool` 角色与 `assistant.tool_calls`。

    `tool` 消息的 `tool_call_id` 是协议硬要求：缺了它 OpenAI 兼容端点会拒绝整条
    请求，且报错信息通常不可读。所以在本地就失败，不带病发请求。
    """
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
    """一次已建立的异步响应：把「客户端 + 响应」捆成一个可关闭的对象。

    httpx 的 `Response` 不能脱离创建它的 `AsyncClient` 单独读，所以两者必须一起持有。
    对外只暴露「读全量 / 逐行迭代 / 关闭」三件事——测试伪造这三件事就够了，
    不必去伪造一个假 `AsyncClient`。
    """

    def __init__(self, client: httpx.AsyncClient, response: httpx.Response) -> None:
        self._client = client
        self._response = response

    async def aread(self) -> bytes:
        """读完全部响应体（非流式路径用）。"""
        return await self._response.aread()

    def aiter_lines(self) -> AsyncIterator[str]:
        """逐行迭代响应体（SSE 路径用）；行尾换行由 httpx 去掉。"""
        return self._response.aiter_lines()

    async def aclose(self) -> None:
        """关闭响应与连接；流式中断、取消、异常都必须走到这一步。"""
        await self._response.aclose()
        await self._client.aclose()


class OpenAICompatibleChat(BaseChatModel):
    """任意 OpenAI 兼容 `/chat/completions` 端点。

    失败分两类：429 / 5xx / 网络错误按 `backoff × 2^n` 重试；4xx 与返回结构异常
    直接抛错——重试一个配置错误只会让报错更晚、更难定位。
    """

    model: str
    base_url: str
    api_key: SecretStr = Field(repr=False, exclude=True)
    temperature: float = 0.0
    timeout: int = 60
    retries: int = 2
    backoff: float = 1.0
    extra_body: JsonDict = Field(default_factory=dict)
    # 绑定的工具 schema（OpenAI `tools` 字段）。由 `bind_tools()` 固化进实例，
    # 不放进请求级 body：同一模型实例的工具集在一轮对话内必须稳定。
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
        """把工具 schema 固化进模型实例，供 `create_agent` 驱动工具循环。

        **普通工具调用不支持 `tool_choice`**：要不要调工具、调几次，必须由模型自己决定。
        LangChain Structured Output 的 schema 工具允许 `tool_choice="any"`，用于路由与
        policy 最终答案；普通 policy 检索工具仍保持自主决策。

        返回同类型实例（`model_copy`）而不是 `bind()` 产生的 RunnableBinding：
        后者在嵌套 graph 里会让 `_generate` 拿不到工具 schema，表现为「模型永远
        不调工具」——一个很难定位的静默失败。
        """
        from langchain_core.utils.function_calling import convert_to_openai_tool

        tool_list = list(tools)
        structured = _structured_output_requested(kwargs, tool_list)
        if tool_choice is not None and not (structured and tool_choice == "any"):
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
            # 显式声明了 temperature：唯一合法值是 null，语义是「不要发这个键」。
            # 部分推理模型对 temperature=0 直接返回 400，而本项目的基线温度恒为 0，
            # 没有这条出口就只能改代码才能接上它们。
            body.pop("temperature", None)
        else:
            body["temperature"] = self.temperature
        if self.tools_schema:
            body["tools"] = self.tools_schema
            if self.tool_choice:
                body["tool_choice"] = self.tool_choice
        if stop:
            body["stop"] = list(stop)
        if stream:
            body["stream"] = True
        return body

    def _error_detail(self, value: object) -> str:
        """错误详情脱敏：密钥替换成 ***，再截断到 300 字。"""
        return str(value).replace(self.api_key.get_secret_value(), "***")[:300]

    def _check_finish(self, reason: str | None, *, allow_tool_calls: bool = False) -> None:
        """finish_reason 只接受 stop / tool_calls；其余视为未完整生成，直接抛错。

        `tool_calls` 是工具循环的正常终止：模型把本轮交给工具，不是截断。
        """
        if reason is None:
            return
        if reason == "stop":
            return
        if reason == "tool_calls" and allow_tool_calls:
            return
        raise LLMError(f"模型未完整生成答案：finish_reason={reason}")

    def _parse_tool_calls(self, raw_calls: object) -> list[JsonDict]:
        """OpenAI `message.tool_calls` → LangChain 形状；参数非法就当场失败。

        容忍「参数不是 JSON」是最糟的选择：工具会收到一个空 dict 然后静默检索
        空字符串，最终表现为「模型不调工具」。宁可抛错。
        """
        calls: list[JsonDict] = []
        for item in cast(Iterable[object], raw_calls or []):
            if not isinstance(item, dict):
                raise LLMError("tool_calls 结构异常：期望对象")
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
            calls.append(
                {"name": name, "args": args, "id": item.get("id") or "", "type": "tool_call"}
            )
        return calls

    def _parse_completion(self, raw: bytes) -> tuple[str, list[JsonDict]]:
        """解析非流式响应体：返回 (文本, tool_calls)。

        非流式（`_agenerate`）与流式收尾（`_parse_sse_line`）之外只有这一处解码，
        结构异常的判定口径因此只有一份。
        """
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

    async def _aopen(self, body: JsonDict) -> _AsyncConn:
        """建立连接，只在**连接阶段**重试。

        流式一旦开始吐字就不再重试——重试会把已经输出过的内容再发一遍。

        为什么每次调用新建 `httpx.AsyncClient`：`AsyncClient` 的连接池绑定在创建它
        的事件循环上，跨 loop 复用会直接 RuntimeError（服务层换 loop、测试里的
        `asyncio.run` 都属于这种情形）。一次模型调用只握手一次，按调用创建换来的是
        「不挑 loop」，这笔账在高并发下并不亏——每个请求只多一次 TLS 握手。

        **注意 `trust_env=False` 关闭了代理**：`HTTP_PROXY` / `NO_PROXY` 都不会被读取。
        本机 TEI 走同样设置是对的，但模型端点是公网地址——需要经代理出网的部署
        必须改这里（或显式传入 httpx 的 `proxy=`），无法靠环境变量解决。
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
            try:
                resp = await client.send(
                    client.build_request("POST", url, headers=headers, content=content),
                    stream=True,
                )
            except httpx.HTTPError as e:
                await client.aclose()
                last = _Transient(f"连接失败（{self.base_url}）: {type(e).__name__}")
            else:
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    detail = self._error_detail((await resp.aread()).decode("utf-8", "replace"))
                    conn = _AsyncConn(client, resp)
                    await conn.aclose()
                    last = _Transient(f"HTTP {resp.status_code}: {detail}")
                elif resp.status_code >= 400:
                    detail = self._error_detail((await resp.aread()).decode("utf-8", "replace"))
                    conn = _AsyncConn(client, resp)
                    await conn.aclose()
                    raise LLMError(f"HTTP {resp.status_code}: {detail}")
                else:
                    return _AsyncConn(client, resp)
            if attempt < self.retries:
                await asyncio.sleep(self.backoff * (2**attempt))
        raise LLMError(f"重试 {self.retries} 次仍失败：{last}") from last

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """同步路径墓碑：立即失败，不含任何传输代码。

        LangChain 把 `_generate` 定为抽象方法，不实现就无法实例化；但本类只有
        `ainvoke` / `astream` 两个出口，同步实现（urllib 传输、`time.sleep` 退避）
        已整体删除。留这个方法是为了让「误走同步」立刻炸在调用点，而不是悄悄
        退回线程池。
        """
        raise LLMError("同步调用已移除：请使用 ainvoke / astream")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """异步非流式调用。

        没有它，基类会把 `_generate` 丢进 `run_in_executor`——在 async 图里等于
        每个请求额外占一个线程跑完整的 HTTP 往返。
        """
        conn = await self._aopen(self._body(messages, stop, stream=False))
        try:
            raw = await conn.aread()
        except httpx.HTTPError as e:
            raise LLMError("读取模型响应失败") from e
        finally:
            await conn.aclose()
        text, calls = self._parse_completion(raw)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=text, tool_calls=calls))]
        )

    def _parse_sse_line(self, line: str) -> _SSEStep | None:
        """解析一行 SSE：返回该行要下发的增量帧与状态；非数据行返回 `None`。

        `_astream` 只做「读行 → 交给这里 → 下发」，所以 token 切分、tool_call
        片段拼装、finish_reason 判定只有一份实现，非流式与流式**不可能**出现分叉。
        """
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
            # `tool_calls` 与 `stop` 都是完整终止：前者把本轮交给工具，不是截断。
            # 这里若只认 `stop`，不发 `[DONE]` 的端点会在工具循环里被误判成流中断
            # （`_astream` 末尾会因 `finished=False` 抛错），而两种终止的语义在
            # `_check_finish` 里早就合并了——判据必须与它一致。
            done = reason in ("stop", "tool_calls")
            delta = choice.get("delta") or {}
            fragments = delta.get("tool_calls") or []
            if not isinstance(fragments, list):
                raise LLMError("流式 tool_calls 不是数组")
            text = delta.get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError("流式响应结构异常") from e
        step = _SSEStep(chunks=[], done=done)
        # 工具调用以增量片段到达（index 对齐、arguments 逐字符拼接），
        # 必须原样透成 tool_call_chunks，由 LangGraph 的合并逻辑拼完整。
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
        """SSE 流式输出（OpenAI 兼容 `stream: true`）。

        必须自己实现而不用基类默认：基类的默认 `_astream` 是
        `run_in_executor(None, next, iterator, done)`——**每个 token 切一次线程**，
        同步传输层删掉之后也就没有可包装的迭代器了。
        """
        finished = False
        has_content = False
        has_tool_call = False
        conn = await self._aopen(self._body(messages, stop, stream=True))
        try:
            async for line in conn.aiter_lines():
                step = self._parse_sse_line(line)
                if step is None:
                    continue
                finished = finished or step.done
                has_content = has_content or step.content
                has_tool_call = has_tool_call or step.tool_call
                for chunk in step.chunks:
                    if run_manager:
                        await run_manager.on_llm_new_token(_chunk_text(chunk), chunk=chunk)
                    yield chunk
                if step.stop_stream:
                    break
        except httpx.HTTPError as e:
            raise LLMError("模型流式响应中断，未自动重试") from e
        finally:
            await conn.aclose()
        if not finished:
            raise LLMError("模型流式响应缺少结束标记，可能已中断")
        if not has_content and not has_tool_call:
            raise LLMError("模型返回空内容（reasoning_content 不作为答案）")


_ORIG_RE = re.compile(r"原始问题：(.+)")


class StubChat(BaseChatModel):
    """确定性假模型：按提示词里的任务标记返回固定文本。

    只用于验证状态流转与 trace，**不验证改写与答案质量**——那是真模型的事。

    **刻意无状态**：`get_chat_model` 带 `@cache`，同一实例会被所有请求与线程
    复用，任何累积型字段都会无界增长（曾有个只写不读的 calls 列表，每次
    invoke +1，stub 又是默认 provider，长跑服务必然泄漏）。调用序列的断言
    请改用图产出的 trace，那里本来就按轮记录了每个节点。
    """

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
        """Stub 的工具剧本：有工具且还没调过，就先调一次检索。

        **只在绑了工具时生效**（`tools_schema` 非空）；不绑工具的调用（路由判定）
        行为不变，存量测试不受影响。
        """
        if not self.tools_schema:
            return []
        names = [(item.get("function") or {}).get("name") or "" for item in self.tools_schema]
        if any(m.type == "tool" for m in messages):
            if "AnswerDraft" in names:
                return [
                    {
                        "name": "AnswerDraft",
                        "args": {
                            "claims": [
                                {
                                    "text": "（stub 答案）办理前应完成客户身份识别与材料核验。",
                                    "evidence_ranks": [1],
                                }
                            ]
                        },
                        "id": "stub-answer-1",
                        "type": "tool_call",
                    }
                ]
            return []
        human = [m for m in messages if m.type == "human"]
        if not human:
            return []
        question = _text_of(human[-1].content)
        name = "rag_search" if "rag_search" in names else names[0]
        args: JsonDict = {"query": question}
        if name == "RouteResult":
            args = {"intent": "policy_qa", "reason": "stub 恒判业务问题"}
        elif name == "AnswerDraft":
            args = {"claims": [{"text": question, "evidence_ranks": []}]}
        return [
            {
                "name": name,
                "args": args,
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
        """同步路径墓碑：假模型也只有 `ainvoke` / `astream` 两个出口。"""
        raise LLMError("同步调用已移除：请使用 ainvoke / astream")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """假模型没有 IO：直接拼出结果，不留下同步实现可包装。"""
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
        """假模型也支持流式：按标点切几段吐出去，让 SSE 链路能端到端验证。"""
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
        """按提示词里的稳定标记分派到三个任务的固定输出。

        **任务标记只在 system 段认**：证据正文与用户问题都在 user 段，早期实现
        拿全文做子串匹配，用户问题里出现「证据评判器」就会被误判成判据任务、
        返回「充分」而不是答案。没有 system 消息时（测试直接传字符串或单条
        HumanMessage）退回全文，保持旧行为兼容——生产提示词始终有 system 段。

        「证据评判器」恒判**充分**，所以 stub 下 `assess_mode="llm"` 不会走 expand
        分支——stub 的职责只是验证状态流转，不是验证判据质量。扩覆盖路径由
        `tests/test_assess_llm.py` 里的假模型覆盖（那里能注入「不足」）。
        """
        scope = system_text if system_text.strip() else text
        if "意图路由节点" in scope:
            return cls._route()
        if "任务：改写查询" in scope:
            return cls._rewrite(text)
        if "证据评判器" in scope:
            return cls._assess()
        return cls._answer(text)

    @staticmethod
    def _rewrite(text: str) -> str:
        # 必须产出与原文不同的查询，否则会被防重复改写规则判为放弃
        m = _ORIG_RE.search(text)
        return f"{m.group(1).strip()} 操作规程" if m else "基本存款账户 开立 材料"

    @staticmethod
    def _route() -> str:
        """路由任务的固定输出：stub 恒判业务问题（离线可跑，且方向安全）。"""
        return '{"intent": "policy_qa", "reason": "stub 恒判业务问题"}'

    @staticmethod
    def _answer(text: str) -> str:
        return "（stub 答案）依据 [1] 与 [2]，办理前应完成客户身份识别与材料核验。"

    @staticmethod
    def _assess() -> str:
        # 与 prompts/assess.md 的输出契约一致：三行，首行判充分性
        return "充分\n缺少：无\n理由：stub 恒判充分（只验证状态流转）"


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
    if extra_body.get("n", 1) != 1:
        raise LLMError(f"{extra_field} 仅支持 n=1，避免流式混合多个候选答案")
    return OpenAICompatibleChat(
        model=model,
        base_url=base_url,
        api_key=SecretStr(api_key),
        temperature=C.LLM_TEMPERATURE,
        timeout=C.LLM_TIMEOUT,
        retries=C.LLM_RETRIES,
        backoff=C.LLM_RETRY_BACKOFF,
        extra_body=extra_body,
    )


@cache
def get_chat_model(channel_id: str | None = None, model: str | None = None) -> BaseChatModel:
    """按渠道和模型名组合复用客户端，跨渠道的同名模型不共用实例。"""
    return build_chat_model(channel_id, model)
