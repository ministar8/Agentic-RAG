"""模型客户端：LangChain 的 ChatModel 抽象 + 两种实现（stub / OpenAI 兼容）。

**为什么 `infra/__init__.py` 是空的**：本模块依赖 `langchain-core`，而同一个包里
还有零框架的 `settings` / `vectorstore`。`retrieval/` 要 import 后者，只要
`infra/__init__.py` 里出现一次 `from .llm import ...`，`import src.infra.vectorstore`
就会把 langchain 拖进检索链，R20 被静默绕过。所以依赖一律显式到模块。

依赖方向是单向的：`workflow → infra.llm → infra.settings`，检索链不碰本模块
（`scripts/check_deps.py` 有一条规则专门拦这个）。

为什么不用 langchain-openai：只依赖 langchain-core，不额外引 openai SDK 与
tiktoken；阿里云 / DeepSeek / 小米 MiMo 与其他 OpenAI 兼容端点共用实现。

`stub` 是闸门 2a 用的确定性假模型：把「图是否正确」与「模型是否好用」
两个变量分开，图跑不通时不必怀疑模型返回了怪东西。
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from functools import cache
from typing import IO
from urllib.parse import urlsplit

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, SecretStr

from src.infra import settings as C


class LLMError(RuntimeError):
    """模型调用失败。宁可停下，也不返回空答案让上层误判成「证据不足」。"""


class _Transient(Exception):
    """可重试的失败：429 / 5xx / 网络错误。

    4xx（密钥错、模型名错、参数非法）与返回结构异常**不在此列**——重试它们
    只是把同一个错误等三倍超时，还会把「配置错」伪装成「服务抖动」。
    """


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """禁用重定向：API 根地址被 302 到别处时宁可失败，也不把密钥发过去。"""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """一律不跟随重定向。"""
        return None


_ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def _payload_messages(messages: list[BaseMessage]) -> list[dict]:
    """LangChain 消息 → OpenAI chat 格式。只支持 system / human / ai。"""
    out = []
    for m in messages:
        role = _ROLE.get(m.type)
        if role is None:
            raise LLMError(f"不支持的消息类型 {m.type!r}（只支持 system/human/ai）")
        out.append({"role": role, "content": m.content})
    return out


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
    extra_body: dict = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "openai-compatible"

    def _body(self, messages: list[BaseMessage], stop: list[str] | None, *, stream: bool) -> dict:
        body: dict = {
            **self.extra_body,
            "model": self.model,
            "messages": _payload_messages(messages),
            "temperature": self.temperature,
        }
        if stop:
            body["stop"] = list(stop)
        if stream:
            body["stream"] = True
        return body

    def _error_detail(self, value: object) -> str:
        """错误详情脱敏：密钥替换成 ***，再截断到 300 字。"""
        return str(value).replace(self.api_key.get_secret_value(), "***")[:300]

    def _check_finish(self, reason: str | None) -> None:
        """finish_reason 非 stop 即视为未完整生成，直接抛错。"""
        if reason is not None and reason != "stop":
            raise LLMError(f"模型未完整生成答案：finish_reason={reason}")

    def _open(self, body: dict) -> http.client.HTTPResponse:
        """建立连接，只在**连接阶段**重试。

        流式一旦开始吐字就不能重试——重试会把已经输出过的内容再发一遍。
        所以重试逻辑收在"开连接"这一步，`_stream` 拿到响应后不再重试。
        """
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            },
            method="POST",
        )
        opener = urllib.request.build_opener(_NoRedirect())
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return opener.open(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                detail = self._error_detail(e.read().decode("utf-8", "replace"))
                if e.code == 429 or 500 <= e.code < 600:
                    last = _Transient(f"HTTP {e.code}: {detail}")
                else:
                    raise LLMError(f"HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = _Transient(f"连接失败（{self.base_url}）: {getattr(e, 'reason', e)}")
            if attempt < self.retries:
                time.sleep(self.backoff * (2**attempt))
        raise LLMError(f"重试 {self.retries} 次仍失败：{last}") from last

    def _call(self, body: dict) -> str:
        try:
            with self._open(body) as resp:
                raw = resp.read()
        except (OSError, http.client.HTTPException) as e:
            raise LLMError("读取模型响应失败") from e
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise LLMError("返回结构异常：期望 JSON 对象")
            if data.get("error"):
                raise LLMError(f"模型接口错误：{self._error_detail(data['error'])}")
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if choice.get("finish_reason") is None:
                raise LLMError("非流式响应缺少结束原因")
            self._check_finish(choice["finish_reason"])
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError("返回结构异常：缺少有效的 choices/message/content") from e
        if not isinstance(text, str) or not text.strip():
            raise LLMError("模型返回空内容（reasoning_content 不作为答案）")
        return text.strip()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        text = self._call(self._body(messages, stop, stream=False))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> Iterator[ChatGenerationChunk]:
        """SSE 流式输出（OpenAI 兼容 `stream: true`）。

        有了它，LangGraph 的 `stream_mode="messages"` 就能从节点里的 `invoke()`
        直接捕获 token——节点代码不用改成 `.stream()`，流式纯粹是传输层的事。
        """
        finished = False
        has_content = False
        try:
            with self._open(self._body(messages, stop, stream=True)) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        finished = True
                        break
                    if not payload:
                        continue
                    try:
                        data = json.loads(payload)
                        if not isinstance(data, dict):
                            raise LLMError("流式响应结构异常：期望 JSON 对象")
                        if data.get("error"):
                            raise LLMError(f"模型接口错误：{self._error_detail(data['error'])}")
                        choices = data["choices"]
                        if choices == []:
                            continue
                        choice = choices[0]
                        self._check_finish(choice.get("finish_reason"))
                        finished = finished or choice.get("finish_reason") == "stop"
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                        raise LLMError("流式响应结构异常") from e
                    if text is None or text == "":
                        continue
                    if not isinstance(text, str):
                        raise LLMError("流式 content 不是文本")
                    has_content = has_content or bool(text.strip())
                    chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
                    if run_manager:
                        run_manager.on_llm_new_token(text, chunk=chunk)
                    yield chunk
        except (OSError, http.client.HTTPException) as e:
            raise LLMError("模型流式响应中断，未自动重试") from e
        if not finished:
            raise LLMError("模型流式响应缺少结束标记，可能已中断")
        if not has_content:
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

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        text, system_text = self._scope(messages)
        content = self._dispatch(text, system_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> Iterator[ChatGenerationChunk]:
        """假模型也支持流式：按标点切几段吐出去，让 SSE 链路能端到端验证。"""
        text, system_text = self._scope(messages)
        content = self._dispatch(text, system_text)
        for piece in re.split(r"(?<=[，。])", content):
            if not piece:
                continue
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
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
    reserved = {"model", "messages", "temperature", "stream", "stop"} & extra_body.keys()
    if reserved:
        raise LLMError(f"{extra_field} 不得覆盖 {', '.join(sorted(reserved))}")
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
