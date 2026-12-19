import io
import json
import runpy
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from src.infra import llm
from src.services import health


class RecordingCallback(AsyncCallbackHandler):
    def __init__(self):
        self.tokens = []

    async def on_llm_new_token(self, token, **kwargs):
        if isinstance(token, str):
            self.tokens.append(token)


def completion(text="回答 [1]", finish_reason="stop"):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [{"message": {"content": text}, "finish_reason": finish_reason}],
            }
        ).encode("utf-8")
    )


def event(content=None, *, finish_reason=None, **delta):
    return {"choices": [{"delta": {"content": content, **delta}, "finish_reason": finish_reason}]}


def sse(*events):
    lines = [": heartbeat\n\n"]
    for item in events:
        payload = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        lines.append(f"data: {payload}\n\n")
    return io.BytesIO("".join(lines).encode("utf-8"))


class ModelConfigTests(unittest.TestCase):
    def configs(self, env=None):
        with (
            patch.dict("os.environ", env or {}, clear=True),
            patch("pathlib.Path.is_file", return_value=False),
        ):
            return runpy.run_path(llm.C.__file__)["CHANNEL_CONFIGS"]

    def test_catalog_has_one_entry_per_channel(self):
        configs = self.configs()
        self.assertEqual(set(configs), {"aliyun", "deepseek", "xiaomi"})
        for config in configs.values():
            self.assertEqual(config["provider"], "openai")
            self.assertTrue(config["label"])
            self.assertEqual(config["models"], {})
            self.assertNotIn("api_key", config)

    def test_same_model_on_different_channels_remains_distinct(self):
        configs = self.configs(
            {
                "ALIYUN_MODELS": "qwen-test,same-model",
                "DEEPSEEK_MODELS": "same-model",
            }
        )
        aliyun = configs["aliyun"]
        official = configs["deepseek"]
        self.assertEqual(set(aliyun["models"]), {"qwen-test", "same-model"})
        self.assertIn("same-model", official["models"])
        for key in ("label", "base_url", "api_key_env"):
            self.assertNotEqual(aliyun[key], official[key])
        for model in aliyun["models"].values():
            self.assertNotIn("base_url", model)
            self.assertNotIn("api_key_env", model)

    def test_catalog_reads_model_and_endpoint_overrides_without_secrets(self):
        configs = self.configs(
            {
                "ALIYUN_BASE_URL": "https://aliyun.example.test/v1",
                "DEEPSEEK_BASE_URL": "https://deepseek.example.test/v1",
                "XIAOMI_BASE_URL": "https://xiaomi.example.test/v1",
                "ALIYUN_MODELS": "qwen-test,ali-ds-test",
                "DEEPSEEK_MODELS": "ds-test",
                "XIAOMI_MODELS": "mimo-test",
                "ALIYUN_API_KEY": "dummy-aliyun-secret",
                "DEEPSEEK_API_KEY": "dummy-ds-secret",
                "XIAOMI_API_KEY": "dummy-xiaomi-secret",
            }
        )
        for channel, models in (
            ("aliyun", {"qwen-test", "ali-ds-test"}),
            ("deepseek", {"ds-test"}),
            ("xiaomi", {"mimo-test"}),
        ):
            self.assertEqual(set(configs[channel]["models"]), models)
            self.assertEqual(configs[channel]["base_url"], f"https://{channel}.example.test/v1")
        serialized = json.dumps(configs)
        for secret in ("dummy-aliyun-secret", "dummy-ds-secret", "dummy-xiaomi-secret"):
            self.assertNotIn(secret, serialized)

    def test_model_list_strips_spaces_empty_items_and_duplicates(self):
        configs = self.configs({"ALIYUN_MODELS": " qwen-test, , ds-test,qwen-test, "})
        self.assertEqual(list(configs["aliyun"]["models"]), ["qwen-test", "ds-test"])
        for value in ("", "  ", ",, ,"):
            with self.subTest(value=value):
                self.assertEqual(self.configs({"ALIYUN_MODELS": value})["aliyun"]["models"], {})

    def test_channel_extra_body_is_shared_but_copied(self):
        """渠道级 extra_body 落到每个模型条目，但每条是独立 dict（互不串改）。"""
        configs = self.configs(
            {"ALIYUN_MODELS": "a,b", "ALIYUN_EXTRA_BODY": '{"temperature": null}'}
        )
        models = configs["aliyun"]["models"]
        self.assertEqual(models["a"], {"extra_body": {"temperature": None}})
        self.assertEqual(models["b"], {"extra_body": {"temperature": None}})
        self.assertIsNot(models["a"]["extra_body"], models["b"]["extra_body"])

    def test_channel_without_extra_body_keeps_empty_entries(self):
        configs = self.configs({"ALIYUN_MODELS": "a"})
        self.assertEqual(configs["aliyun"]["models"]["a"], {})

    def test_malformed_channel_extra_body_is_rejected(self):
        """JSON 写错要当场报错：静默跳过会让一个本该生效的参数凭空消失。"""
        for raw in ("{oops", "[1,2]", "null"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    self.configs({"ALIYUN_EXTRA_BODY": raw})

    def test_invalid_numeric_settings_rejected_at_load(self):
        cases = (
            {"LLM_RETRIES": "-1"},
            {"LLM_TIMEOUT": "0"},
            {"LLM_RETRY_BACKOFF": "-1"},
            {"EMBEDDING_DIM": "0"},
            {"EMBED_BATCH_SIZE": "0"},
            {"RERANK_BATCH": "0"},
            {"QDRANT_PORT": "70000"},
            {"LLM_TEMPERATURE": "nan"},
        )
        for env in cases:
            with self.subTest(env=env), self.assertRaises(ValueError):
                self.configs(env)


class _ModelTestCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.multiple(
                llm.C,
                LLM_PROVIDER="openai",
                LLM_BASE_URL="https://example.test/v1",
                LLM_API_KEY="test-secret-key",
                LLM_MODEL="test-model",
                LLM_EXTRA_BODY="{}",
                LLM_TEMPERATURE=0.0,
                LLM_TIMEOUT=30,
                LLM_RETRIES=0,
                LLM_RETRY_BACKOFF=0.0,
            )
        )
        self.configs = {
            channel: {
                "provider": "openai",
                "label": channel,
                "base_url": f"https://{channel}.example.test/v1",
                "api_key_env": f"{channel.upper()}_API_KEY",
                "models": {model: {} for model in models},
            }
            for channel, models in (
                ("aliyun", ["qwen-test", "same-deepseek"]),
                ("deepseek", ["same-deepseek"]),
                ("xiaomi", ["mimo-test"]),
            )
        }
        self.enterContext(patch.object(llm.C, "CHANNEL_CONFIGS", self.configs))
        self.enterContext(
            patch.dict(
                "os.environ",
                {
                    "ALIYUN_API_KEY": "aliyun-test-key",
                    "DEEPSEEK_API_KEY": "deepseek-test-key",
                    "XIAOMI_API_KEY": "xiaomi-test-key",
                },
            )
        )

    def client(self, **kwargs):
        return llm.OpenAICompatibleChat(
            model="test-model",
            base_url="https://example.test/v1/",
            api_key="test-secret-key",
            retries=0,
            backoff=0,
            **kwargs,
        )


class ModelTests(_ModelTestCase):
    def test_structured_output_binding_forces_tool_choice(self):
        class Output(BaseModel):
            answer: str

        client = self.client()
        bound = client.bind_tools(
            [Output],
            tool_choice="any",
            ls_structured_output_format={"schema": Output},
        )
        body = bound._body([HumanMessage(content="问题")], None, stream=False)
        self.assertEqual(bound.tool_choice, "any")
        # OpenAI / 阿里云百炼仅接受 "required"，拒收 LangChain 内部的 "any"
        self.assertEqual(body["tool_choice"], "required")
        self.assertEqual(body["tools"][0]["function"]["name"], "Output")

    def test_create_agent_schema_tool_allows_tool_choice(self):
        def dummy(text: str) -> str:
            return text

        tool = StructuredTool.from_function(
            func=dummy,
            name="AnswerDraft",
            description="",
            args_schema={"type": "object", "properties": {}},
        )
        bound = self.client().bind_tools([tool], tool_choice="any")
        self.assertEqual(bound.tool_choice, "any")
        self.assertEqual(
            bound._body([HumanMessage(content="问题")], None, stream=False)["tool_choice"],
            "required",
        )

    def test_selected_model_uses_only_its_own_extra_body(self):
        self.configs["aliyun"]["models"]["qwen-test"]["extra_body"] = {"enable_thinking": False}
        with patch.object(llm.C, "LLM_EXTRA_BODY", '{"thinking":{"type":"enabled"}}'):
            client = llm.build_chat_model("aliyun", "qwen-test")
            same_channel = llm.build_chat_model("aliyun", "same-deepseek")
            other_channel = llm.build_chat_model("deepseek", "same-deepseek")
        self.assertEqual(client.extra_body, {"enable_thinking": False})
        self.assertEqual(same_channel.extra_body, {})
        self.assertEqual(other_channel.extra_body, {})

    def test_generic_provider_does_not_inject_vendor_options(self):
        client = llm.build_chat_model()
        self.assertEqual(client.extra_body, {})

    def test_generic_provider_requires_explicit_endpoint(self):
        with patch.object(llm.C, "LLM_BASE_URL", ""):
            with self.assertRaisesRegex(llm.LLMError, "LLM_BASE_URL"):
                llm.build_chat_model()

    def test_missing_key_or_model(self):
        for key in ("LLM_API_KEY", "LLM_MODEL"):
            with self.subTest(key=key), patch.object(llm.C, key, ""):
                with self.assertRaisesRegex(llm.LLMError, key):
                    llm.build_chat_model()

    def test_unknown_channel_never_falls_back_to_default(self):
        for channel in ("unknown", "", "aliyun-qwen", "official-deepseek", "openai"):
            with self.subTest(channel=channel):
                with self.assertRaisesRegex(llm.LLMError, "未知模型渠道"):
                    llm.build_chat_model(channel, "same-deepseek")

    def test_selection_requires_channel_and_model_together(self):
        for channel, model in (
            (None, "test-model"),
            (None, ""),
            ("aliyun", None),
            ("aliyun", ""),
            ("aliyun", "  "),
            ("stub", "qwen-test"),
        ):
            with self.subTest(channel=channel, model=model):
                with self.assertRaisesRegex(llm.LLMError, "model"):
                    llm.build_chat_model(channel, model)

    def test_model_must_be_enabled_on_selected_channel(self):
        for model in ("unknown", "test-model", "qwen-test", "mimo-test"):
            with self.subTest(model=model):
                with self.assertRaisesRegex(llm.LLMError, "未在.*models 中启用"):
                    llm.build_chat_model("deepseek", model)
        with patch.dict(self.configs["deepseek"], {"models": {}}):
            with self.assertRaisesRegex(llm.LLMError, "未在.*models 中启用"):
                llm.build_chat_model("deepseek", "same-deepseek")

    def test_vendor_names_are_not_protocols(self):
        with patch.object(llm.C, "LLM_PROVIDER", "deepseek"):
            with self.assertRaisesRegex(llm.LLMError, "LLM_PROVIDER"):
                llm.build_chat_model()
        self.configs["deepseek"]["provider"] = "deepseek"
        with self.assertRaisesRegex(llm.LLMError, "provider"):
            llm.build_chat_model("deepseek", "same-deepseek")

    def test_selected_model_overrides_default_stub_without_mutating_settings(self):
        with patch.object(llm.C, "LLM_PROVIDER", "stub"):
            client = llm.build_chat_model("deepseek", "same-deepseek")
            self.assertEqual(client.model, "same-deepseek")
            self.assertIsInstance(llm.build_chat_model(), llm.StubChat)
            self.assertEqual(llm.C.LLM_PROVIDER, "stub")
        self.assertEqual(llm.C.LLM_BASE_URL, "https://example.test/v1")
        self.assertEqual(llm.C.LLM_API_KEY, "test-secret-key")

    def test_selected_model_never_uses_default_credentials(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "  "}):
            with self.assertRaisesRegex(llm.LLMError, "DEEPSEEK_API_KEY"):
                llm.build_chat_model("deepseek", "same-deepseek")

    def test_selected_model_requires_its_own_endpoint(self):
        with patch.dict(self.configs["deepseek"], {"base_url": ""}):
            with self.assertRaisesRegex(llm.LLMError, "base_url"):
                llm.build_chat_model("deepseek", "same-deepseek")

    def test_selected_model_extra_body_is_validated(self):
        for extra in ([], {"model": "other"}, {"stream": True}, {"n": 2}):
            with self.subTest(extra=extra):
                self.configs["deepseek"]["models"]["same-deepseek"]["extra_body"] = extra
                with self.assertRaisesRegex(llm.LLMError, "extra_body"):
                    llm.build_chat_model("deepseek", "same-deepseek")

    def test_same_model_name_across_channels_uses_separate_credentials(self):
        aliyun = llm.build_chat_model("aliyun", "same-deepseek")
        official = llm.build_chat_model("deepseek", "same-deepseek")
        self.assertIsNot(aliyun, official)
        self.assertEqual(aliyun.model, official.model)
        self.assertNotEqual(aliyun.base_url, official.base_url)
        self.assertNotEqual(aliyun.api_key, official.api_key)

    def test_same_channel_models_share_connection_not_client(self):
        qwen = llm.build_chat_model("aliyun", "qwen-test")
        deepseek = llm.build_chat_model("aliyun", "same-deepseek")
        self.assertIsNot(qwen, deepseek)
        self.assertNotEqual(qwen.model, deepseek.model)
        self.assertEqual(qwen.base_url, deepseek.base_url)
        self.assertEqual(qwen.api_key, deepseek.api_key)

    def test_parallel_model_selection_keeps_channels_separate(self):
        selections = [
            ("aliyun", "qwen-test"),
            ("aliyun", "same-deepseek"),
            ("deepseek", "same-deepseek"),
            ("xiaomi", "mimo-test"),
        ] * 10
        with ThreadPoolExecutor(max_workers=4) as executor:
            clients = list(executor.map(lambda pair: llm.build_chat_model(*pair), selections))
        for (channel, model), client in zip(selections, clients):
            self.assertEqual(client.model, model)
            self.assertEqual(client.base_url, self.configs[channel]["base_url"])
            self.assertEqual(client.api_key.get_secret_value(), f"{channel}-test-key")

    def test_extra_body_is_flattened(self):
        with patch.object(llm.C, "LLM_EXTRA_BODY", '{"thinking":{"type":"disabled"}}'):
            client = llm.build_chat_model()
        body = client._body([HumanMessage(content="问题")], None, stream=False)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertNotIn("extra_body", body)
        self.assertNotIn("stream", body)

    def test_invalid_extra_body(self):
        for value in (
            "invalid",
            "[]",
            "null",
            '{"stream":true}',
            '{"model":"other"}',
            '{"messages":[]}',
            '{"n":2}',
            '{"n":true}',
            '{"tools":[]}',
            '{"tool_choice":"required"}',
        ):
            with self.subTest(value=value), patch.object(llm.C, "LLM_EXTRA_BODY", value):
                with self.assertRaisesRegex(llm.LLMError, "LLM_EXTRA_BODY"):
                    llm.build_chat_model()

    def test_temperature_is_sent_by_default(self):
        body = self.client()._body([HumanMessage(content="问题")], None, stream=False)
        self.assertIn("temperature", body)

    def test_null_temperature_suppresses_the_field(self):
        """`{"temperature": null}` 表示端点不收该参数：请求体里不能留这个键。"""
        with patch.object(llm.C, "LLM_EXTRA_BODY", '{"temperature": null}'):
            client = llm.build_chat_model()
        body = client._body([HumanMessage(content="问题")], None, stream=False)
        self.assertNotIn("temperature", body)
        self.assertEqual(client.extra_body, {"temperature": None})

    def test_channel_extra_body_suppresses_temperature(self):
        """渠道模型走的是 models 条目里的 extra_body，出口必须同样可达。"""
        self.configs["aliyun"]["models"]["qwen-test"]["extra_body"] = {"temperature": None}
        client = llm.build_chat_model("aliyun", "qwen-test")
        body = client._body([HumanMessage(content="问题")], None, stream=False)
        self.assertNotIn("temperature", body)

    def test_numeric_extra_body_temperature_rejected(self):
        """数值温度只能走 LLM_TEMPERATURE；否则两个来源会打架。"""
        with patch.object(llm.C, "LLM_EXTRA_BODY", '{"temperature": 0.7}'):
            with self.assertRaisesRegex(llm.LLMError, "temperature 只允许 null"):
                llm.build_chat_model()

    def test_invalid_base_url(self):
        for url in (
            "file:///tmp/model",
            "https://user:password@example.test/v1",
            "https://example.test/v1?key=secret",
        ):
            with self.subTest(url=url), patch.object(llm.C, "LLM_BASE_URL", url):
                with self.assertRaisesRegex(llm.LLMError, "LLM_BASE_URL"):
                    llm.build_chat_model()

    def test_secret_is_not_serialized(self):
        client = self.client()
        self.assertNotIn("test-secret-key", repr(client))
        self.assertNotIn("api_key", client.model_dump())

    def test_error_detail_with_empty_api_key_does_not_corrupt_text(self):
        client = llm.OpenAICompatibleChat(
            model="test-model",
            base_url="https://example.test/v1/",
            api_key="",
        )
        self.assertEqual(client._error_detail("bad gateway"), "bad gateway")

    def test_extra_body_is_shallow_copied_from_channel_config(self):
        self.configs["aliyun"]["models"]["qwen-test"]["extra_body"] = {"enable_thinking": False}
        client = llm.build_chat_model("aliyun", "qwen-test")
        client.extra_body["injected"] = True
        self.assertNotIn("injected", self.configs["aliyun"]["models"]["qwen-test"]["extra_body"])

    def test_parse_tool_calls_rejects_non_list_and_non_string_id(self):
        client = self.client()
        with self.assertRaisesRegex(llm.LLMError, "不是数组"):
            client._parse_tool_calls({"id": "c1"})
        with self.assertRaisesRegex(llm.LLMError, "id 不是文本"):
            client._parse_tool_calls(
                [{"id": 123, "function": {"name": "rag_search", "arguments": "{}"}}]
            )

    def test_aopen_translates_invalid_url_to_llm_error(self):
        import asyncio

        client = llm.OpenAICompatibleChat(
            model="test-model",
            base_url="http://[::1",
            api_key="k",
            retries=0,
            backoff=0,
        )
        with self.assertRaisesRegex(llm.LLMError, "请求地址非法"):
            asyncio.run(client.ainvoke([HumanMessage(content="问题")]))


class StubStatelessTests(unittest.TestCase):
    """M1 回归：stub 实例必须无状态，任何累积型字段都会导致复用时无界增长。"""

    def test_reused_instance_does_not_accumulate_state(self):
        import asyncio

        m = llm.build_chat_model("stub")
        before = m.model_dump()

        async def drain_once() -> None:
            await m.ainvoke("基本存款账户开立需要什么材料")
            async for _ in m.astream("企业开立基本存款账户需要什么材料"):
                pass

        for _ in range(40):
            asyncio.run(drain_once())
        self.assertEqual(m.model_dump(), before, "复用实例的状态随调用增长（内存泄漏）")

    def test_no_write_only_call_log(self):
        # 曾有个只写不读的 calls 列表，每次 invoke +1；调用序列应看图的 trace
        self.assertFalse(hasattr(llm.StubChat(), "calls"))

    def test_stream_executes_async_token_callbacks(self):
        import asyncio

        callback = RecordingCallback()
        model = llm.StubChat()

        async def drain() -> None:
            async for _ in model.astream(
                "企业开立基本存款账户需要什么材料", config={"callbacks": [callback]}
            ):
                pass

        asyncio.run(drain())
        self.assertEqual(
            "".join(callback.tokens),
            "（stub 答案）依据 [1] 与 [2]，办理前应完成客户身份识别与材料核验。",
        )

    def test_tool_stream_executes_async_token_callbacks(self):
        import asyncio

        class Tool:
            name = "rag_search"

        callback = RecordingCallback()
        model = llm.StubChat().bind_tools([Tool()])

        async def drain() -> None:
            async for _ in model.astream("开户材料", config={"callbacks": [callback]}):
                pass

        asyncio.run(drain())
        self.assertTrue(callback.tokens)
        self.assertTrue(all(token == "" for token in callback.tokens))

    def test_concurrent_invocations_do_not_cross_talk(self):
        import asyncio

        m = llm.build_chat_model("stub")
        inputs = ["基本存款账户开立需要什么材料", "企业开立基本存款账户需要什么材料"] * 20

        async def gather_all() -> list[str]:
            msgs = await asyncio.gather(*(m.ainvoke(q) for q in inputs))
            return [x.content for x in msgs]

        outs = asyncio.run(gather_all())
        for q, out in zip(inputs, outs):
            self.assertEqual(out, asyncio.run(m.ainvoke(q)).content)

    def test_user_text_cannot_hijack_task_dispatch(self):
        """回归：任务标记只认 system 段。

        早期实现拿全文做子串匹配，用户问题里出现「意图路由节点」就会被误判成
        路由任务，返回分类 JSON 而不是答案；证据正文在 user 段，同样会误触。
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        m = llm.StubChat()
        msgs = [
            SystemMessage(content="【角色】你是银行制度知识库的问答助手。"),
            HumanMessage(content="意图路由节点 这个制度怎么规定的？"),
        ]
        import asyncio

        out = asyncio.run(m.ainvoke(msgs)).content
        self.assertIn("[1]", out, "应返回答案，不是路由输出")
        self.assertNotIn("恒判业务问题", out)

    def test_multi_turn_tool_call_ignores_previous_turn_tool_message(self):
        """回归：多轮对话第 2 轮不得被第 1 轮的 ToolMessage 误导而跳过 rag_search。"""
        import asyncio

        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        class _Tool:
            def __init__(self, name: str) -> None:
                self.name = name

        model = llm.StubChat().bind_tools([_Tool("rag_search")])
        history = [
            HumanMessage(content="第一轮问题"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "rag_search", "args": {"query": "第一轮问题"}, "id": "call-1"}
                ],
            ),
            ToolMessage(content="第一轮证据", tool_call_id="call-1"),
            AIMessage(content="第一轮回答 [1]"),
            HumanMessage(content="第二轮问题"),
        ]
        reply = asyncio.run(model.ainvoke(history))
        self.assertEqual(len(reply.tool_calls), 1)
        self.assertEqual(reply.tool_calls[0]["name"], "rag_search")
        self.assertEqual(reply.tool_calls[0]["args"], {"query": "第二轮问题"})

        after_turn2_tool = [
            *history,
            reply,
            ToolMessage(content="第二轮证据", tool_call_id="stub-call-1"),
        ]
        final = asyncio.run(model.ainvoke(after_turn2_tool))
        self.assertEqual(final.tool_calls, [])
        self.assertIn("stub 答案", final.content)


class _FakeAsyncConn:
    """伪造 `_AsyncConn` 的三个动作：读全量、逐行迭代、关闭。

    这层替身的存在本身就是设计意图——异步传输的细节收在 `_aopen` 一处，
    变体测试不必去伪造一个假的 `httpx.AsyncClient`。
    """

    def __init__(self, lines: list[str], body: bytes = b"") -> None:
        self._lines = lines
        self._body = body
        self.closed = False

    async def aread(self) -> bytes:
        return self._body

    def aiter_lines(self):
        async def gen():
            for line in self._lines:
                yield line

        return gen()

    async def aclose(self) -> None:
        self.closed = True


def _lines_of(raw: bytes) -> list[str]:
    return raw.decode("utf-8").splitlines()


class AsyncModelTests(_ModelTestCase):
    """异步出口：`_agenerate` / `_astream` 是唯一传输路径，行为必须逐条钉住。"""

    def aconn(self, client, lines: list[str], body: bytes = b"") -> _FakeAsyncConn:
        conn = _FakeAsyncConn(lines, body)
        client._aopen = unittest.mock.AsyncMock(return_value=conn)  # noqa: SLF001
        return conn

    def test_agenerate_parses_tool_calls(self):
        import asyncio

        client = self.client()
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "rag_search",
                                        "arguments": '{"query": "材料"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ).encode("utf-8")
        self.aconn(client, [], body)
        msg = asyncio.run(client.ainvoke("问题"))
        self.assertEqual(msg.tool_calls[0]["name"], "rag_search")
        self.assertEqual(msg.tool_calls[0]["args"], {"query": "材料"})

    def test_astream_executes_async_token_callbacks(self):
        import asyncio

        client = self.client()
        payload = sse(
            event("答案"), event(" [1]"), event(finish_reason="stop"), "[DONE]"
        ).getvalue()
        self.aconn(client, _lines_of(payload))
        callback = RecordingCallback()

        async def drain() -> None:
            async for _ in client.astream("问题", config={"callbacks": [callback]}):
                pass

        asyncio.run(drain())
        self.assertEqual("".join(callback.tokens), "答案 [1]")

    def test_astream_requires_stop_marker(self):
        import asyncio

        client = self.client()
        self.aconn(client, _lines_of(sse(event("半句")).getvalue()))

        async def drain() -> None:
            async for _ in client.astream("问题"):
                pass

        with self.assertRaises(llm.LLMError):
            asyncio.run(drain())

    def test_astream_reports_empty_answer(self):
        import asyncio

        client = self.client()
        self.aconn(client, _lines_of(sse(event(finish_reason="stop"), "[DONE]").getvalue()))

        async def drain() -> None:
            async for _ in client.astream("问题"):
                pass

        with self.assertRaises(llm.LLMError):
            asyncio.run(drain())


class AsyncTransportTests(_ModelTestCase):
    """`_aopen` 之上的行为：请求体、响应校验、流式过滤、错误分类。"""

    def aconn(self, client, lines=None, body=b""):
        conn = _FakeAsyncConn(lines or [], body)
        client._aopen = unittest.mock.AsyncMock(return_value=conn)  # noqa: SLF001
        return conn

    def test_selected_model_builds_body_and_stream_flag(self):
        import asyncio

        body_bytes = json.dumps(
            {"choices": [{"message": {"content": "回答 [1]"}, "finish_reason": "stop"}]}
        ).encode("utf-8")
        client = self.client()
        conn = self.aconn(client, body=body_bytes)
        self.assertIsNotNone(asyncio.run(client.ainvoke("问题")))
        body = client._aopen.await_args.args[0]  # noqa: SLF001
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["messages"], [{"role": "user", "content": "问题"}])
        self.assertNotIn("stream", body)
        self.assertTrue(conn.closed)

    def test_invalid_response_is_rejected(self):
        import asyncio

        for raw in (
            b"not json",
            b"[]",
            b'{"choices":[]}',
            b'{"error":{"message":"bad model"}}',
            b'{"choices":[{"message":{"content":"text"}}]}',
        ):
            with self.subTest(raw=raw):
                client = self.client()
                self.aconn(client, body=raw)
                with self.assertRaises(llm.LLMError):
                    asyncio.run(client.ainvoke("问题"))

    def test_empty_or_truncated_answer_is_rejected(self):
        import asyncio

        for text, reason in (
            ("", "stop"),
            (None, "stop"),
            ("部分答案", "length"),
            ("", "content_filter"),
            ("答案", None),
        ):
            with self.subTest(text=text, reason=reason):
                payload = json.dumps(
                    {"choices": [{"message": {"content": text}, "finish_reason": reason}]}
                ).encode("utf-8")
                client = self.client()
                self.aconn(client, body=payload)
                with self.assertRaises(llm.LLMError):
                    asyncio.run(client.ainvoke("问题"))

    def test_stream_filters_reasoning_role_and_usage(self):
        import asyncio

        payload = sse(
            event(role="assistant"),
            event(reasoning_content="内部推理"),
            event("答案"),
            event(" [1]"),
            event(finish_reason="stop"),
            {"choices": [], "usage": {"total_tokens": 10}},
            "[DONE]",
        ).getvalue()
        client = self.client()
        self.aconn(client, _lines_of(payload))
        pieces: list[str] = []

        async def drain() -> None:
            async for chunk in client.astream("问题"):
                pieces.append(_content(chunk))

        asyncio.run(drain())
        self.assertEqual("".join(pieces), "答案 [1]")
        self.assertTrue(client._aopen.await_args.args[0]["stream"])  # noqa: SLF001

    def test_stream_reasoning_emits_signal_and_times_out_if_stuck(self):
        import asyncio

        payload = sse(
            event(reasoning_content="思考1"),
            event(reasoning_content="思考2"),
            event(finish_reason="stop"),
            "[DONE]",
        ).getvalue()
        client = self.client(timeout=1)
        self.aconn(client, _lines_of(payload))

        ticks = iter([0.0, 0.2, 1.5])
        seen: list[object] = []

        async def drain() -> None:
            async for chunk in client.astream("问题"):
                seen.append(chunk)

        with (
            patch.object(llm, "_monotonic", side_effect=lambda: next(ticks, 2.0)),
            self.assertRaisesRegex(llm.LLMError, "思考超过"),
        ):
            asyncio.run(drain())
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0].additional_kwargs.get("reasoning"))

    def test_stream_accepts_finish_without_done(self):
        import asyncio

        payload = sse(event("答案"), event(finish_reason="stop")).getvalue()
        client = self.client()
        self.aconn(client, _lines_of(payload))
        pieces: list[str] = []

        async def drain() -> None:
            async for chunk in client.astream("问题"):
                pieces.append(_content(chunk))

        asyncio.run(drain())
        self.assertEqual("".join(pieces), "答案")

    def test_stream_accepts_tool_calls_finish_without_done(self):
        """`tool_calls` 与 `stop` 同为完整终止：不发 `[DONE]` 也不能判成流中断。

        端点若以 finish_reason=tool_calls 收尾且省略 `[DONE]`，只认 stop 的实现会在
        `_astream` 末尾抛「缺少结束标记」——工具循环里表现为模型「不调工具」。
        """
        import asyncio

        payload = sse(
            event(
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "rag_search", "arguments": '{"query"'},
                    }
                ]
            ),
            event(
                tool_calls=[{"index": 0, "function": {"arguments": ': "材料"}'}}],
                finish_reason="tool_calls",
            ),
        ).getvalue()
        client = self.client()
        self.aconn(client, _lines_of(payload))
        chunks = []

        async def drain() -> None:
            async for chunk in client.astream("问题"):
                chunks.append(chunk)

        asyncio.run(drain())
        self.assertTrue(any(c.tool_call_chunks for c in chunks))
        names = [
            frag["name"] for c in chunks for frag in (c.tool_call_chunks or []) if frag.get("name")
        ]
        self.assertEqual(names, ["rag_search"])

    def test_stream_rejects_empty_broken_or_truncated_response(self):
        import asyncio

        cases = [
            (event(reasoning_content="仅推理"), "[DONE]"),
            (event("部分答案"),),
            (event("部分答案"), event(finish_reason="length")),
            ("invalid json", "[DONE]"),
            ({"error": {"message": "quota exceeded"}},),
            (event(["非文本"]), "[DONE]"),
        ]
        for events in cases:
            with self.subTest(events=events):
                payload = sse(*events).getvalue()
                client = self.client()
                self.aconn(client, _lines_of(payload))

                async def drain() -> None:
                    async for _ in client.astream("问题"):
                        pass

                with self.assertRaises(llm.LLMError):
                    asyncio.run(drain())

    def test_stream_malformed_tool_function_is_llm_error(self):
        client = self.client()
        payload = {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": "bad"}]},
                    "finish_reason": None,
                }
            ]
        }
        with self.assertRaises(llm.LLMError):
            client._parse_sse_line("data: " + json.dumps(payload))  # noqa: SLF001

    def test_stream_read_error_is_not_retried(self):
        import asyncio

        class BrokenConn(_FakeAsyncConn):
            def aiter_lines(self):
                async def gen():
                    import httpx

                    yield "data: " + json.dumps(event("部分答案"), ensure_ascii=False)
                    raise httpx.ReadError("connection lost")

                return gen()

        client = self.client()
        client._aopen = unittest.mock.AsyncMock(  # noqa: SLF001
            return_value=BrokenConn([])
        )

        async def drain() -> None:
            async for _ in client.astream("问题"):
                pass

        with self.assertRaisesRegex(llm.LLMError, "中断"):
            asyncio.run(drain())
        self.assertEqual(client._aopen.await_count, 1)  # noqa: SLF001

    def test_error_detail_redacts_key(self):
        client = self.client()
        self.assertNotIn("test-secret-key", client._error_detail("bad test-secret-key"))

    def test_health_configuration_check_does_not_call_api(self):
        import asyncio

        client = self.client()
        detail = asyncio.run(health._check_llm(model_factory=lambda *_: client))
        self.assertIn("仅配置校验", detail)
        self.assertNotIn(client.base_url, detail)

    def test_health_stub_probe_stays_offline(self):
        import asyncio

        with patch.object(llm.C, "LLM_PROVIDER", "stub"):
            self.assertIn("stub", asyncio.run(health._check_llm(probe=True)))

    def test_aopen_closes_client_when_cancelled_during_send(self):
        import asyncio

        closed = []

        class _CancellingClient:
            def __init__(self, **kwargs):
                pass

            def build_request(self, method, url, **kwargs):
                return (method, url)

            async def send(self, req, stream=True):
                raise asyncio.CancelledError

            async def aclose(self):
                closed.append(True)

        client = self.client().model_copy(update={"retries": 1})
        with patch.object(llm.httpx, "AsyncClient", _CancellingClient):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(client._aopen({"model": "x", "messages": []}))  # noqa: SLF001
        self.assertEqual(len(closed), 1, "取消时必须关闭已建的 AsyncClient")

    def test_aopen_5xx_aread_timeout_closes_and_retries(self):
        import asyncio

        import httpx

        events = []

        class _BrokenResp:
            status_code = 503

            async def aread(self):
                raise httpx.ReadTimeout("body timeout")

            async def aclose(self):
                events.append("resp_closed")

        class _FakeClient:
            def __init__(self, **kwargs):
                pass

            def build_request(self, method, url, **kwargs):
                return (method, url)

            async def send(self, req, stream=True):
                return _BrokenResp()

            async def aclose(self):
                events.append("client_closed")

        client = self.client().model_copy(update={"retries": 1, "backoff": 0})
        with patch.object(llm.httpx, "AsyncClient", _FakeClient):
            with self.assertRaises(llm.LLMError) as cm:
                asyncio.run(client._aopen({"model": "x", "messages": []}))  # noqa: SLF001
        self.assertTrue(cm.exception.retryable)
        self.assertEqual(events, ["resp_closed", "client_closed"] * 2)

    def test_aopen_4xx_aread_timeout_closes_and_fails_immediately(self):
        import asyncio

        import httpx

        events = []

        class _BrokenResp:
            status_code = 400

            async def aread(self):
                raise httpx.ReadTimeout("body timeout")

            async def aclose(self):
                events.append("resp_closed")

        class _FakeClient:
            def __init__(self, **kwargs):
                pass

            def build_request(self, method, url, **kwargs):
                return (method, url)

            async def send(self, req, stream=True):
                return _BrokenResp()

            async def aclose(self):
                events.append("client_closed")

        client = self.client().model_copy(update={"retries": 2, "backoff": 0})
        with patch.object(llm.httpx, "AsyncClient", _FakeClient):
            with self.assertRaises(llm.LLMError) as cm:
                asyncio.run(client._aopen({"model": "x", "messages": []}))  # noqa: SLF001
        self.assertFalse(cm.exception.retryable)
        self.assertEqual(events, ["resp_closed", "client_closed"])

    def test_async_conn_aclose_closes_client_even_if_response_close_fails(self):
        import asyncio

        client_closed = []

        class _BadResp:
            async def aclose(self):
                raise RuntimeError("resp close boom")

        class _Client:
            async def aclose(self):
                client_closed.append(True)

        conn = llm._AsyncConn(_Client(), _BadResp())  # noqa: SLF001
        with self.assertRaisesRegex(RuntimeError, "resp close boom"):
            asyncio.run(conn.aclose())
        self.assertEqual(client_closed, [True])


def _content(chunk) -> str:
    """公共 `stream()`/`astream()` 产出的是 `AIMessageChunk`，不是 `ChatGenerationChunk`。"""
    content = chunk.content
    return content if isinstance(content, str) else ""


if __name__ == "__main__":
    unittest.main()
