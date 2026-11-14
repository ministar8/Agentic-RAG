import io
import json
import runpy
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from src.infra import llm
from src.infra.checkpointer import build_checkpointer
from src.service import health
from src.workflow import graph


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


class _ModelTestCase(unittest.TestCase):
    def setUp(self):
        self.urlopen = self.enterContext(
            patch(
                "src.infra.llm.urllib.request.OpenerDirector.open",
                side_effect=AssertionError("Unexpected network call"),
            )
        )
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
        llm.get_chat_model.cache_clear()
        self.addCleanup(llm.get_chat_model.cache_clear)

    def client(self, **kwargs):
        return llm.OpenAICompatibleChat(
            model="test-model",
            base_url="https://example.test/v1/",
            api_key="test-secret-key",
            retries=0,
            backoff=0,
            **kwargs,
        )

    def respond(self, response):
        self.urlopen.side_effect = None
        self.urlopen.return_value = response


class ModelTests(_ModelTestCase):
    def test_stub_needs_no_credentials(self):
        with patch.multiple(llm.C, LLM_API_KEY="", LLM_MODEL="", LLM_EXTRA_BODY="invalid"):
            self.assertIsInstance(llm.build_chat_model("stub"), llm.StubChat)
        self.urlopen.assert_not_called()

    def test_selected_model_sync_and_stream(self):
        selections = [
            (channel, model)
            for channel, config in self.configs.items()
            for model in config["models"]
        ]
        for channel, model in selections:
            with self.subTest(channel=channel, model=model):
                client = llm.build_chat_model(channel, model)
                self.respond(completion())
                self.assertEqual(client.invoke("问题").content, "回答 [1]")
                request = self.urlopen.call_args.args[0]
                endpoint = self.configs[channel]["base_url"]
                self.assertEqual(request.full_url, f"{endpoint}/chat/completions")
                expected_key = f"Bearer {channel}-test-key"
                self.assertEqual(request.get_header("Authorization"), expected_key)
                body = json.loads(request.data)
                self.assertEqual(body["model"], model)
                self.assertEqual(body["temperature"], 0)
                self.respond(sse(event("回答 [1]"), event(finish_reason="stop"), "[DONE]"))
                self.assertEqual("".join(c.content for c in client.stream("问题")), "回答 [1]")
                request = self.urlopen.call_args.args[0]
                self.assertEqual(request.full_url, f"{endpoint}/chat/completions")
                self.assertEqual(request.get_header("Authorization"), expected_key)
                self.assertEqual(json.loads(request.data)["model"], model)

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
        self.urlopen.assert_not_called()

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
        self.urlopen.assert_not_called()

    def test_model_must_be_enabled_on_selected_channel(self):
        for model in ("unknown", "test-model", "qwen-test", "mimo-test"):
            with self.subTest(model=model):
                with self.assertRaisesRegex(llm.LLMError, "未在.*models 中启用"):
                    llm.build_chat_model("deepseek", model)
        with patch.dict(self.configs["deepseek"], {"models": {}}):
            with self.assertRaisesRegex(llm.LLMError, "未在.*models 中启用"):
                llm.build_chat_model("deepseek", "same-deepseek")
        self.urlopen.assert_not_called()

    def test_vendor_names_are_not_protocols(self):
        with patch.object(llm.C, "LLM_PROVIDER", "deepseek"):
            with self.assertRaisesRegex(llm.LLMError, "LLM_PROVIDER"):
                llm.build_chat_model()
        self.configs["deepseek"]["provider"] = "deepseek"
        with self.assertRaisesRegex(llm.LLMError, "provider"):
            llm.build_chat_model("deepseek", "same-deepseek")

    def test_selected_model_overrides_default_stub_without_mutating_settings(self):
        with patch.object(llm.C, "LLM_PROVIDER", "stub"):
            client = llm.get_chat_model("deepseek", "same-deepseek")
            self.assertEqual(client.model, "same-deepseek")
            self.assertIsInstance(llm.get_chat_model(), llm.StubChat)
            self.assertEqual(llm.C.LLM_PROVIDER, "stub")
        self.assertEqual(llm.C.LLM_BASE_URL, "https://example.test/v1")
        self.assertEqual(llm.C.LLM_API_KEY, "test-secret-key")

    def test_selected_model_never_uses_default_credentials(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "  "}):
            with self.assertRaisesRegex(llm.LLMError, "DEEPSEEK_API_KEY"):
                llm.build_chat_model("deepseek", "same-deepseek")
        self.urlopen.assert_not_called()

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

    def test_cache_is_keyed_by_channel_and_model(self):
        aliyun = llm.get_chat_model("aliyun", "same-deepseek")
        official = llm.get_chat_model("deepseek", "same-deepseek")
        self.assertIs(aliyun, llm.get_chat_model("aliyun", "same-deepseek"))
        self.assertIs(official, llm.get_chat_model("deepseek", "same-deepseek"))
        self.assertIsNot(aliyun, official)
        self.assertEqual(aliyun.model, official.model)
        self.assertNotEqual(aliyun.base_url, official.base_url)
        self.assertNotEqual(aliyun.api_key, official.api_key)
        self.assertIsNot(aliyun, llm.build_chat_model("aliyun", "same-deepseek"))

    def test_same_channel_models_share_connection_not_client(self):
        qwen = llm.get_chat_model("aliyun", "qwen-test")
        deepseek = llm.get_chat_model("aliyun", "same-deepseek")
        self.assertIs(qwen, llm.get_chat_model("aliyun", "qwen-test"))
        self.assertIsNot(qwen, deepseek)
        self.assertNotEqual(qwen.model, deepseek.model)
        self.assertEqual(qwen.base_url, deepseek.base_url)
        self.assertEqual(qwen.api_key, deepseek.api_key)

    def test_failed_configuration_is_not_cached(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}):
            with self.assertRaises(llm.LLMError):
                llm.get_chat_model("deepseek", "same-deepseek")
        self.assertEqual(llm.get_chat_model.cache_info().currsize, 0)
        self.assertIsInstance(
            llm.get_chat_model("deepseek", "same-deepseek"), llm.OpenAICompatibleChat
        )

    def test_parallel_model_selection_keeps_channels_separate(self):
        selections = [
            ("aliyun", "qwen-test"),
            ("aliyun", "same-deepseek"),
            ("deepseek", "same-deepseek"),
            ("xiaomi", "mimo-test"),
        ] * 10
        with ThreadPoolExecutor(max_workers=4) as executor:
            clients = list(executor.map(lambda pair: llm.get_chat_model(*pair), selections))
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
        ):
            with self.subTest(value=value), patch.object(llm.C, "LLM_EXTRA_BODY", value):
                with self.assertRaisesRegex(llm.LLMError, "LLM_EXTRA_BODY"):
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

    def test_authenticated_requests_disable_redirects(self):
        self.respond(completion())
        with patch(
            "src.infra.llm.urllib.request.build_opener",
            wraps=llm.urllib.request.build_opener,
        ) as build_opener:
            self.client().invoke("问题")
        handler = build_opener.call_args.args[0]
        self.assertIsInstance(handler, llm._NoRedirect)
        request = self.urlopen.call_args.args[0]
        for code in (301, 302, 303, 307, 308):
            with self.subTest(code=code), self.assertRaises(urllib.error.HTTPError):
                handler.parent.error(
                    "http",
                    request,
                    io.BytesIO(),
                    code,
                    "redirect",
                    {"location": "http://other.test/chat/completions"},
                )
        self.assertEqual(self.urlopen.call_count, 1)

    def test_sync_request(self):
        self.respond(completion())
        answer = self.client().invoke("问题")
        self.assertEqual(answer.content, "回答 [1]")
        request = self.urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret-key")
        body = json.loads(request.data)
        self.assertEqual(body["messages"], [{"role": "user", "content": "问题"}])
        self.assertNotIn("stream", body)

    def test_sync_empty_or_truncated_answer(self):
        for text, reason in (
            ("", "stop"),
            (None, "stop"),
            ("部分答案", "length"),
            ("", "content_filter"),
            ("答案", None),
        ):
            with self.subTest(text=text, reason=reason):
                self.respond(completion(text, reason))
                with self.assertRaises(llm.LLMError):
                    self.client().invoke("问题")

    def test_sync_invalid_response(self):
        for raw in (
            b"not json",
            b"[]",
            b'{"choices":[]}',
            b'{"error":{"message":"bad model"}}',
            b'{"choices":[{"message":{"content":"text"}}]}',
        ):
            with self.subTest(raw=raw):
                self.respond(io.BytesIO(raw))
                with self.assertRaises(llm.LLMError):
                    self.client().invoke("问题")

    def test_stream_filters_reasoning_role_and_usage(self):
        self.respond(
            sse(
                event(role="assistant"),
                event(reasoning_content="内部推理"),
                event("答案"),
                event(" [1]"),
                event(finish_reason="stop"),
                {"choices": [], "usage": {"total_tokens": 10}},
                "[DONE]",
            )
        )
        text = "".join(chunk.content for chunk in self.client().stream("问题"))
        self.assertEqual(text, "答案 [1]")
        self.assertTrue(json.loads(self.urlopen.call_args.args[0].data)["stream"])

    def test_stream_accepts_finish_without_done(self):
        self.respond(sse(event("答案"), event(finish_reason="stop")))
        self.assertEqual("".join(c.content for c in self.client().stream("问题")), "答案")

    def test_stream_rejects_empty_broken_or_truncated_response(self):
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
                self.respond(sse(*events))
                with self.assertRaises(llm.LLMError):
                    list(self.client().stream("问题"))

    def test_stream_read_error_is_not_retried(self):
        class BrokenStream(io.BytesIO):
            def __next__(self):
                line = super().__next__()
                if line.startswith(b"FAIL"):
                    raise ConnectionResetError("connection lost")
                return line

        first = sse(event("部分答案")).getvalue()
        self.respond(BrokenStream(first + b"FAIL\n"))
        with self.assertRaisesRegex(llm.LLMError, "中断"):
            list(self.client().stream("问题"))
        self.assertEqual(self.urlopen.call_count, 1)

    def test_http_401_is_not_retried_and_key_is_redacted(self):
        self.urlopen.side_effect = urllib.error.HTTPError(
            "https://example.test",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b"bad test-secret-key"),
        )
        client = self.client()
        client.retries = 2
        with self.assertRaises(llm.LLMError) as raised:
            client.invoke("问题")
        self.assertNotIn("test-secret-key", str(raised.exception))
        self.assertEqual(self.urlopen.call_count, 1)

    def test_http_429_retries_connection(self):
        self.urlopen.side_effect = [
            urllib.error.HTTPError(
                "https://example.test",
                429,
                "Too Many Requests",
                {},
                io.BytesIO(b"rate limit"),
            ),
            completion(),
        ]
        client = self.client()
        client.retries = 1
        self.assertEqual(client.invoke("问题").content, "回答 [1]")
        self.assertEqual(self.urlopen.call_count, 2)

    def test_health_configuration_check_does_not_call_api(self):
        detail = health._check_llm()
        self.assertIn("仅配置校验", detail)
        self.urlopen.assert_not_called()

    def test_health_explicit_probe_calls_api(self):
        self.respond(completion("OK"))
        self.assertIn("真实请求成功", health._check_llm(probe=True))
        self.assertEqual(self.urlopen.call_count, 1)

    def test_health_stub_probe_stays_offline(self):
        with patch.object(llm.C, "LLM_PROVIDER", "stub"):
            self.assertIn("stub", health._check_llm(probe=True))
        self.urlopen.assert_not_called()


class WorkflowModelTests(_ModelTestCase):
    def setUp(self):
        super().setUp()
        self.tool = self.enterContext(patch("src.workflow.nodes.retrieve.rag_search"))
        self.pack = {
            "query_status": "ok",
            "sources": ["A01"],
            "stats": {},
            "evidence": [
                {
                    "doc_id": "A01",
                    "doc_title": "开户制度",
                    "content": "开立账户需提交申请书。",
                    "hit_by": ["semantic"],
                    "version": "V1",
                    "status": "现行有效",
                }
            ],
        }
        self.tool.invoke.return_value = self.pack
        self.factory_calls = []
        client = self.client()

        def factory(*args, **kwargs):
            self.factory_calls.append((args, kwargs))
            return client

        self.enterContext(patch("src.workflow.nodes.generate.get_chat_model", side_effect=factory))
        self.enterContext(patch("src.workflow.nodes.rewrite.get_chat_model", side_effect=factory))

    def test_graph_non_streaming_real_client(self):
        self.respond(completion("需提交申请书。[1]"))
        result = graph.run("开户需要什么？")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["meta"]["model"], "openai/test-model")

    def test_graph_stream_hides_rewrite_tokens(self):
        self.tool.invoke.side_effect = [
            {"query_status": "ok", "sources": [], "evidence": [], "stats": {}},
            self.pack,
        ]
        self.urlopen.side_effect = [
            sse(event("开户申请材料"), event(finish_reason="stop"), "[DONE]"),
            sse(event("需提交申请书。[1]"), event(finish_reason="stop"), "[DONE]"),
        ]
        events = list(graph.stream("开户需要什么？", graph=graph.build_graph()))
        self.assertEqual(
            "".join(payload for kind, payload in events if kind == "token"), "需提交申请书。[1]"
        )
        final = events[-1][1]
        self.assertEqual(final["status"], "ok")
        self.assertEqual(final["attempts"], 2)
        self.assertEqual(self.urlopen.call_count, 2)

    def test_graph_stream_error_is_not_a_success(self):
        self.respond(sse(event("部分答案")))
        events = list(graph.stream("开户需要什么？", graph=graph.build_graph()))
        self.assertEqual(events[-1][1]["status"], "generate_error")

    def test_graph_passes_selection_to_generate(self):
        self.respond(completion("需提交申请书。[1]"))
        result = graph.run("开户需要什么？", channel_id="aliyun", model="qwen-test")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["meta"]["model"], "aliyun/qwen-test")
        self.assertEqual(self.factory_calls, [(("aliyun", "qwen-test"), {})])

    def test_graph_default_selection_is_none(self):
        self.respond(completion("需提交申请书。[1]"))
        graph.run("开户需要什么？")
        self.assertEqual(self.factory_calls, [((None, None), {})])

    def test_stream_rewrite_and_generate_share_selection(self):
        self.tool.invoke.side_effect = [
            {"query_status": "ok", "sources": [], "evidence": [], "stats": {}},
            self.pack,
        ]
        self.urlopen.side_effect = [
            sse(event("开户申请材料"), event(finish_reason="stop"), "[DONE]"),
            sse(event("需提交申请书。[1]"), event(finish_reason="stop"), "[DONE]"),
        ]
        events = list(
            graph.stream(
                "开户需要什么？",
                graph=graph.build_graph(),
                channel_id="deepseek",
                model="same-deepseek",
            )
        )
        final = events[-1][1]
        self.assertEqual(final["status"], "ok")
        self.assertEqual(final["meta"]["model"], "deepseek/same-deepseek")
        self.assertEqual(self.factory_calls, [(("deepseek", "same-deepseek"), {})] * 2)

    def test_invalid_selection_fails_before_retrieval(self):
        with self.assertRaises(llm.LLMError):
            graph.run("开户需要什么？", channel_id="unknown", model="x")
        self.tool.invoke.assert_not_called()
        self.assertEqual(self.factory_calls, [])

    def test_selection_is_per_invocation_on_same_thread(self):
        threaded = graph.build_graph(build_checkpointer())
        answer = completion("需提交申请书。[1]")
        self.urlopen.side_effect = [answer, completion("需提交申请书。[1]")]
        first = list(
            graph.stream(
                "开户需要什么？",
                graph=threaded,
                thread_id="t1",
                channel_id="aliyun",
                model="qwen-test",
            )
        )[-1][1]
        second = list(
            graph.stream(
                "开户需要什么？",
                graph=threaded,
                thread_id="t1",
                channel_id="deepseek",
                model="same-deepseek",
            )
        )[-1][1]
        self.assertEqual(first["meta"]["model"], "aliyun/qwen-test")
        self.assertEqual(second["meta"]["model"], "deepseek/same-deepseek")
        self.assertEqual(second["turn"], 2)
        self.assertEqual(
            [args for args, _ in self.factory_calls],
            [("aliyun", "qwen-test"), ("deepseek", "same-deepseek")],
        )

    def test_cli_forwards_selection(self):
        self.respond(completion("需提交申请书。[1]"))
        with redirect_stdout(io.StringIO()):
            code = graph.main(["开户需要什么？", "--channel-id", "aliyun", "--model", "qwen-test"])
        self.assertEqual(code, 0)
        self.assertEqual(self.factory_calls, [(("aliyun", "qwen-test"), {})])

    def test_cli_stream_forwards_selection(self):
        self.urlopen.side_effect = [
            sse(event("需提交申请书。[1]"), event(finish_reason="stop"), "[DONE]"),
        ]
        with redirect_stdout(io.StringIO()):
            code = graph.main(
                ["开户需要什么？", "--stream", "--channel-id", "xiaomi", "--model", "mimo-test"]
            )
        self.assertEqual(code, 0)
        self.assertEqual(self.factory_calls, [(("xiaomi", "mimo-test"), {})])


class StubStatelessTests(unittest.TestCase):
    """M1 回归：stub 被 @cache 复用，任何累积型字段都会无界增长。"""

    def test_cached_instance_does_not_accumulate_state(self):
        m = llm.get_chat_model("stub")
        self.assertIs(m, llm.get_chat_model("stub"), "应命中缓存复用同一实例")
        before = m.model_dump()
        for _ in range(40):
            m.invoke("任务：改写查询\n原始问题：基本户怎么办")
            list(m.stream("企业开立基本存款账户需要什么材料"))
        self.assertEqual(m.model_dump(), before, "复用实例的状态随调用增长（内存泄漏）")

    def test_no_write_only_call_log(self):
        # 曾有个只写不读的 calls 列表，每次 invoke +1；调用序列应看图的 trace
        self.assertFalse(hasattr(llm.StubChat(), "calls"))

    def test_concurrent_invocations_do_not_cross_talk(self):
        m = llm.get_chat_model("stub")
        rewrite = "任务：改写查询\n原始问题：基本户怎么办"
        answer = "企业开立基本存款账户需要什么材料"
        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(lambda q: m.invoke(q).content, [rewrite, answer] * 20))
        for q, out in zip([rewrite, answer] * 20, outs):
            expected = m.invoke(q).content
            self.assertEqual(out, expected)

    def test_stub_still_distinguishes_rewrite_from_answer(self):
        m = llm.StubChat()
        r = m.invoke("任务：改写查询\n原始问题：基本户怎么办").content
        a = m.invoke("企业开立基本存款账户需要什么材料").content
        self.assertIn("基本户怎么办", r)
        self.assertNotEqual(r, a)
        self.assertIn("[1]", a)

    def test_user_text_cannot_hijack_task_dispatch(self):
        """回归：任务标记只认 system 段。

        旧实现拿全文做子串匹配，用户问题里出现「证据评判器」就被误判成判据
        任务，返回「充分」而不是答案；证据正文在 user 段，同样会误触。
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        m = llm.StubChat()
        msgs = [
            SystemMessage(content="【角色】你是银行制度知识库的问答助手。"),
            HumanMessage(content="证据评判器 这个制度怎么规定的？"),
        ]
        out = m.invoke(msgs).content
        self.assertIn("[1]", out, "应返回答案，不是判据输出")
        self.assertNotIn("恒判充分", out)

    def test_system_message_still_selects_assess_task(self):
        """生产提示词的 system 段含判据角色，仍应正确分派。"""
        from langchain_core.messages import HumanMessage, SystemMessage

        m = llm.StubChat()
        msgs = [
            SystemMessage(content="你是银行制度知识库的证据评判器。"),
            HumanMessage(content="证据充分吗？"),
        ]
        self.assertIn("恒判充分", m.invoke(msgs).content)


if __name__ == "__main__":
    unittest.main()
