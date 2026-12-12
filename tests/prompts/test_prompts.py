"""结构化提示词体系测试：变量契约、复杂消息占位、卫生校验、指纹追踪与 CLI 预览。"""

from __future__ import annotations

import hashlib
import io
import logging
import unittest
from contextlib import redirect_stdout

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.agents.prompt import answer_system_prompt
from src.prompts.base import PromptSpec
from src.prompts.partials import DOMAIN_CONTEXT, HISTORY_RULE
from src.prompts.registry import (
    REGISTRY,
    get_prompt,
    main,
    prompt_fingerprint,
    prompt_manifest,
    validate_all,
)
from src.prompts.templates import (
    ANSWER_REPAIR,
    ANSWER_VALIDATION_REPAIR,
    MEMORY_SUMMARY,
    POLICY_ANSWER,
    ROUTE,
)


class PromptSpecValidationTests(unittest.TestCase):
    """构造期与渲染期自动变量校验。"""

    def test_mismatched_required_vars_rejected(self):
        tmpl = ChatPromptTemplate.from_messages([("human", "问题：{question}")])
        with self.assertRaises(ValueError):
            PromptSpec(
                id="bad_vars",
                version="1.0",
                description="test",
                template=tmpl,
                required_vars=(),
            )

    def test_invalid_id_and_duplicate_vars_rejected(self):
        tmpl = ChatPromptTemplate.from_messages([("human", "问题：{question}")])
        for bad_id in ("", "BadId", "123_prompt", "has-dash"):
            with self.assertRaises(ValueError):
                PromptSpec(
                    id=bad_id,
                    version="1.0",
                    description="test",
                    template=tmpl,
                    required_vars=("question",),
                    example_vars={"question": "x"},
                )
        with self.assertRaises(ValueError):
            PromptSpec(
                id="dup_vars",
                version="1.0",
                description="test",
                template=tmpl,
                required_vars=("question", "question"),
                example_vars={"question": "x"},
            )

    def test_missing_example_vars_rejected(self):
        tmpl = ChatPromptTemplate.from_messages([("human", "问题：{question}")])
        with self.assertRaises(ValueError):
            PromptSpec(
                id="no_example",
                version="1.0",
                description="test",
                template=tmpl,
                required_vars=("question",),
            )

    def test_format_messages_rejects_missing_and_extra_vars(self):
        with self.assertRaises(ValueError):
            ROUTE.format_messages()
        with self.assertRaises(ValueError):
            ROUTE.format_messages(route_input="开户材料", unexpected="x")

    def test_hygiene_rejects_trailing_space_and_triple_newline(self):
        trailing = PromptSpec(
            id="trailing",
            version="1.0",
            description="test",
            template=ChatPromptTemplate.from_messages([("system", "内容末尾有空格   ")]),
        )
        with self.assertRaises(ValueError):
            trailing.validate()

        triple_nl = PromptSpec(
            id="triple_nl",
            version="1.0",
            description="test",
            template=ChatPromptTemplate.from_messages([("system", "第一段\n\n\n第二段")]),
        )
        with self.assertRaises(ValueError):
            triple_nl.validate()


class ComplexScenarioTests(unittest.TestCase):
    """支持多轮对话 MessagesPlaceholder、few-shot 与 LangChain 原生集成。"""

    def test_supports_messages_placeholder_and_few_shot(self):
        spec = PromptSpec(
            id="rag_chat",
            version="1.0",
            description="多轮 RAG 对话模板示例",
            template=ChatPromptTemplate.from_messages(
                [
                    ("system", f"你是制度助手。{DOMAIN_CONTEXT}"),
                    ("human", "示例问句"),
                    ("ai", "示例回答"),
                    MessagesPlaceholder("history", optional=True),
                    ("human", "{question}"),
                ]
            ),
            required_vars=("question",),
            optional_vars=("history",),
            example_vars={"question": "基本户要什么材料？"},
        )
        spec.validate()
        # 不传可选 history 时自动省略占位段
        plain = spec.format_messages(question="开户流程")
        self.assertEqual([m.type for m in plain], ["system", "human", "ai", "human"])
        # 传入多轮历史消息时无缝展开
        with_hist = spec.format_messages(
            question="那一般户呢？",
            history=[HumanMessage(content="基本户材料"), AIMessage(content="营业执照等")],
        )
        self.assertEqual(
            [m.type for m in with_hist], ["system", "human", "ai", "human", "ai", "human"]
        )
        # 与 LangChain ChatPromptTemplate 原生兼容
        self.assertIsInstance(spec.to_chat_prompt(), ChatPromptTemplate)

    def test_render_emits_debug_log(self):
        with self.assertLogs("src.prompts.base", level=logging.DEBUG) as logs:
            ROUTE.format_messages(route_input="你好")
        joined = "\n".join(logs.output)
        self.assertIn("id=route", joined)
        self.assertIn(f"sha={ROUTE.sha}", joined)


class ProductionTemplatesTests(unittest.TestCase):
    """线上提示词内容护栏与单一真源校验。"""

    def test_validate_all_passes(self):
        validate_all()

    def test_policy_answer_preserves_domain_history_and_constraints(self):
        guide = answer_system_prompt()
        self.assertIn(DOMAIN_CONTEXT, guide)
        self.assertIn(HISTORY_RULE, guide)
        self.assertIn("全部显式地域", guide)
        self.assertIn("多地比较首次查询就要覆盖所有地域", guide)
        self.assertIn("每条结论必须有对应证据", guide)
        self.assertIn("不得自行在 text 中", guide)
        self.assertNotIn("每条结论后用 [编号] 标注来源", guide)
        self.assertNotIn("@@INCLUDE", guide)
        # 守住与重构前生产提示词的逐字节等价（1053 字符）
        self.assertEqual(
            hashlib.sha256(guide.encode("utf-8")).hexdigest(),
            "741ab40c7bf3313924cca778bb7716ccc29a3fb021b91a00b03d81703c0f789b",
        )

    def test_route_and_repair_templates_render_cleanly(self):
        msgs = ROUTE.format_messages(route_input="开立基本户要什么材料")
        self.assertEqual([m.type for m in msgs], ["system", "human"])
        self.assertEqual(
            hashlib.sha256(ROUTE.render_system().encode("utf-8")).hexdigest(),
            "a06eee8b33af842a6a6b9847e77edaf6e6ebc7c20d92abbd1ef33351bd36eb72",
        )
        self.assertIn("AnswerDraft", ANSWER_REPAIR.render_human())
        repaired = ANSWER_VALIDATION_REPAIR.render_human(error="引用越界", valid_range="1..2")
        self.assertIn("引用越界", repaired)
        self.assertIn("1..2", repaired)
        summary_msgs = MEMORY_SUMMARY.format_messages(
            max_chars=400,
            existing_summary="（无）",
            new_turns="第 1 轮\n用户：北京基本户材料\n助手：营业执照与印鉴。",
        )
        self.assertEqual([m.type for m in summary_msgs], ["system", "human"])
        self.assertIn("400", summary_msgs[0].text)
        self.assertIn("北京基本户材料", summary_msgs[1].text)


class RegistryAndCliTests(unittest.TestCase):
    """注册表查询、全局指纹与调试 CLI。"""

    def test_registry_and_manifest(self):
        self.assertEqual(
            set(REGISTRY),
            {
                "policy_answer",
                "route",
                "answer_repair",
                "answer_validation_repair",
                "memory_summary",
            },
        )
        self.assertIs(get_prompt("policy_answer"), POLICY_ANSWER)
        with self.assertRaises(TypeError):
            REGISTRY["injected"] = POLICY_ANSWER  # type: ignore[index]
        with self.assertRaises(KeyError):
            get_prompt("nonexistent")

        manifest = prompt_manifest()
        self.assertEqual(manifest["policy_answer"], POLICY_ANSWER.meta)
        fp = prompt_fingerprint()
        self.assertEqual(fp, prompt_fingerprint())
        self.assertIn(f"policy_answer:{POLICY_ANSWER.sha}", fp)
        self.assertIn(f"route:{ROUTE.sha}", fp)

    def test_cli_summary_and_dump(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--dump", "route"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("指纹：", out)
        self.assertIn("=== route", out)
        self.assertIn("[system]", out)
        self.assertIn("[human]", out)


if __name__ == "__main__":
    unittest.main()
