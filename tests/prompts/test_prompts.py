"""结构化提示词体系测试：变量契约、卫生校验与组合指纹。"""

from __future__ import annotations

import logging
import unittest

from langchain_core.prompts import ChatPromptTemplate

from src.agents.policy_node import answer_system_prompt
from src.prompts.base import PromptSpec
from src.prompts.templates import (
    ALL_SPECS,
    ANSWER_REPAIR,
    ANSWER_VALIDATION_REPAIR,
    DOMAIN_CONTEXT,
    HISTORY_RULE,
    MEMORY_SUMMARY,
    POLICY_ANSWER,
    ROUTE,
    prompt_fingerprint,
    validate_all,
)


class PromptSpecValidationTests(unittest.TestCase):
    """构造期与渲染期自动变量校验。"""

    def test_mismatched_required_vars_rejected(self):
        tmpl = ChatPromptTemplate.from_messages([("human", "问题：{question}")])
        with self.assertRaises(ValueError):
            PromptSpec(id="bad_vars", version="1.0", template=tmpl, required_vars=())

    def test_blank_id_and_duplicate_vars_rejected(self):
        tmpl = ChatPromptTemplate.from_messages([("human", "问题：{question}")])
        with self.assertRaises(ValueError):
            PromptSpec(id="", version="1.0", template=tmpl, required_vars=("question",))
        with self.assertRaises(ValueError):
            PromptSpec(
                id="dup_vars",
                version="1.0",
                template=tmpl,
                required_vars=("question", "question"),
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
            template=ChatPromptTemplate.from_messages([("system", "内容末尾有空格   ")]),
        )
        with self.assertRaises(ValueError):
            trailing.validate()

        triple_nl = PromptSpec(
            id="triple_nl",
            version="1.0",
            template=ChatPromptTemplate.from_messages([("system", "第一段\n\n\n第二段")]),
        )
        with self.assertRaises(ValueError):
            triple_nl.validate()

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
        self.assertEqual(
            {spec.id for spec in ALL_SPECS},
            {
                "policy_answer",
                "route",
                "answer_repair",
                "answer_validation_repair",
                "memory_summary",
            },
        )

    def test_policy_answer_preserves_domain_history_and_constraints(self):
        guide = answer_system_prompt()
        self.assertIn(DOMAIN_CONTEXT, guide)
        self.assertIn(HISTORY_RULE, guide)
        self.assertIn("全部显式地域", guide)
        self.assertIn("多地比较首次查询就要覆盖所有地域", guide)
        self.assertIn("每条结论必须有对应证据", guide)
        self.assertIn("不得自行在 text 中", guide)
        for tool_name in (
            "rag_search",
            "list_policy_catalog",
            "get_policy_document",
            "compare_policy_versions",
        ):
            self.assertIn(tool_name, guide)
        self.assertNotIn("每条结论后用 [编号] 标注来源", guide)
        self.assertNotIn("@@INCLUDE", guide)

    def test_route_and_repair_templates_render_cleanly(self):
        msgs = ROUTE.format_messages(route_input="开立基本户要什么材料")
        self.assertEqual([m.type for m in msgs], ["system", "human"])
        route_sys = ROUTE.render_system()
        for intent in ("policy", "smalltalk", "offtopic"):
            self.assertIn(intent, route_sys)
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

    def test_prompt_fingerprint_is_deterministic(self):
        fp = prompt_fingerprint()
        self.assertEqual(fp, prompt_fingerprint())
        self.assertIn(f"policy_answer:{POLICY_ANSWER.sha}", fp)
        self.assertIn(f"route:{ROUTE.sha}", fp)


if __name__ == "__main__":
    unittest.main()
