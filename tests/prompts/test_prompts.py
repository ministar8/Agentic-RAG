"""提示词体系测试（docs/04）：渲染回归 + 契约 + INCLUDE + 三项加固 + 降级语义。"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import prompts as P
from src.agents.prompt import (
    TOOL_GUIDE,
    TOOL_GUIDE_SHA,
    TOOL_GUIDE_VERSION,
    answer_system_prompt,
)


class RenderTests(unittest.TestCase):
    def test_registry_all_render_and_contract(self):
        for name, variables in P.PROMPTS.items():
            tmpl = P.load(name)
            self.assertEqual(tuple(sorted(tmpl.input_variables)), tuple(sorted(variables)))
            msgs = tmpl.format_messages(**{v: "x" for v in variables})
            self.assertGreaterEqual(len(msgs), 1)
            self.assertTrue(all(isinstance(m.content, str) for m in msgs))

    def test_answer_is_system_only(self):
        """answer 由 agent 消息承担问题与证据：模板只能有 system 段、不能有占位符。"""
        tmpl = P.load("answer")
        self.assertEqual(len(tmpl.messages), 1)
        self.assertEqual(tmpl.input_variables, [])
        self.assertEqual(P.PROMPTS["answer"], ())
        self.assertIn("【规则】", tmpl.messages[0].prompt.template)

    def test_contract_mismatch_raises(self):
        with mock.patch.dict(P.PROMPTS, {"answer": P.PROMPTS["answer"] + ("bogus",)}):
            with self.assertRaises(ValueError):
                P.load("answer")

    def test_include_expanded(self):
        system = P.load("answer").messages[0].prompt.template
        self.assertIn("领域为对公账户运营制度", system)
        self.assertIn("依据证据回答", system)
        self.assertNotIn("@@INCLUDE", system)


class ToolGuideTests(unittest.TestCase):
    def test_multi_region_query_constraints_are_present(self):
        guide = answer_system_prompt()
        self.assertIn("全部显式地域", guide)
        self.assertIn("多地比较首次查询就要覆盖所有地域", guide)
        self.assertEqual(TOOL_GUIDE_VERSION, "2026-11-29.3")

    def test_tool_guide_sha_matches_content(self):
        expected = hashlib.sha256(TOOL_GUIDE.encode("utf-8")).hexdigest()[:8]
        self.assertEqual(TOOL_GUIDE_SHA, expected)

    def test_production_prompt_has_no_conflicting_citation_instruction(self):
        guide = answer_system_prompt()
        self.assertIn("每条结论必须有对应证据", guide)
        self.assertIn("不得自行在 text 中", guide)
        self.assertNotIn("每条结论后用 [编号] 标注来源", guide)
        self.assertNotIn("请回答，并在每条结论后标注 [编号]", guide)


class IncludeTests(unittest.TestCase):
    def test_missing_partial_raises(self):
        with self.assertRaises(FileNotFoundError):
            P._expand("@@INCLUDE: nonexistent@@")

    def test_partial_not_loadable(self):
        with self.assertRaises(ValueError):
            P.load("domain")

    def test_unregistered_name_raises(self):
        with self.assertRaises(ValueError):
            P.load("no_such_prompt")

    def test_strict_marker_inline_not_expanded(self):
        text = "前缀 @@INCLUDE: domain@@ 后缀"
        self.assertEqual(P._expand(text), text)

    def test_strict_marker_uppercase_not_matched(self):
        text = "@@INCLUDE: Domain@@"
        self.assertEqual(P._expand(text), text)

    def test_strict_marker_whitespace_tolerated(self):
        out = P._expand("@@INCLUDE:  domain  @@")
        self.assertIn("领域为对公账户运营制度", out)

    def test_no_recursive_include(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "bad.md").write_text("@@INCLUDE: domain@@", encoding="utf-8")
            with mock.patch.object(P, "_PARTIAL_DIR", dp):
                with self.assertRaises(ValueError):
                    P._expand("@@INCLUDE: bad@@")


class CacheTests(unittest.TestCase):
    def test_same_content_same_object(self):
        self.assertIs(P.load("answer"), P.load("answer"))

    def test_partial_change_invalidates_cache(self):
        old = P.load("answer")
        orig = P._read_partial

        def fake(name):
            return "改动后的领域语境" if name == "domain" else orig(name)

        with mock.patch.object(P, "_read_partial", side_effect=fake):
            new = P.load("answer")
        self.assertIsNot(new, old)
        self.assertIn("改动后的领域语境", new.messages[0].prompt.template)
        self.assertIs(P.load("answer"), old)


class ShaTests(unittest.TestCase):
    def test_deterministic_and_format(self):
        sha = P.prompt_sha()
        self.assertEqual(sha, P.prompt_sha())
        self.assertEqual(len(sha), 8)
        int(sha, 16)

    def test_invariant_to_crlf(self):
        real = P.prompt_sha()
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "_partials").mkdir()
            for name in P.PROMPTS:
                txt = (P._DIR / f"{name}.md").read_text(encoding="utf-8")
                (dp / f"{name}.md").write_bytes(txt.replace("\n", "\r\n").encode("utf-8"))
            for p in P._PARTIAL_DIR.glob("*.md"):
                txt = p.read_text(encoding="utf-8")
                (dp / "_partials" / p.name).write_bytes(txt.replace("\n", "\r\n").encode("utf-8"))
            with (
                mock.patch.object(P, "_DIR", dp),
                mock.patch.object(P, "_PARTIAL_DIR", dp / "_partials"),
            ):
                self.assertEqual(P.prompt_sha(), real)


class ValidateTests(unittest.TestCase):
    def test_validate_passes(self):
        P.validate()

    def test_validate_catches_mismatch(self):
        with mock.patch.dict(P.PROMPTS, {"answer": P.PROMPTS["answer"] + ("bogus",)}):
            with self.assertRaises(ValueError):
                P.validate()


class SystemOnlyTests(unittest.TestCase):
    def test_missing_user_segment_is_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "_partials").mkdir()
            (dp / "answer.md").write_text("只有 system 段", encoding="utf-8")
            with (
                mock.patch.object(P, "_DIR", dp),
                mock.patch.object(P, "_PARTIAL_DIR", dp / "_partials"),
            ):
                tmpl = P.load("answer")
        self.assertEqual(len(tmpl.messages), 1)
        self.assertEqual(tmpl.messages[0].prompt.template, "只有 system 段")

    def test_empty_system_segment_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "_partials").mkdir()
            (dp / "answer.md").write_text("---USER---\n只有 user", encoding="utf-8")
            with (
                mock.patch.object(P, "_DIR", dp),
                mock.patch.object(P, "_PARTIAL_DIR", dp / "_partials"),
            ):
                with self.assertRaises(ValueError):
                    P.load("answer")


if __name__ == "__main__":
    unittest.main()
