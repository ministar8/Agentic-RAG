"""提示词体系测试（docs/04）：渲染回归 + 契约 + INCLUDE + 三项加固 + 降级语义。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import prompts as P
from src.agents.prompt import TOOL_GUIDE_VERSION, answer_system_prompt


class RenderTests(unittest.TestCase):
    def test_registry_all_render_and_contract(self):
        for name, variables in P.PROMPTS.items():
            tmpl = P.load(name)
            self.assertEqual(tuple(sorted(tmpl.input_variables)), tuple(sorted(variables)))
            msgs = tmpl.format_messages(**{v: "x" for v in variables})
            self.assertEqual(len(msgs), 2)
            self.assertTrue(all(isinstance(m.content, str) for m in msgs))

    def test_contract_mismatch_raises(self):
        with mock.patch.dict(P.PROMPTS, {"answer": P.PROMPTS["answer"] + ("bogus",)}):
            with self.assertRaises(ValueError):
                P.load("answer")

    def test_include_expanded(self):
        system = P.load("rewrite").messages[0].prompt.template
        self.assertIn("领域为对公账户运营制度", system)
        self.assertIn("不得作为事实来源", system)
        self.assertNotIn("@@INCLUDE", system)

    def test_stub_detection_phrase_preserved(self):
        system = P.load("rewrite").messages[0].prompt.template
        self.assertIn("任务：改写查询", system)
        answer_system = P.load("answer").messages[0].prompt.template
        self.assertNotIn("任务：改写查询", answer_system)


class ToolGuideTests(unittest.TestCase):
    def test_multi_region_query_constraints_are_present(self):
        guide = answer_system_prompt()
        self.assertIn("全部显式地域", guide)
        self.assertIn("多地比较首次查询就要覆盖所有地域", guide)
        self.assertEqual(TOOL_GUIDE_VERSION, "2026-11-29.3")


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
        self.assertIs(P.load("rewrite"), P.load("rewrite"))

    def test_partial_change_invalidates_cache(self):
        old = P.load("rewrite")
        orig = P._read_partial

        def fake(name):
            return "改动后的领域语境" if name == "domain" else orig(name)

        with mock.patch.object(P, "_read_partial", side_effect=fake):
            new = P.load("rewrite")
        self.assertIsNot(new, old)
        self.assertIn("改动后的领域语境", new.messages[0].prompt.template)
        self.assertIs(P.load("rewrite"), old)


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
        with mock.patch.dict(P.PROMPTS, {"rewrite": P.PROMPTS["rewrite"] + ("bogus",)}):
            with self.assertRaises(ValueError):
                P.validate()


class DegradedRenderTests(unittest.TestCase):
    def _user(self, **kw):
        base = dict(question="问", history="（无）", evidence="[1] 证据内容")
        base.update(kw)
        return P.load("answer").format_messages(**base)[-1].content

    def test_non_degraded_no_stray_blank(self):
        user = self._user(degraded_note="")
        self.assertTrue(user.endswith("。"))
        self.assertNotIn("\n\n\n", user)
        self.assertEqual(user, user.rstrip())

    def test_degraded_separated(self):
        note = "\n\n" + P.partial("degraded")
        user = self._user(degraded_note=note)
        self.assertIn("\n\n注意：本轮检索证据不足", user)
        self.assertNotIn("\n\n\n", user)
        self.assertEqual(user, user.rstrip())

    def test_empty_history_render(self):
        user = self._user(history="（无）", degraded_note="")
        self.assertIn("（无）", user)
        self.assertNotIn("\n\n\n", user)


if __name__ == "__main__":
    unittest.main()
