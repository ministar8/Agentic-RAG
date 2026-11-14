"""assess 的 LLM 判据与扩覆盖干预：契约测试；全离线，用假模型与假工具。

测四类东西，都是这次改动的承重点：
1. **解析方向**：「不充分」不能被当成「充分」；解析不出/调用失败必须**放行**
   ——判据是优化项不是安全项，坏了不该让每题都白烧一次扩覆盖检索；
2. **分支选择**：有文档但判不足 → `expand`；无证据 → `rewrite`；
   已扩过仍不足 / 超限 → `generate`（降级）；
3. **参数透传**：assess 写的 `group_docs` 必须真的进到检索调用里，否则
   「扩覆盖」只是一句 trace 文案；
4. **默认不变**：heuristic 模式的行为与改造前完全一致，现有链路不受影响。
"""

from __future__ import annotations

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.infra.llm import LLMError
from src.workflow import graph

# `src.workflow.nodes` 包把节点函数直接导出（`nodes.assess` 是函数），
# 要 patch 模块级属性必须拿模块对象，不能 `from ... import assess`。
A = importlib.import_module("src.workflow.nodes.assess")


def _evidence(n: int, *, semantic: int = 2, docs: int = 2, status: str = "现行有效") -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "chunk_id": f"A0{i % docs + 1}#{i + 1:03d}",
                "doc_id": f"A0{i % docs + 1}",
                "doc_title": f"文档{i % docs + 1}",
                "section": "四、申请材料" if i else "一、目的与制度定位",
                "status": status,
                "version": "V1",
                "content": "正文" * 120,
                "score": 0.5 if i else 0.9,
                "hit_by": ["semantic"] if i < semantic else ["grouped"],
            }
        )
    return rows


def _pack(n: int = 5, **kw: object) -> dict:
    return {
        "query_status": "ok",
        "evidence": _evidence(n, **kw),
        "query": {},
        "stats": {},
    }


class _Model:
    """最小假模型：invoke 返回固定文本。"""

    def __init__(self, text: str) -> None:
        self.text = text

    def invoke(self, messages: object) -> SimpleNamespace:
        return SimpleNamespace(content=self.text)


class ParseVerdictTests(unittest.TestCase):
    def test_insufficient_not_read_as_sufficient(self):
        ok, _, parsed = A.parse_verdict("不充分\n缺少：材料清单")
        self.assertFalse(ok)
        self.assertTrue(parsed)

    def test_bare_insufficient(self):
        ok, _, parsed = A.parse_verdict("不足\n缺少：时限")
        self.assertFalse(ok)
        self.assertTrue(parsed)

    def test_sufficient(self):
        ok, _, parsed = A.parse_verdict("充分\n缺少：无")
        self.assertTrue(ok)
        self.assertTrue(parsed)

    def test_unparsable_fails_open(self):
        ok, detail, parsed = A.parse_verdict("这段输出不符合契约")
        self.assertTrue(ok, "判据输出无法解析时必须放行，不能误触发扩覆盖")
        self.assertFalse(parsed, "解析失败必须可被观测，不能静默")
        self.assertIn("无法解析", detail)

    def test_empty_fails_open(self):
        ok, _, parsed = A.parse_verdict("")
        self.assertTrue(ok)
        self.assertFalse(parsed)

    def test_leading_blank_lines_ignored(self):
        ok, _, parsed = A.parse_verdict("\n\n不足\n缺少：x")
        self.assertFalse(ok)
        self.assertTrue(parsed)

    # ── 回归：真模型不按契约走时，判据不得静默失效 ──
    def test_markdown_code_block_is_parsed(self):
        """旧实现只认裸首行，``` 包裹时静默判「充分」，判据形同虚设。"""
        ok, _, parsed = A.parse_verdict("```\n不足\n缺少：材料\n```")
        self.assertFalse(ok)
        self.assertTrue(parsed)

    def test_bold_and_label_prefixes(self):
        for text in ("**不足**\n缺少：材料", "判定：不足\n缺少：x", "> 不足"):
            with self.subTest(text=text):
                ok, _, parsed = A.parse_verdict(text)
                self.assertFalse(ok)
                self.assertTrue(parsed)

    def test_full_reason_preserved_for_attribution(self):
        """判据理由必须进 trace/报告，不能只剩「不足」两个字。"""
        _, detail, _ = A.parse_verdict(
            "不足\n缺少：开立基本存款账户的申请材料清单\n理由：证据只有适用范围与职责分工"
        )
        self.assertIn("缺少", detail)
        self.assertIn("申请材料清单", detail)
        self.assertIn("理由", detail)

    def test_reason_line_does_not_override_verdict(self):
        """理由里出现「充分」字样不得翻转结论。"""
        ok, _, parsed = A.parse_verdict("充分\n缺少：无\n理由：材料充分列示")
        self.assertTrue(ok)
        self.assertTrue(parsed)


class LlmAssessTests(unittest.TestCase):
    def _assess(
        self,
        pack: dict | None,
        text: str = "充分\n缺少：无",
        *,
        attempts: int = 1,
        group_docs: int | None = None,
        max_attempts: int = 2,
        mode: str = "llm",
    ) -> dict:
        with patch.object(A, "get_chat_model", return_value=_Model(text)):
            return A.assess(
                {
                    "pack": pack,
                    "attempts": attempts,
                    "question": "开立基本户需要什么材料",
                    "tried": ["开立基本户需要什么材料"],
                    "group_docs": group_docs,
                },
                {"configurable": {"max_attempts": max_attempts, "assess_mode": mode}},
            )

    def test_insufficient_with_evidence_expands(self):
        out = self._assess(_pack(8), "不足\n缺少：材料清单")
        self.assertEqual(out["decision"], "expand")
        self.assertEqual(out["group_docs"], A.EXPAND_GROUP_DOCS)
        self.assertFalse(out["verdict"]["sufficient"])

    def test_insufficient_without_evidence_rewrites(self):
        out = self._assess(_pack(0), "不足\n缺少：材料清单")
        self.assertEqual(out["decision"], "rewrite")
        self.assertNotIn("group_docs", out, "没有文档可展开时不该写 group_docs")

    def test_already_expanded_degrades(self):
        out = self._assess(_pack(8), "不足\n缺少：材料清单", group_docs=A.EXPAND_GROUP_DOCS)
        self.assertEqual(out["decision"], "generate")
        self.assertIn("仍不足", out["verdict"]["reason"] + out["trace"][0]["reason"])

    def test_over_attempt_limit_degrades(self):
        out = self._assess(_pack(8), "不足\n缺少：材料清单", attempts=2, max_attempts=2)
        self.assertEqual(out["decision"], "generate")

    def test_sufficient_goes_to_generate(self):
        out = self._assess(_pack(8), "充分\n缺少：无")
        self.assertEqual(out["decision"], "generate")
        self.assertTrue(out["verdict"]["sufficient"])

    def test_judge_failure_fails_open_with_error(self):
        with patch.object(A, "get_chat_model", side_effect=LLMError("模型不可用")):
            out = A.assess(
                {"pack": _pack(8), "attempts": 1, "question": "q", "tried": ["q"]},
                {"configurable": {"max_attempts": 2, "assess_mode": "llm"}},
            )
        self.assertEqual(out["decision"], "generate", "判据故障必须放行，不能扩覆盖重试")
        self.assertTrue(out["verdict"]["sufficient"])
        self.assertEqual(out["errors"][0]["type"], "LLMError")

    def test_non_llm_error_also_fails_open(self):
        """回归：旧实现只捕 LLMError，裸 ValueError / 超时会让整轮问答崩掉。"""
        with patch.object(A, "get_chat_model", side_effect=ValueError("厂商 SDK 异常")):
            out = A.assess(
                {"pack": _pack(8), "attempts": 1, "question": "q", "tried": ["q"]},
                {"configurable": {"max_attempts": 2, "assess_mode": "llm"}},
            )
        self.assertEqual(out["decision"], "generate")
        self.assertTrue(out["verdict"]["sufficient"])
        self.assertEqual(out["errors"][0]["type"], "ValueError")

    def test_unparsable_output_is_observable(self):
        """回归：解析失败不能静默，必须留一条 VerdictParseError。"""
        out = self._assess(_pack(8), "```json\n{}\n```")
        self.assertEqual(out["decision"], "generate")
        self.assertTrue(out["verdict"]["sufficient"])
        self.assertEqual(out["errors"][0]["type"], "VerdictParseError")

    def test_verdict_fields_consistent_on_all_branches(self):
        """回归：早退与 heuristic 分支少了 judge，下游按 key 归因会 KeyError。

        键集合写死、不从某个分支现取：否则所有分支一起漏掉 judge 时测试照样绿。
        必须覆盖 heuristic 两条——**默认模式走的是它们**，只测 llm 分支照不出缺陷。
        """
        expected = {"sufficient", "reason", "signals", "judge", "mode"}
        cases = [
            ("llm_sufficient", _pack(8), "llm", "充分\n缺少：无"),
            ("llm_insufficient", _pack(8), "llm", "不足\n缺少：材料清单"),
            ("no_evidence", _pack(0), "llm", "充分\n缺少：无"),
            ("semantic_miss", _pack(5, semantic=0), "heuristic", "充分\n缺少：无"),
            ("evidence_ok", _pack(5), "heuristic", "充分\n缺少：无"),
            ("empty_query", {**_pack(0), "query_status": "empty_query"}, "llm", "充分\n缺少：无"),
            ("retrieval_error", None, "llm", "充分\n缺少：无"),
        ]
        for name, pack, mode, text in cases:
            with self.subTest(branch=name):
                v = self._assess(pack, text, mode=mode)["verdict"]
                self.assertEqual(set(v), expected)

    def test_explicit_empty_mode_is_exposed(self):
        """回归：`or` 兜底会把显式空串静默换成默认。"""
        with self.assertRaises(ValueError):
            A.assess(
                {"pack": _pack(8), "attempts": 1, "question": "q", "tried": ["q"]},
                {"configurable": {"max_attempts": 2, "assess_mode": ""}},
            )

    def test_judge_detail_keeps_full_reason(self):
        out = self._assess(_pack(8), "不足\n缺少：申请材料清单\n理由：证据只有通用条款")
        self.assertIn("申请材料清单", out["verdict"]["judge"])

    def test_heuristic_mode_unchanged(self):
        out = self._assess(_pack(5), "不足\n缺少：x", mode="heuristic")
        self.assertEqual(out["decision"], "generate", "heuristic 下语义路有命中即放行")

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            self._assess(_pack(5), mode="magic")

    def test_judge_sees_evidence_and_question(self):
        seen: list[str] = []

        class _Spy(_Model):
            def invoke(self, messages: object) -> SimpleNamespace:
                seen.append("\n".join(str(m.content) for m in messages))  # type: ignore[attr-defined]
                return SimpleNamespace(content="充分\n缺少：无")

        with patch.object(A, "get_chat_model", return_value=_Spy("")):
            A.assess(
                {"pack": _pack(3), "attempts": 1, "question": "开立基本户要什么材料"},
                {"configurable": {"max_attempts": 2, "assess_mode": "llm"}},
            )
        self.assertTrue(seen)
        self.assertIn("开立基本户要什么材料", seen[0])
        self.assertIn("文档1", seen[0], "证据标题必须进判据提示词")
        self.assertIn("现行有效", seen[0], "效力标记必须进判据提示词")


class RetrievePassthroughTests(unittest.TestCase):
    def test_group_docs_forwarded(self):
        calls: list[dict] = []

        class _Tool:
            def invoke(self, args: dict) -> dict:
                calls.append(args)
                return {"query_status": "ok", "evidence": [], "sources": [], "stats": {}}

        with patch("src.workflow.nodes.retrieve.rag_search", _Tool()):
            graph.nodes.retrieve({"query": "q", "attempts": 0, "group_docs": 4})
        self.assertEqual(calls[0]["group_docs"], 4)

    def test_none_omitted_from_call(self):
        calls: list[dict] = []

        class _Tool:
            def invoke(self, args: dict) -> dict:
                calls.append(args)
                return {"query_status": "ok", "evidence": [], "sources": [], "stats": {}}

        with patch("src.workflow.nodes.retrieve.rag_search", _Tool()):
            graph.nodes.retrieve({"query": "q", "attempts": 0})
        self.assertNotIn("group_docs", calls[0], "None 表示跟随产品默认，不该显式传参")


class GraphExpandTests(unittest.TestCase):
    """端到端：判据判不足后，图必须真的用更大的 group_docs 再检索一次。"""

    def test_expand_rechecks_with_larger_group(self):
        seen: list[object] = []
        base = {"query_status": "ok", "sources": ["A01", "A02"], "stats": {}}
        packs = [
            {**base, "evidence": _evidence(4)},
            {**base, "evidence": _evidence(8)},
        ]

        class _Tool:
            def invoke(self, args: dict) -> dict:
                seen.append(args.get("group_docs"))
                return packs[min(len(seen) - 1, len(packs) - 1)]

        models = iter([_Model("不足\n缺少：材料清单"), _Model("充分\n缺少：无")])
        with (
            patch("src.workflow.nodes.retrieve.rag_search", _Tool()),
            patch("src.workflow.nodes.assess.get_chat_model", lambda *a, **k: next(models)),
        ):
            out = graph.run("开立基本户需要什么材料", assess_mode="llm")

        self.assertEqual(seen, [None, A.EXPAND_GROUP_DOCS], "第二次检索必须带扩大的 group_docs")
        self.assertEqual(out["attempts"], 2)
        expanded = [e for e in out["trace"] if e["node"] == "assess"]
        self.assertEqual(len(expanded), 2, "判据应执行两次：扩覆盖前一次、扩覆盖后一次")

    def test_rewrite_path_still_reachable(self):
        """无证据时仍走改写：扩覆盖不能把入口失败的补救路径吞掉。"""
        empty = {"query_status": "ok", "evidence": [], "sources": [], "stats": {}}
        rich = {"query_status": "ok", "evidence": _evidence(6), "sources": ["A01"], "stats": {}}
        calls: list[str] = []

        class _Tool:
            def invoke(self, args: dict) -> dict:
                calls.append(args["query"])
                return empty if len(calls) == 1 else rich

        with patch("src.workflow.nodes.retrieve.rag_search", _Tool()):
            out = graph.run("对公户要啥", assess_mode="llm", max_attempts=3)

        self.assertGreaterEqual(len(calls), 2)
        self.assertNotEqual(calls[0], calls[1], "第二步应是改写后的查询，不是同查询重检")
        nodes_seen = [e["node"] for e in out["trace"]]
        self.assertIn("rewrite", nodes_seen)


class NodeRobustnessTests(unittest.TestCase):
    """回归：模型返回非 str content 时，节点不该抛 AttributeError。"""

    def test_rewrite_clean_query_accepts_non_string(self):
        import importlib

        R = importlib.import_module("src.workflow.nodes.rewrite")
        self.assertEqual(R._clean_query(None), "")
        self.assertTrue(R._clean_query(["开户 材料"]))  # 不抛异常即可

    def test_generate_handles_non_string_content(self):
        import importlib

        G = importlib.import_module("src.workflow.nodes.generate")

        class _M:
            def invoke(self, messages: object) -> SimpleNamespace:
                return SimpleNamespace(content=None)

        with patch.object(G, "get_chat_model", return_value=_M()):
            out = G.generate(
                {"pack": _pack(2), "verdict": {"sufficient": True}, "question": "q"},
                {},
            )
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["answer"], "")


if __name__ == "__main__":
    unittest.main()
