"""加载层的清洗与元数据测试。

对应缺陷与风险：
1. 页眉横幅原按子串包含判定，「安澜银行」出现在正文句子里会整行被删；
2. `version` 正则只认 `V` 开头，`2025版` / `2025-03版` 抽不出来（21 份受影响）；
3. 标题取法、front matter 解析、表格判定没有单测，只有数据断言兜底。

全部用合成文本，不读语料文件、不连任何服务。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.infra import settings as C
from src.ingestion.loaders import (
    BANNER_RE,
    _split_front_matter,
    load_case_doc_ids,
    merge_wrapped_lines,
    normalize_status,
    parse_front_matter,
    parse_metadata,
    render_markdown,
    residual_counts,
    strip_metadata_block,
    strip_noise,
    title_is_valid,
    to_markdown_body,
    write_clean_diff,
    write_text_lf,
)


class BannerTests(unittest.TestCase):
    """页眉横幅只认整行，不能伤到正文里出现的行名。"""

    def test_matches_known_banner_lines(self) -> None:
        for line in (
            "安澜银行 · 对公账户运营制度",
            "安澜银行 · 对公账户运营资料",
            "安澜银行·对公账户运营制度",
            "内部操作资料 · 严禁以草稿或失效版本办理业务",
        ):
            self.assertTrue(BANNER_RE.match(line), line)

    def test_body_sentence_with_bank_name_is_not_banner(self) -> None:
        self.assertIsNone(BANNER_RE.match("安澜银行各分支机构应按本规程执行。"))


class StripNoiseTests(unittest.TestCase):
    """页码、页眉、页首编号与相邻重复行的删除。"""

    def test_removes_page_number_banner_and_doc_id(self) -> None:
        pages = ["全国工程款专用账户操作规程\n安澜银行 · 对公账户运营制度\nA01\n第 1 页\n正文甲。"]
        cleaned, removed = strip_noise(pages)
        self.assertIn("正文甲。", cleaned[0])
        self.assertNotIn("安澜银行", cleaned[0])
        self.assertNotIn("第 1 页", cleaned[0])
        self.assertNotIn("A01", cleaned[0])
        self.assertEqual(
            {reason for _, reason in removed}, {"页眉横幅", "页首独立编号", "页码正则"}
        )

    def test_keeps_body_line_containing_bank_name(self) -> None:
        """回归：子串判定会把这类正文整行删掉，且断言不报。"""
        pages = ["安澜银行各分支机构应按本规程执行。"]
        cleaned, removed = strip_noise(pages)
        self.assertIn("安澜银行各分支机构应按本规程执行。", cleaned[0])
        self.assertEqual(removed, [])

    def test_removes_consecutive_duplicate_lines(self) -> None:
        pages = ["标题行\n标题行\n正文。"]
        cleaned, removed = strip_noise(pages)
        self.assertEqual(cleaned[0], "标题行\n正文。")
        self.assertEqual(removed[0][1], "连续重复行")

    def test_consecutive_blank_lines_are_folded_not_counted_as_dedupe(self) -> None:
        pages = ["第一段。\n\n\n\n第二段。"]
        cleaned, removed = strip_noise(pages)
        self.assertEqual(cleaned[0], "第一段。\n\n第二段。")
        self.assertEqual(removed, [])


class MetadataBlockTests(unittest.TestCase):
    """正文里的元数据块删除，但保留「使用提示」等有语义的行。"""

    def test_removes_key_and_short_value(self) -> None:
        lines = [(1, "文件状态"), (1, "现行有效"), (1, "使用提示：本文件用于测试。")]
        out = strip_metadata_block(lines, "")
        texts = [text for _, text in out]
        self.assertNotIn("文件状态", texts)
        self.assertNotIn("现行有效", texts)
        self.assertIn("使用提示：本文件用于测试。", texts)

    def test_removes_title_lines_anywhere(self) -> None:
        lines = [(1, "测试规程"), (1, "正文。"), (2, "测试规程")]
        out = strip_metadata_block(lines, "测试规程")
        self.assertEqual([text for _, text in out], ["正文。"])

    def test_long_value_after_key_is_skipped(self) -> None:
        """值再长也按结构边界跳过，不能把长值当正文留在元数据块后。"""
        long_value = "这是一段超过二十个字并且明显属于元数据值的描述，用来确认结构边界。"
        out = strip_metadata_block([(1, "密级"), (1, long_value), (1, "一、目的")], "")
        self.assertEqual([text for _, text in out], ["一、目的"])


class ResidualTests(unittest.TestCase):
    """残留检查用独立模式，能抓住删除正则漏掉的变体写法。"""

    def test_clean_body_has_zero_residual(self) -> None:
        body = ["# 标题", "", "正文甲。", "<!-- page:1 -->"]
        self.assertEqual(residual_counts(body), {"banner": 0, "page": 0, "footer": 0, "meta": 0})

    def test_variants_are_counted(self) -> None:
        body = [
            "安澜银行—对公账户运营制度",
            "第 2 页 / 共 5 页",
            "—— 本页以下无正文 ——",
            "文件状态",
        ]
        counts = residual_counts(body)
        self.assertEqual(counts, {"banner": 1, "page": 1, "footer": 1, "meta": 1})


class WriteTextTests(unittest.TestCase):
    """写盘固定 UTF-8 + LF，Windows 下不产生 CRLF。"""

    def test_writes_lf_without_cr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.md"
            write_text_lf(path, "甲\n乙\n")
            self.assertNotIn(b"\r", path.read_bytes())
            self.assertEqual(path.read_text(encoding="utf-8"), "甲\n乙\n")


class MergeWrappedLinesTests(unittest.TestCase):
    """硬换行合并、列表另起、表格判定。"""

    def test_merges_paragraph_across_pages(self) -> None:
        out = merge_wrapped_lines([(1, "第一句，"), (2, "第二句。")])
        self.assertEqual(out, [(1, "第一句，第二句。")])

    def test_bullet_items_start_new_paragraphs(self) -> None:
        out = merge_wrapped_lines([(1, "1. 预受理：甲。"), (1, "2. 规则定位：乙。")])
        self.assertEqual([text for _, text in out], ["1. 预受理：甲。", "2. 规则定位：乙。"])

    def test_short_lines_block_is_treated_as_table(self) -> None:
        out = merge_wrapped_lines([(1, "甲"), (1, "乙"), (1, "丙"), (1, "丁")])
        self.assertEqual(out, [(1, "甲 乙 丙 丁")])


class MarkdownBodyTests(unittest.TestCase):
    """章节转 `##`、页码标记只在页变化处出现。"""

    def test_section_line_becomes_heading(self) -> None:
        body = to_markdown_body(["一、目的与制度定位\n正文甲。"])
        self.assertIn("## 一、目的与制度定位", body)

    def test_page_marker_once_per_page(self) -> None:
        body = to_markdown_body(["一、目的\n正文甲。", "二、范围\n正文乙。"])
        self.assertEqual(body.count("<!-- page:1 -->"), 1)
        self.assertEqual(body.count("<!-- page:2 -->"), 1)


class MetadataParseTests(unittest.TestCase):
    """元数据抽取：两种版本写法、status 归一、必填缺失即抛错。"""

    PAGE = (
        "全国工程款专用账户操作规程\n"
        "制度编号 A100 | 版本 2025版 | 文件状态 现行有效 | 生效日期 2026-02-01\n"
        "制定部门 总行运营管理部\n"
    )

    def test_extracts_year_style_version(self) -> None:
        meta = parse_metadata(self.PAGE, "A100")
        self.assertEqual(meta["version"], "2025版")
        self.assertEqual(meta["status"], "现行有效")
        self.assertEqual(meta["doc_title"], "全国工程款专用账户操作规程")

    def test_extracts_letter_style_version(self) -> None:
        page = (
            "测试规程标题\n制度编号 A01 | 版本号 | V2.0-DRAFT | "
            "文件状态 现行有效 | 生效日期 2025-01-01\n"
        )
        meta = parse_metadata(page, "A01")
        self.assertEqual(meta["version"], "V2.0-DRAFT")

    def test_missing_required_field_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_metadata("测试规程标题\n生效日期 2025-01-01\n", "A01")

    def test_unknown_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            normalize_status("待发布")


class StatusTests(unittest.TestCase):
    """三态归一与带限定语的写法。"""

    def test_normalizes_qualified_status(self) -> None:
        self.assertEqual(normalize_status("现行有效（历史替代说明）"), "现行有效")
        self.assertEqual(normalize_status("已废止"), "已废止")
        self.assertEqual(normalize_status("从未生效"), "征求意见稿/从未生效")


class TitleTests(unittest.TestCase):
    """标题合法性的三条判据。"""

    def test_accepts_real_title(self) -> None:
        self.assertTrue(title_is_valid("全国工程款专用账户操作规程"))

    def test_rejects_metadata_key(self) -> None:
        self.assertFalse(title_is_valid("文件状态"))

    def test_rejects_sentence_like_line(self) -> None:
        self.assertFalse(title_is_valid("本规程适用于全国分支机构办理的工程款专用账户。"))
        self.assertFalse(title_is_valid("短名"))
        self.assertFalse(title_is_valid("过长" * 25))


class FrontMatterTests(unittest.TestCase):
    """front matter 解析与渲染顺序。"""

    def test_parse_strips_quotes_and_ignores_missing(self) -> None:
        md = "---\ndoc_id: 'A01'\nversion: '2025版'\n---\n# 标题\n"
        fields = parse_front_matter(md)
        self.assertEqual(fields["doc_id"], "A01")
        self.assertEqual(fields["version"], "2025版")
        self.assertEqual(parse_front_matter("没有 front matter"), {})

    def test_render_skips_empty_and_keeps_order(self) -> None:
        md = render_markdown(
            {"doc_id": "A01", "doc_title": "测试规程", "status": "现行有效"}, "正文。"
        )
        self.assertTrue(md.startswith("---\ndoc_id: 'A01'"))
        self.assertNotIn("version:", md)
        self.assertIn("\n# 测试规程\n", md)

    def test_front_matter_line_boundary_preserves_inline_dashes(self) -> None:
        md = "---\ndoc_id: 'A01'\ndoc_title: '测试---规程'\n---\n# 标题\n正文。\n"
        fields, body = _split_front_matter(md)
        self.assertEqual(fields["doc_id"], "A01")
        self.assertEqual(fields["doc_title"], "测试---规程")
        self.assertEqual(body, "# 标题\n正文。")
        self.assertEqual(parse_front_matter("---\ndoc_id: 'A01'\n未闭合"), {})


class LoaderUtilitiesTests(unittest.TestCase):
    """清洗对照表格转义与用例表读取关闭。"""

    def test_write_clean_diff_escapes_pipes_and_backticks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "clean_diff"
            with patch.object(C, "CLEAN_DIFF", clean_dir):
                write_clean_diff("A01", [("甲 | `乙`", "连续重复行")], "前", "后")
            text = (clean_dir / "A01.md").read_text(encoding="utf-8")
            self.assertIn(r"| `甲 \| \`乙\`` | 连续重复行 |", text)

    def test_load_case_doc_ids_closes_workbook_and_skips_short_rows(self) -> None:
        ws = MagicMock()
        ws.iter_rows.return_value = iter(
            [
                ("id", "q", "a", "b", "c", "source"),
                ("Q1", "", "", "", "", "见 A01 与 A100"),
                ("Q2", "短行"),
            ]
        )
        wb = MagicMock()
        wb.sheetnames = ["Sheet1"]
        wb.__getitem__.return_value = ws
        with patch("src.ingestion.loaders.load_workbook", return_value=wb) as mock_load:
            ids = load_case_doc_ids()
        self.assertEqual(ids, {"A01", "A100"})
        mock_load.assert_called_once_with(C.CASES_XLSX, data_only=True, read_only=True)
        wb.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
