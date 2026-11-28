"""切分的溯源行号测试（H4）。

对应缺陷：read_md 剔除 `<!-- page:N -->` 行后，make_chunks 仍用
「首行行号 + 下标」推算绝对行号，导致 491 块中 391 块偏 1–3 行。
用合成 md，不依赖语料文件、不连任何服务。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.ingestion.chunking import make_chunks, read_md
from src.ingestion.contract import doc_sort_key

# 行号（1-based）：1..6 是 front matter，7 起是正文，9 是页标记
MD = """---
doc_id: A99
doc_title: 测试规程
status: 现行有效
version: V1.0
---
## 一、目的
{para_a}
<!-- page:2 -->
{para_b}
## 二、范围
{para_c}
"""


def _write(tmp: str, text: str) -> Path:
    p = Path(tmp) / "A99_测试规程.md"
    p.write_text(text, encoding="utf-8")
    return p


class ReadMdLineNumsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        # 每段足够长，避免被 merge_short 合并，便于逐块核对行号
        self.para = "制度条文内容。" * 30
        self.path = _write(
            self.tmp, MD.format(para_a=self.para, para_b=self.para, para_c=self.para)
        )

    def test_line_nums_skip_page_markers(self):
        _, body, pages, line_nums = read_md(self.path)
        # 正文 5 行，绝对行号 7,8,10,11,12（第 9 行是页标记，被剔除）
        self.assertEqual(len(body), 5)
        self.assertEqual(line_nums, [7, 8, 10, 11, 12])
        self.assertEqual(pages, [1, 1, 2, 2, 2])

    def test_line_nums_are_not_first_plus_index(self):
        """回归断言：旧实现会得到 [7,8,9,10,11]，第 3 行起全错。"""
        _, body, _, line_nums = read_md(self.path)
        naive = [line_nums[0] + i for i in range(len(body))]
        self.assertNotEqual(line_nums, naive)

    def test_no_page_markers_gives_contiguous_nums(self):
        p = _write(
            self.tmp,
            MD.format(para_a=self.para, para_b=self.para, para_c=self.para).replace(
                "<!-- page:2 -->\n", ""
            ),
        )
        _, body, _, line_nums = read_md(p)
        self.assertEqual(line_nums, list(range(7, 7 + len(body))))

    def test_chunk_lines_match_source(self):
        raw = self.path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        meta, body, pages, line_nums = read_md(self.path)
        chunks = make_chunks("A99", meta, body, pages, line_nums, "sha")
        self.assertTrue(chunks)
        for c in chunks:
            self.assertEqual(lines[c["line_start"] - 1], c["text"].splitlines()[0])
            self.assertEqual(lines[c["line_end"] - 1], c["text"].splitlines()[-1])
            self.assertLessEqual(c["line_start"], c["line_end"])


class DocSortKeyTests(unittest.TestCase):
    """M9：排序键对非规范文件名不得抛异常，合法名顺序必须与旧实现一致。

    后者是硬条件：`loaders` / `chunking` / `md_manifest_digest` 三处共用本键，
    合法文件名下的顺序一旦与旧实现不同，`md_manifest_sha256` 就会变，
    索引会把「代码改动」误判成「语料变化」并触发无谓重建。
    """

    def test_nonstandard_name_sorted_last(self):
        """旧实现在排序阶段就抛 ValueError（int('README'[1:])），报错与真因无关。"""
        paths = [Path("A10_a.pdf"), Path("README.pdf"), Path("A02_b.pdf")]
        got = [p.name for p in sorted(paths, key=doc_sort_key)]
        self.assertEqual(got, ["A02_b.pdf", "A10_a.pdf", "README.pdf"])

    def test_valid_names_keep_legacy_order(self):
        names = [f"A{i:02d}_x.pdf" for i in (1, 2, 10, 99)] + ["A100_y.pdf"]
        paths = [Path(n) for n in names]
        legacy = sorted(paths, key=lambda p: int(p.name.split("_")[0][1:]))
        new = sorted(paths, key=doc_sort_key)
        self.assertEqual([p.name for p in legacy], [p.name for p in new])


if __name__ == "__main__":
    unittest.main()
