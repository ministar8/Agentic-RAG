"""切分的溯源行号测试（H4）。

对应缺陷：read_md 剔除 `<!-- page:N -->` 行后，make_chunks 仍用
「首行行号 + 下标」推算绝对行号，导致 491 块中 391 块偏 1–3 行。
用合成 md，不依赖语料文件、不连任何服务。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import NotRequired, get_origin, get_type_hints
from unittest.mock import patch

from src.infra import settings as C
from src.ingestion import chunking, contract
from src.ingestion.chunking import make_chunks, mark_duplicates, read_md
from src.ingestion.contract import ChunkDataError, doc_sort_key, load_chunks, validate_chunks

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


class ChunkContractTests(unittest.TestCase):
    """chunks.jsonl 在文件边界拒绝结构错误，不泄露底层解析异常。"""

    @staticmethod
    def _meta(n_docs: int = 1, n_chunks: int = 1) -> dict:
        return {
            "_type": "meta",
            "n_docs": n_docs,
            "n_chunks": n_chunks,
            "md_manifest_sha256": "a" * 64,
        }

    @staticmethod
    def _chunk() -> dict:
        return {
            "chunk_id": "A01#001",
            "doc_id": "A01",
            "doc_title": "测试规程",
            "status": "现行有效",
            "section": "一、目的",
            "section_span": [],
            "text": "这是测试正文。",
            "char_len": 7,
            "page_start": 1,
            "line_start": 7,
            "line_end": 7,
            "source_md_sha256": "b" * 64,
            "dup_group": "",
            "is_template": False,
        }

    def test_accepts_valid_contract(self) -> None:
        validate_chunks(self._meta(), [self._chunk()])

    def test_rejects_non_object_meta(self) -> None:
        with self.assertRaises(ChunkDataError):
            validate_chunks([], [self._chunk()])

    def test_rejects_unhashable_chunk_id(self) -> None:
        chunk = self._chunk()
        chunk["chunk_id"] = []
        with self.assertRaises(ChunkDataError):
            validate_chunks(self._meta(), [chunk])

    def test_requires_line_provenance(self) -> None:
        chunk = self._chunk()
        del chunk["line_start"]
        with self.assertRaises(ChunkDataError):
            validate_chunks(self._meta(), [chunk])

    def test_rejects_non_positive_page(self) -> None:
        chunk = self._chunk()
        chunk["page_start"] = 0
        with self.assertRaises(ChunkDataError):
            validate_chunks(self._meta(), [chunk])

    def test_meta_doc_count_matches_unique_docs(self) -> None:
        with self.assertRaises(ChunkDataError):
            validate_chunks(self._meta(n_docs=2), [self._chunk()])

    def test_load_wraps_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text("{broken\n", encoding="utf-8")
            with patch.object(C, "CHUNKS", path), self.assertRaises(ChunkDataError):
                load_chunks()

    def test_load_wraps_non_object_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text("[]\n", encoding="utf-8")
            with patch.object(C, "CHUNKS", path), self.assertRaises(ChunkDataError):
                load_chunks()

    def test_load_reports_actual_line_number_after_blank_lines(self) -> None:
        bad = self._chunk()
        bad["page_start"] = 0
        lines = [
            json.dumps(self._meta(n_docs=1, n_chunks=1), ensure_ascii=False),
            "",
            "   ",
            json.dumps(bad, ensure_ascii=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with patch.object(C, "CHUNKS", path), self.assertRaises(ChunkDataError) as ctx:
                load_chunks()
        self.assertIn("第 4 行", str(ctx.exception))

    def test_missing_meta_fields_do_not_duplicate_type_errors(self) -> None:
        with self.assertRaises(ChunkDataError) as ctx:
            validate_chunks({"_type": "meta"}, [self._chunk()])
        msg = str(ctx.exception)
        self.assertIn("（1 项）", msg)
        self.assertIn("meta 缺字段", msg)
        self.assertNotIn("meta.n_docs 不是非负整数", msg)
        self.assertNotIn("meta.n_chunks 不是非负整数", msg)
        self.assertNotIn("meta.md_manifest_sha256 不是", msg)

    def test_error_truncation_count_excludes_ellipsis_and_only_marks_remaining(self) -> None:
        def _bad_chunk(idx: int) -> dict:
            c = self._chunk()
            c["chunk_id"] = f"A01#{idx:03d}"
            c["page_start"] = 0
            return c

        # 恰好 8 行各错 1 项：后面无剩余行，不应误印省略提示，项数仍为 8。
        eight = [_bad_chunk(i) for i in range(1, 9)]
        with self.assertRaises(ChunkDataError) as ctx8:
            validate_chunks(self._meta(n_docs=1, n_chunks=8), eight)
        self.assertIn("（8 项）", str(ctx8.exception))
        self.assertNotIn("后续错误省略", str(ctx8.exception))

        # 10 行各错 1 项：第 8 行触发截断，提示省略，但项数仍为 8 而非 9。
        ten = [_bad_chunk(i) for i in range(1, 11)]
        with self.assertRaises(ChunkDataError) as ctx10:
            validate_chunks(self._meta(n_docs=1, n_chunks=10), ten)
        self.assertIn("（8 项）", str(ctx10.exception))
        self.assertIn("后续错误省略", str(ctx10.exception))

    def test_chunk_record_typeddict_matches_validation_constants(self) -> None:
        hints = get_type_hints(contract.ChunkRecord, include_extras=True)
        optional = {k for k, tp in hints.items() if get_origin(tp) is NotRequired}
        required = set(hints) - optional
        self.assertEqual(set(contract.REQUIRED_FIELDS), required)
        self.assertEqual(set(contract._OPTIONAL_STRING_FIELDS), optional)
        covered_required = (
            set(contract._STRING_FIELDS)
            | set(contract._POSITIVE_INT_FIELDS)
            | {"section_span", "char_len", "is_template"}
        )
        self.assertEqual(covered_required, set(contract.REQUIRED_FIELDS))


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


class DuplicateAndMainGuardTests(unittest.TestCase):
    """近重复聚类统计一致性与空切块门禁防护。"""

    @staticmethod
    def _chunk(doc_id: str, idx: int, text: str) -> contract.ChunkRecord:
        return {
            "chunk_id": f"{doc_id}#{idx:03d}",
            "doc_id": doc_id,
            "doc_title": "测试规程",
            "status": "现行有效",
            "section": "一、目的",
            "section_span": [],
            "text": text,
            "char_len": len(text),
            "page_start": 1,
            "line_start": 7,
            "line_end": 7,
            "source_md_sha256": "a" * 64,
            "dup_group": "",
            "is_template": False,
        }

    def test_mark_duplicates_counts_pairs_and_template_threshold(self) -> None:
        tpl_text = "本制度适用于对公账户开立与变更操作全流程管理规范。"
        ver_text = "工程款专用账户监管协议审核与资金拨付细则要求说明。"
        uniq_text = "完全独立的条款内容，不与其他文档共享连续短语片段。"
        chunks = [
            *(self._chunk(f"A{i:02d}", 1, tpl_text) for i in range(1, 6)),
            self._chunk("A10", 1, ver_text),
            self._chunk("A11", 1, ver_text),
            self._chunk("A12", 1, uniq_text),
        ]
        stats = mark_duplicates(chunks)
        # 5 块模板组形成 C(5,2)=10 对，2 块版本组形成 1 对，共 11 对。
        self.assertEqual(stats, {"pairs": 11, "groups": 2, "blocks": 7, "templates": 5})
        self.assertTrue(all(c["is_template"] for c in chunks[:5]))
        self.assertTrue(all(c["dup_group"] and not c["is_template"] for c in chunks[5:7]))
        self.assertEqual(chunks[7]["dup_group"], "")
        self.assertFalse(chunks[7]["is_template"])

    def test_main_returns_1_without_crashing_when_all_md_bodies_are_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_dir = Path(tmp) / "documents"
            md_dir.mkdir()
            (md_dir / "A01_空正文.md").write_text(
                "---\ndoc_id: 'A01'\nstatus: '现行有效'\n---\n\n", encoding="utf-8"
            )
            chunks_path = Path(tmp) / "chunks.jsonl"
            with (
                patch.object(C, "MD_DIR", md_dir),
                patch.object(C, "CHUNKS", chunks_path),
                patch("builtins.print"),
            ):
                rc = chunking.main()
            self.assertEqual(rc, 1)
            self.assertFalse(chunks_path.exists())


if __name__ == "__main__":
    unittest.main()
