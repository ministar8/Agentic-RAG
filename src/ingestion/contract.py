"""`chunks.jsonl` 的数据契约：字段定义、文档排序键、指纹计算与读写校验。

首行为产物元数据（`_type: "meta"`），其后每行一个块。增删块字段须同步更新
`indexer` 与 `vectorstore` 的 payload 映射。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, TypeGuard, cast

from src.infra import settings as C


class ChunkParams(TypedDict):
    """切块参数快照；只用于溯源，不参与检索。"""

    target: int
    max: int
    hard_max: int
    min: int
    boundary: str


class ChunksMeta(TypedDict):
    """chunks.jsonl 首行的产物级元数据。"""

    _type: Literal["meta"]
    n_docs: int
    n_chunks: int
    md_manifest_sha256: str
    params: NotRequired[ChunkParams]
    chunker_version: NotRequired[str]


class ChunkRecord(TypedDict):
    """切分与建库之间唯一的块级交接契约。"""

    chunk_id: str
    doc_id: str
    doc_title: str
    status: str
    version: NotRequired[str]
    effective_date: NotRequired[str]
    expire_date: NotRequired[str]
    family: NotRequired[str]
    role: NotRequired[str]
    section: str
    section_span: list[str]
    text: str
    char_len: int
    page_start: int
    line_start: int
    line_end: int
    source_md_sha256: str
    dup_group: str
    is_template: bool


# meta 必填项：文档数、块数与语料指纹（供 indexer 判断语料是否过期）。
REQUIRED_META = ("n_docs", "n_chunks", "md_manifest_sha256")
# 块级必填字段：正文与口径、重复标记及原文溯源信息。
REQUIRED_FIELDS = (
    "chunk_id",
    "doc_id",
    "doc_title",
    "status",
    "section",
    "section_span",
    "text",
    "char_len",
    "page_start",
    "line_start",
    "line_end",
    "source_md_sha256",
    "dup_group",
    "is_template",
)


class ChunkDataError(RuntimeError):
    """`chunks.jsonl` 违反数据契约（字段缺失、类型错误、数量或值自相矛盾等）。"""


# 语料文件名统一以「A + 2~3 位序号」打头，序号决定文档顺序与编号前缀。
DOC_PREFIX_RE = re.compile(r"^(A\d{2,3})_")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# 命名不规范文件的哨兵序号，确保其排在末尾而不打乱既有顺序。
_UNSORTABLE = 10**6


def doc_sort_key(path: Path) -> tuple[int, str]:
    r"""按文件名前缀里的文档序号排序（`A01_…` 排在 `A100_…` 之前）。

    Args:
        path: 待排序文件路径，期望匹配 `A\d{2,3}_` 前缀。

    Returns:
        `(序号, 文件名)`；前缀不匹配时序号为 `_UNSORTABLE`。
    """
    m = DOC_PREFIX_RE.match(path.name)
    return (int(m.group(1)[1:]) if m else _UNSORTABLE, path.name)


def sha256_of(path: Path) -> str:
    """按 1 MiB 分块读取二进制文件并计算 SHA-256 摘要。

    Args:
        path: 目标文件路径。

    Returns:
        64 位小写十六进制摘要。
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """对文本按固定 UTF-8 编码计算 SHA-256，保证跨平台指纹一致。

    Args:
        text: 待哈希文本。

    Returns:
        64 位小写十六进制摘要。
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_text_file(path: Path) -> str:
    """规范化换行符（CRLF/CR → LF）后计算文本文件 SHA-256，避免 Git 换行转换导致指纹漂移。

    Args:
        path: UTF-8 文本文件路径。

    Returns:
        64 位小写十六进制摘要。
    """
    return sha256_text(path.read_text(encoding="utf-8"))


def md_manifest_digest() -> str:
    """计算 `documents/*.md` 的有序语料总指纹。

    逐文件取规范化文本摘要并按 `doc_sort_key` 顺序拼接后再取摘要；增删、改内容或
    顺序变化均会改变指纹。仅改名且顺序不变时指纹不变。

    Returns:
        64 位小写十六进制摘要；目录为空时返回空串的摘要。
    """
    files = sorted(C.MD_DIR.glob("*.md"), key=doc_sort_key)
    return sha256_text("".join(sha256_text_file(p) for p in files))


_STRING_FIELDS = (
    "chunk_id",
    "doc_id",
    "doc_title",
    "status",
    "section",
    "text",
    "source_md_sha256",
    "dup_group",
)
_OPTIONAL_STRING_FIELDS = ("version", "effective_date", "expire_date", "family", "role")
_POSITIVE_INT_FIELDS = ("page_start", "line_start", "line_end")


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_chunks(
    meta: object,
    chunks: Sequence[object],
    *,
    line_numbers: Sequence[int] | None = None,
) -> None:
    """校验 meta 与块列表是否满足结构与类型契约。

    仅校验结构、类型与字段自洽（必填字段、块数/文档数、chunk_id 唯一、char_len、
    溯源字段合法）；业务口径校验由 `loaders` 与 `chunking` 各自负责。

    Args:
        meta: 首行解析出的元数据对象。
        chunks: 其余各行解析出的块对象序列。
        line_numbers: 可选的原始文件行号序列（与 `chunks` 等长）；未传时从 2 起算。

    Raises:
        ValueError: `line_numbers` 长度与 `chunks` 不一致。
        ChunkDataError: 校验失败，汇总前 8 条问题并附文件行号。
    """
    if not isinstance(meta, dict):
        raise ChunkDataError(f"{C.CHUNKS} 首行不是 JSON 对象")

    resolved_lines: Sequence[int] = (
        range(2, len(chunks) + 2) if line_numbers is None else line_numbers
    )
    if len(resolved_lines) != len(chunks):
        raise ValueError("line_numbers 与 chunks 长度不一致")

    errors: list[str] = []
    missing_meta = [k for k in REQUIRED_META if k not in meta]
    if missing_meta:
        errors.append(f"meta 缺字段 {missing_meta}")
    if meta.get("_type") != "meta":
        errors.append("meta._type 不是 meta")

    declared_docs: int | None = None
    if "n_docs" in meta:
        raw_docs = meta["n_docs"]
        if _is_int(raw_docs) and raw_docs >= 0:
            declared_docs = raw_docs
        else:
            errors.append("meta.n_docs 不是非负整数")

    if "n_chunks" in meta:
        declared = meta["n_chunks"]
        if not _is_int(declared) or declared < 0:
            errors.append("meta.n_chunks 不是非负整数")
        elif declared != len(chunks):
            errors.append(f"meta.n_chunks={declared}，实际 {len(chunks)} 块")

    if "md_manifest_sha256" in meta:
        manifest = meta["md_manifest_sha256"]
        if not isinstance(manifest, str) or not _SHA256_RE.fullmatch(manifest):
            errors.append("meta.md_manifest_sha256 不是 64 位小写十六进制摘要")
    if "params" in meta and not isinstance(meta["params"], dict):
        errors.append("meta.params 不是对象")
    if "chunker_version" in meta and not isinstance(meta["chunker_version"], str):
        errors.append("meta.chunker_version 不是字符串")

    seen: set[str] = set()
    doc_ids: set[str] = set()
    truncated = False
    total = len(chunks)
    for idx, (lineno, c) in enumerate(zip(resolved_lines, chunks, strict=True), start=1):
        if not isinstance(c, dict):
            errors.append(f"第 {lineno} 行不是对象")
            continue

        missing = [k for k in REQUIRED_FIELDS if k not in c]
        if missing:
            errors.append(f"第 {lineno} 行缺字段 {missing}")
            continue

        bad_types = [field for field in _STRING_FIELDS if not isinstance(c[field], str)]
        bad_types.extend(
            field
            for field in _OPTIONAL_STRING_FIELDS
            if field in c and not isinstance(c[field], str)
        )
        if bad_types:
            errors.append(f"第 {lineno} 行字段类型错误 {bad_types}")
            continue

        cid = c["chunk_id"]
        doc_id = c["doc_id"]
        if not cid.strip():
            errors.append(f"第 {lineno} 行 chunk_id 为空")
        elif cid in seen:
            errors.append(f"第 {lineno} 行 chunk_id 重复：{cid}")
        else:
            seen.add(cid)
        if not doc_id.strip():
            errors.append(f"第 {lineno} 行 doc_id 为空")
        else:
            doc_ids.add(doc_id)

        text = c["text"]
        if not text.strip():
            errors.append(f"第 {lineno} 行 text 为空")
        elif not _is_int(c["char_len"]) or c["char_len"] != len(text):
            errors.append(f"第 {lineno} 行 char_len={c['char_len']} != len(text)={len(text)}")

        span = c["section_span"]
        if not isinstance(span, list) or not all(isinstance(name, str) for name in span):
            errors.append(f"第 {lineno} 行 section_span 不是字符串数组")
        if not isinstance(c["is_template"], bool):
            errors.append(f"第 {lineno} 行 is_template 不是布尔值")
        if not _SHA256_RE.fullmatch(c["source_md_sha256"]):
            errors.append(f"第 {lineno} 行 source_md_sha256 不是合法摘要")

        bad_ints = [
            field for field in _POSITIVE_INT_FIELDS if not _is_int(c[field]) or c[field] < 1
        ]
        if bad_ints:
            errors.append(f"第 {lineno} 行页码/行号不是正整数 {bad_ints}")
        elif c["line_end"] < c["line_start"]:
            errors.append(f"第 {lineno} 行 line_end 小于 line_start")

        # 最多收集 8 条错误，避免系统性故障刷屏。
        if len(errors) >= 8:
            truncated = idx < total
            break

    if declared_docs is not None and not errors and declared_docs != len(doc_ids):
        errors.append(f"meta.n_docs={declared_docs}，实际唯一 doc_id {len(doc_ids)}")

    if errors:
        detail = list(errors)
        if truncated:
            detail.append("……后续错误省略")
        raise ChunkDataError(
            f"{C.CHUNKS} 数据契约校验失败（{len(errors)} 项）：\n  - " + "\n  - ".join(detail)
        )


def load_chunks() -> tuple[ChunksMeta, list[ChunkRecord]]:
    """读取并校验 `chunks.jsonl`，返回 `(meta, chunks)`。

    Returns:
        `(meta, chunks)` 元组，块顺序与文件写入顺序一致。

    Raises:
        ChunkDataError: 文件为空、首行非 meta、JSON 语法错误或未通过 `validate_chunks`。
    """
    lines = C.CHUNKS.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ChunkDataError(f"{C.CHUNKS} 为空")
    try:
        meta = json.loads(lines[0])
    except json.JSONDecodeError as e:
        raise ChunkDataError(f"{C.CHUNKS} 首行不是合法 JSON：{e.msg}") from e
    if not isinstance(meta, dict):
        raise ChunkDataError(f"{C.CHUNKS} 首行不是 JSON 对象")
    if meta.get("_type") != "meta":
        raise ChunkDataError(f"{C.CHUNKS} 首行不是 meta，chunking 产物格式不对")

    chunks: list[object] = []
    line_numbers: list[int] = []
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        try:
            chunks.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ChunkDataError(f"{C.CHUNKS} 第 {lineno} 行不是合法 JSON：{e.msg}") from e
        line_numbers.append(lineno)
    validate_chunks(meta, chunks, line_numbers=line_numbers)
    return cast(ChunksMeta, meta), cast(list[ChunkRecord], chunks)
