"""`chunks.jsonl` 的数据契约：字段清单、文档排序键与读写校验。

文件首行是 meta（`_type: "meta"`），其后每行一个块。这组字段是「切分」与「建库」
之间唯一的交接面：下游按名取值，增删字段要同步改 `indexer` 与 `vectorstore` 的
payload 映射，否则缺的字段会静默变成空串。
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


# meta 必填三项：文档数、块数、语料指纹。指纹给 indexer 判「语料是否过期」用，
# 缺了它就只能靠文件名和人工记忆推断。
REQUIRED_META = ("n_docs", "n_chunks", "md_manifest_sha256")
# 每块必填字段：检索要的正文与口径（section/status）、排序层要的重复标记
# （dup_group/is_template）、溯源要的定位信息（page_start/source_md_sha256）。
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
    """chunks.jsonl 违反数据契约（字段缺失、块数不符、字段自相矛盾等）。

    一次性抛出的错误会把同类问题攒在一起，避免「改一处、跑一次」的反复排查。
    """


# 语料文件名统一以「A + 2~3 位序号」打头，序号决定文档顺序，也决定评测口径的先后。
DOC_PREFIX_RE = re.compile(r"^(A\d{2,3})_")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# 比任何真实序号都大：命名不规范的文件排到末尾，不会插进既有顺序里。
_UNSORTABLE = 10**6


def doc_sort_key(path: Path) -> tuple[int, str]:
    r"""按文件名前缀里的文档序号排序，`A01_…` 排在 `A100_…` 之前。

    Args:
        path: 待排序的 md 文件路径，文件名需匹配 `A\d{2,3}_` 前缀。

    Returns:
        `(序号, 文件名)`。前缀不匹配时序号取 `_UNSORTABLE`，这类文件统一沉到末尾，
        目录里混进临时文件也不会打乱既有顺序。
    """
    m = DOC_PREFIX_RE.match(path.name)
    return (int(m.group(1)[1:]) if m else _UNSORTABLE, path.name)


def sha256_of(path: Path) -> str:
    """分块读取文件并返回 SHA-256 摘要。

    按 1 MiB 分块读，避免把整份 PDF 读进内存；摘要用于 manifest 与 `index_meta`
    的「输入是否变过」比对，只做判断、不参与打分。

    Args:
        path: 目标文件路径，须存在且可读。

    Returns:
        64 位小写十六进制摘要。
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """对文本按 UTF-8 编码后取 SHA-256。

    编码固定为 UTF-8：同一段中文在不同平台（尤其 Windows 的默认编码）算出的摘要
    必须一致，否则语料指纹会随机器漂移，索引被反复判为过期。

    Args:
        text: 任意文本；空串合法，返回空内容的摘要而不是报错。

    Returns:
        64 位小写十六进制摘要。
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_text_file(path: Path) -> str:
    """按规范化文本计算 SHA-256，避免 Git 换行转换造成指纹漂移。

    `Path.read_text` 会把 CRLF/CR 统一成 LF；JSONL 的字节指纹若绕过这一步，
    Windows 工作区会在内容未变时被误判为过期。二进制文件仍应使用 `sha256_of`。

    Args:
        path: UTF-8 文本文件路径。

    Returns:
        64 位小写十六进制摘要。
    """
    return sha256_text(path.read_text(encoding="utf-8"))


def md_manifest_digest() -> str:
    """把 `documents/*.md` 的逐文件摘要再汇总成一个语料指纹。

    先逐文件取摘要、按文档序拼接后再取一次摘要，等价于对「有序文件内容」整体签名：
    增删、改内容、或改名导致顺序变化都会让指纹变化，`indexer` 据此一行判断语料是否
    过期。仅改名且顺序不变时指纹不变，因为块内容与 front matter 均不依赖文件名。

    Returns:
        64 位小写十六进制摘要；目录为空时对空串取摘要，不会抛异常。
    """
    files = sorted(C.MD_DIR.glob("*.md"), key=doc_sort_key)
    return sha256_text("".join(sha256_text(p.read_text(encoding="utf-8")) for p in files))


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


def validate_chunks(meta: object, chunks: Sequence[object]) -> None:
    """校验 meta 与块列表是否满足数据契约。

    只查结构与类型（必填字段、块数一致、chunk_id 唯一、`char_len` 与正文自洽、溯源字段
    合法），不查业务口径——文档状态取值、节数这些属于 loaders/chunking 各自的断言。

    Args:
        meta: 首行解析出的 meta，须含 `REQUIRED_META` 全部键。
        chunks: 其余各行解析出的块对象。

    Raises:
        ChunkDataError: 任一项不满足；消息按行号列出已发现的问题，便于一次改完。
    """
    if not isinstance(meta, dict):
        raise ChunkDataError(f"{C.CHUNKS} 首行不是 JSON 对象")

    errors: list[str] = []
    missing_meta = [k for k in REQUIRED_META if k not in meta]
    if missing_meta:
        errors.append(f"meta 缺字段 {missing_meta}")
    if meta.get("_type") != "meta":
        errors.append("meta._type 不是 meta")

    declared_docs = meta.get("n_docs")
    docs_count_valid = _is_int(declared_docs) and declared_docs >= 0
    if not docs_count_valid:
        errors.append("meta.n_docs 不是非负整数")

    declared = meta.get("n_chunks")
    if not _is_int(declared) or declared < 0:
        errors.append("meta.n_chunks 不是非负整数")
    elif declared != len(chunks):
        errors.append(f"meta.n_chunks={declared}，实际 {len(chunks)} 块")

    manifest = meta.get("md_manifest_sha256")
    if not isinstance(manifest, str) or not _SHA256_RE.fullmatch(manifest):
        errors.append("meta.md_manifest_sha256 不是 64 位小写十六进制摘要")
    if "params" in meta and not isinstance(meta["params"], dict):
        errors.append("meta.params 不是对象")
    if "chunker_version" in meta and not isinstance(meta["chunker_version"], str):
        errors.append("meta.chunker_version 不是字符串")

    seen: set[str] = set()
    doc_ids: set[str] = set()
    # 行号从 2 起算：首行是 meta，报错行号才能和 chunks.jsonl 里的实际行号对上。
    for lineno, c in enumerate(chunks, start=2):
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

        # 只报前 8 条：系统性错误会成片命中，全量打印反而把根因淹掉。
        if len(errors) >= 8:
            errors.append("……后续错误省略")
            break

    if docs_count_valid and not errors and declared_docs != len(doc_ids):
        errors.append(f"meta.n_docs={declared_docs}，实际唯一 doc_id {len(doc_ids)}")

    if errors:
        raise ChunkDataError(
            f"{C.CHUNKS} 数据契约校验失败（{len(errors)} 项）：\n  - " + "\n  - ".join(errors)
        )


def load_chunks() -> tuple[ChunksMeta, list[ChunkRecord]]:
    """读取 `chunks.jsonl`，返回 `(meta, 块列表)` 并顺带做契约校验。

    Returns:
        `meta` 为头部字典（`n_docs`/`n_chunks`/`md_manifest_sha256` 等），
        `chunks` 为按写入顺序排列的块字典，顺序即 chunk_id 编号顺序。

    Raises:
        ChunkDataError: 文件为空、首行不是 meta、任一行 JSON 非法，
            或未通过 `validate_chunks`。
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
        raise ChunkDataError("chunks.jsonl 首行不是 meta，chunking 产物格式不对")

    chunks: list[object] = []
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        try:
            chunks.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ChunkDataError(f"{C.CHUNKS} 第 {lineno} 行不是合法 JSON：{e.msg}") from e
    validate_chunks(meta, chunks)
    return cast(ChunksMeta, meta), cast(list[ChunkRecord], chunks)
