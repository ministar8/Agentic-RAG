"""块的读取、结构校验与指纹：chunks.jsonl 的公共访问入口。

被建索引模块与评测脚本共用，因此独立成模块。在线检索包不使用本模块。
读取即校验数据契约，任何消费方拿到的数据都已是可安全使用的。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.infra import settings as C

# 切分产物必须具备的字段。缺少任何一个，上层都可能以难查的方式失败。
REQUIRED_META = ("n_docs", "n_chunks", "md_manifest_sha256")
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
    "source_md_sha256",
    "dup_group",
    "is_template",
)


class ChunkDataError(RuntimeError):
    """chunks.jsonl 不符合数据契约。读取即失败，不带着脏数据往下跑。"""


def sha256_of(path: Path) -> str:
    """计算文件**字节**的 sha256。用于 chunks.jsonl 这类产物的指纹。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """计算字符串（utf-8 编码）的 sha256。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def md_manifest_digest() -> str:
    """当前 `documents/*.md` 的清单指纹，与 chunking 写进 meta 的算法**同源**。

    刻意走 `read_text()` 再 hash 字符串，而不是 hash 文件字节：universal newlines
    会把 CRLF 归一成 LF，指纹因此不随检出平台的换行风格变化。用字节 hash 的话，
    Windows 上建的索引换到 Linux 检出会被误判成「语料已变化」。

    排序键是文件名里的文档序号（A01、A02…），与 chunking 的枚举顺序一致——
    顺序变了指纹就变了，所以两处必须共用这一个实现。
    """
    files = sorted(C.MD_DIR.glob("*.md"), key=lambda p: int(p.name.split("_")[0][1:]))
    return sha256_text("".join(sha256_text(p.read_text(encoding="utf-8")) for p in files))


def validate_chunks(meta: dict, chunks: list[dict]) -> None:
    """校验 chunks.jsonl 的结构契约，失败抛 ChunkDataError。

    只验「能不能安全消费」：字段、数量、唯一性、自洽性。
    不验切分质量（长度分布、md 子串、覆盖率、近重复标注）——那些是
    chunking 生成时的断言，依赖外部 md 文件，不该在每次读取时重跑。
    """
    errors: list[str] = []

    missing_meta = [k for k in REQUIRED_META if k not in meta]
    if missing_meta:
        errors.append(f"meta 缺字段 {missing_meta}")

    declared = meta.get("n_chunks")
    if isinstance(declared, int) and declared != len(chunks):
        errors.append(f"meta.n_chunks={declared}，实际 {len(chunks)} 块")

    seen: set[str] = set()
    for lineno, c in enumerate(chunks, start=2):
        if not isinstance(c, dict):
            errors.append(f"第 {lineno} 行不是对象")
            continue

        missing = [k for k in REQUIRED_FIELDS if k not in c]
        if missing:
            errors.append(f"第 {lineno} 行缺字段 {missing}")
            continue

        cid = c["chunk_id"]
        if cid in seen:
            errors.append(f"第 {lineno} 行 chunk_id 重复：{cid}")
        seen.add(cid)

        text = c["text"]
        if not isinstance(text, str) or not text.strip():
            errors.append(f"第 {lineno} 行 text 为空")
        elif not isinstance(c["char_len"], int) or c["char_len"] != len(text):
            errors.append(f"第 {lineno} 行 char_len={c['char_len']} != len(text)={len(text)}")

        if not isinstance(c["section_span"], list):
            errors.append(f"第 {lineno} 行 section_span 不是数组")
        if not isinstance(c["is_template"], bool):
            errors.append(f"第 {lineno} 行 is_template 不是布尔值")

        # 错误太多时不必刷屏，前 8 条足够定位
        if len(errors) >= 8:
            errors.append("……后续错误省略")
            break

    if errors:
        raise ChunkDataError(
            f"{C.CHUNKS} 数据契约校验失败（{len(errors)} 项）：\n  - " + "\n  - ".join(errors)
        )


def load_chunks() -> tuple[dict, list[dict]]:
    """读 chunks.jsonl 并校验结构契约，返回（meta, 块列表）。"""
    lines = C.CHUNKS.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ChunkDataError(f"{C.CHUNKS} 为空")
    meta = json.loads(lines[0])
    if meta.get("_type") != "meta":
        raise ChunkDataError("chunks.jsonl 首行不是 meta，chunking 产物格式不对")
    chunks = [json.loads(x) for x in lines[1:] if x.strip()]
    validate_chunks(meta, chunks)
    return meta, chunks
