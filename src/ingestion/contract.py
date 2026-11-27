"""`chunks.jsonl` 的数据契约：字段清单、文档排序键与读写校验。

文件首行是 meta（`_type: "meta"`），其后每行一个块。这组字段是「切分」与「建库」
之间唯一的交接面：下游按名取值，增删字段要同步改 `indexer` 与 `vectorstore` 的
payload 映射，否则缺的字段会静默变成空串。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from src.infra import settings as C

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


def md_manifest_digest() -> str:
    """把 `documents/*.md` 的逐文件摘要再汇总成一个语料指纹。

    先逐文件取摘要、按文档序拼接后再取一次摘要，等价于对「文件名 + 内容」整体签名：
    改名、增删、改内容都会让指纹变化，`indexer` 据此一行判断语料是否过期。

    Returns:
        64 位小写十六进制摘要；目录为空时对空串取摘要，不会抛异常。
    """
    files = sorted(C.MD_DIR.glob("*.md"), key=doc_sort_key)
    return sha256_text("".join(sha256_text(p.read_text(encoding="utf-8")) for p in files))


def validate_chunks(meta: dict, chunks: list[dict]) -> None:
    """校验 meta 与块列表是否满足数据契约。

    只查结构与类型（必填字段、块数一致、chunk_id 唯一、`char_len` 与正文自洽），
    不查业务口径——文档状态取值、节数这些属于 loaders/chunking 各自的断言。

    Args:
        meta: 首行解析出的 meta，须含 `REQUIRED_META` 全部键。
        chunks: 其余各行解析出的块字典。

    Raises:
        ChunkDataError: 任一项不满足；消息按行号列出已发现的问题，便于一次改完。
    """
    errors: list[str] = []

    missing_meta = [k for k in REQUIRED_META if k not in meta]
    if missing_meta:
        errors.append(f"meta 缺字段 {missing_meta}")

    declared = meta.get("n_chunks")
    if isinstance(declared, int) and declared != len(chunks):
        errors.append(f"meta.n_chunks={declared}，实际 {len(chunks)} 块")

    seen: set[str] = set()
    # 行号从 2 起算：首行是 meta，报错行号才能和 chunks.jsonl 里的实际行号对上。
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

        # 只报前 8 条：系统性错误会成片命中，全量打印反而把根因淹掉。
        if len(errors) >= 8:
            errors.append("……后续错误省略")
            break

    if errors:
        raise ChunkDataError(
            f"{C.CHUNKS} 数据契约校验失败（{len(errors)} 项）：\n  - " + "\n  - ".join(errors)
        )


def load_chunks() -> tuple[dict, list[dict]]:
    """读取 `chunks.jsonl`，返回 `(meta, 块列表)` 并顺带做契约校验。

    Returns:
        `meta` 为头部字典（`n_docs`/`n_chunks`/`md_manifest_sha256` 等），
        `chunks` 为按写入顺序排列的块字典，顺序即 chunk_id 编号顺序。

    Raises:
        ChunkDataError: 文件为空、首行不是 meta（说明是别的产物或没切块），
            或未通过 `validate_chunks`。
    """
    lines = C.CHUNKS.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ChunkDataError(f"{C.CHUNKS} 为空")
    meta = json.loads(lines[0])
    if meta.get("_type") != "meta":
        raise ChunkDataError("chunks.jsonl 首行不是 meta，chunking 产物格式不对")
    chunks = [json.loads(x) for x in lines[1:] if x.strip()]
    validate_chunks(meta, chunks)
    return meta, chunks
