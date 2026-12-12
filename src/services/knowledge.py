"""知识库在线管理服务：文档列表、在线分块入库、版本状态切换与无停机热更新。

设计原则：
- 在线链不依赖离线 `src.ingestion`，在此提供轻量同口径 Markdown 切分；
- 每次写入/状态变更/删除均先持久化至 Qdrant，再调用 `CorpusStore.reload()`
  原子切换内存回查表与 BM25 索引，并发问答零中断、零半成品窗口。
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, TypedDict

import numpy as np

from src.infra.embeddings import EmbeddingError, aembed_texts
from src.infra.vectorstore import (
    QdrantUnavailable,
    adelete_doc,
    aupdate_doc_status,
    aupsert_doc_chunks,
)
from src.retrieval.corpus import CorpusStore
from src.services.errors import BadRequest, KnowledgeBackendError, NotFound

logger = logging.getLogger(__name__)

VALID_STATUSES = frozenset({"现行有效", "已废止"})
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")

MAX_CONTENT_CHARS = 200_000
MAX_TITLE_CHARS = 120
CHUNK_TARGET_CHARS = 400
CHUNK_MAX_CHARS = 600


class DocumentSummary(TypedDict):
    """知识库单篇制度文档的聚合摘要。"""

    doc_id: str
    doc_title: str
    status: str
    version: str
    family: str
    n_chunks: int
    total_chars: int


class KnowledgeListResponse(TypedDict):
    """知识库文档列表与汇总统计。"""

    total_docs: int
    active_docs: int
    obsolete_docs: int
    total_chunks: int
    documents: list[DocumentSummary]


class KnowledgeMutationResponse(TypedDict):
    """在线写入 / 状态变更 / 删除后的热更新回执。"""

    doc_id: str
    action: str
    status: str
    n_chunks: int
    total_chunks: int
    reload_ms: float


EmbedFn = Callable[[list[str]], Awaitable[np.ndarray]]
UpsertFn = Callable[[str, Sequence[Mapping[str, Any]], np.ndarray], Awaitable[int]]
UpdateStatusFn = Callable[[str, str], Awaitable[None]]
DeleteFn = Callable[[str], Awaitable[None]]


def _split_long_section(header: str, body: str) -> list[str]:
    """将超长章节按段落切分为不超过 `CHUNK_MAX_CHARS` 的文本块。"""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    if not paragraphs:
        return [header] if header else []

    out: list[str] = []
    buf: list[str] = []
    cur_len = 0
    prefix = f"{header}\n" if header else ""

    def _flush() -> None:
        nonlocal buf, cur_len
        if buf:
            out.append(f"{prefix}" + "\n\n".join(buf))
            buf = []
            cur_len = 0

    for para in paragraphs:
        if len(para) > CHUNK_MAX_CHARS:
            _flush()
            # 超长单段按固定窗口硬切，避免单块撑爆向量模型上下文
            step = CHUNK_MAX_CHARS - len(prefix)
            step = max(step, 200)
            for start in range(0, len(para), step):
                out.append(f"{prefix}{para[start : start + step]}")
            continue
        if buf and cur_len + len(para) + len(prefix) > CHUNK_MAX_CHARS:
            _flush()
        buf.append(para)
        cur_len += len(para) + 2
        if cur_len + len(prefix) >= CHUNK_TARGET_CHARS:
            _flush()
    _flush()
    return out


def chunk_markdown(
    *,
    doc_id: str,
    doc_title: str,
    content: str,
    status: str = "现行有效",
    version: str = "V1.0",
    family: str = "",
    effective_date: str = "",
) -> list[dict[str, Any]]:
    """将 Markdown 或纯文本制度切分为符合 `ChunkPayload` 契约的块列表。"""
    lines = content.replace("\r\n", "\n").split("\n")
    sections: list[tuple[str, list[str]]] = []
    cur_section = "正文"
    cur_lines: list[str] = []

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            if any(x.strip() for x in cur_lines):
                sections.append((cur_section, cur_lines))
                cur_lines = []
            level, heading_text = len(m.group(1)), m.group(2).strip()
            if level >= 2:
                cur_section = heading_text
            cur_lines.append(line)
        else:
            cur_lines.append(line)
    if any(x.strip() for x in cur_lines):
        sections.append((cur_section, cur_lines))

    raw_chunks: list[tuple[str, str]] = []
    for sec_name, sec_lines in sections:
        text = "\n".join(sec_lines).strip()
        if not text:
            continue
        if len(text) <= CHUNK_MAX_CHARS:
            raw_chunks.append((sec_name, text))
        else:
            header = sec_lines[0] if _HEADING_RE.match(sec_lines[0]) else ""
            body = "\n".join(sec_lines[1:] if header else sec_lines).strip()
            for piece in _split_long_section(header, body):
                raw_chunks.append((sec_name, piece))

    if not raw_chunks:
        raise BadRequest("文档正文为空，无法切分")

    # 首块自动补齐 H1 文档标题上下文，与离线切分口径一致
    first_sec, first_text = raw_chunks[0]
    if not first_text.lstrip().startswith("# "):
        raw_chunks[0] = (first_sec, f"# {doc_title}\n\n{first_text}")

    rows: list[dict[str, Any]] = []
    for idx, (sec_name, text) in enumerate(raw_chunks, start=1):
        rows.append(
            {
                "chunk_id": f"{doc_id}#{idx:03d}",
                "doc_id": doc_id,
                "doc_title": doc_title,
                "status": status,
                "version": version,
                "effective_date": effective_date,
                "family": family,
                "section": sec_name,
                "section_span": [sec_name],
                "dup_group": "",
                "is_template": False,
                "char_len": len(text),
                "page_start": 1,
                "text": text,
            }
        )
    return rows


def _validate_doc_id(doc_id: str) -> str:
    cleaned = doc_id.strip()
    if not _DOC_ID_RE.match(cleaned):
        raise BadRequest("doc_id 仅允许 1–32 位字母、数字、下划线或连字符（如 A101）")
    return cleaned


def _validate_status(status: str) -> str:
    cleaned = status.strip()
    if cleaned not in VALID_STATUSES:
        raise BadRequest(f"不支持的文档状态：{status!r}（仅允许：现行有效 / 已废止）")
    return cleaned


class KnowledgeService:
    """知识库在线管理与无停机热更新服务。"""

    def __init__(
        self,
        store: CorpusStore,
        *,
        embed_fn: EmbedFn | None = None,
        upsert_fn: UpsertFn | None = None,
        update_status_fn: UpdateStatusFn | None = None,
        delete_fn: DeleteFn | None = None,
    ) -> None:
        """初始化服务，允许测试注入向量化与向量库写端口。"""
        self._store = store
        self._embed: EmbedFn = embed_fn or aembed_texts
        self._upsert: UpsertFn = upsert_fn or aupsert_doc_chunks
        self._update_status: UpdateStatusFn = update_status_fn or aupdate_doc_status
        self._delete: DeleteFn = delete_fn or adelete_doc
        self._write_lock: asyncio.Lock | None = None
        self._write_loop: asyncio.AbstractEventLoop | None = None

    def _get_write_lock(self) -> asyncio.Lock:
        """返回绑定到当前事件循环的写锁，串行化知识库变更防止并发写交错。"""
        loop = asyncio.get_running_loop()
        if self._write_lock is None or self._write_loop is not loop:
            self._write_lock = asyncio.Lock()
            self._write_loop = loop
        return self._write_lock

    async def list_documents(
        self, *, status: str | None = None, keyword: str | None = None
    ) -> KnowledgeListResponse:
        """聚合返回知识库全部制度文档列表与统计。"""
        await self._store.warmup()
        meta = self._store.metadata()
        grouped: dict[str, DocumentSummary] = {}
        for row in meta.values():
            doc_id = str(row.get("doc_id") or "")
            if not doc_id:
                continue
            item = grouped.get(doc_id)
            raw_len = row.get("char_len")
            text_len = raw_len if isinstance(raw_len, int) else len(str(row.get("text") or ""))
            if item is None:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "doc_title": str(row.get("doc_title") or doc_id),
                    "status": str(row.get("status") or ""),
                    "version": str(row.get("version") or ""),
                    "family": str(row.get("family") or ""),
                    "n_chunks": 1,
                    "total_chars": text_len,
                }
            else:
                item["n_chunks"] += 1
                item["total_chars"] += text_len

        all_docs = sorted(grouped.values(), key=lambda d: d["doc_id"])
        active_docs = sum(1 for d in all_docs if d["status"] == "现行有效")
        obsolete_docs = sum(1 for d in all_docs if d["status"] == "已废止")
        total_chunks = sum(d["n_chunks"] for d in all_docs)

        filtered = all_docs
        if status and status.strip():
            target = _validate_status(status)
            filtered = [d for d in filtered if d["status"] == target]
        if keyword and keyword.strip():
            kw = keyword.strip().lower()
            filtered = [
                d
                for d in filtered
                if kw in d["doc_id"].lower()
                or kw in d["doc_title"].lower()
                or kw in d["family"].lower()
            ]

        return {
            "total_docs": len(all_docs),
            "active_docs": active_docs,
            "obsolete_docs": obsolete_docs,
            "total_chunks": total_chunks,
            "documents": filtered,
        }

    async def upload_document(
        self,
        *,
        doc_id: str,
        doc_title: str,
        content: str,
        status: str = "现行有效",
        version: str = "V1.0",
        family: str = "",
        effective_date: str = "",
    ) -> KnowledgeMutationResponse:
        """在线切分、向量化并增量写入 Qdrant，随后原子热刷新内存 BM25 与元数据。"""
        clean_id = _validate_doc_id(doc_id)
        clean_title = doc_title.strip()
        if not clean_title or len(clean_title) > MAX_TITLE_CHARS:
            raise BadRequest(f"doc_title 不能为空且长度不得超过 {MAX_TITLE_CHARS} 字符")
        if not content.strip():
            raise BadRequest("content 不能为空")
        if len(content) > MAX_CONTENT_CHARS:
            raise BadRequest(f"content 超长（上限 {MAX_CONTENT_CHARS} 字符）")
        clean_status = _validate_status(status)
        clean_version = version.strip() or "V1.0"

        chunks = chunk_markdown(
            doc_id=clean_id,
            doc_title=clean_title,
            content=content,
            status=clean_status,
            version=clean_version,
            family=family.strip(),
            effective_date=effective_date.strip(),
        )
        try:
            vectors = await self._embed([c["text"] for c in chunks])
            async with self._get_write_lock():
                n_written = await self._upsert(clean_id, chunks, vectors)
                reloaded = await self._store.reload()
        except (EmbeddingError, QdrantUnavailable) as e:
            raise KnowledgeBackendError(f"知识库热更新失败：{e}") from e

        logger.info(
            "知识库在线入库完成：doc_id=%s chunks=%d total_chunks=%d reload_ms=%.1f",
            clean_id,
            n_written,
            reloaded["n_chunks"],
            reloaded["elapsed_ms"],
        )
        return {
            "doc_id": clean_id,
            "action": "upsert",
            "status": clean_status,
            "n_chunks": n_written,
            "total_chunks": reloaded["n_chunks"],
            "reload_ms": reloaded["elapsed_ms"],
        }

    async def update_status(self, doc_id: str, status: str) -> KnowledgeMutationResponse:
        """在线切换文档生效状态（现行有效 / 已废止）并原子热刷新内存索引。"""
        clean_id = _validate_doc_id(doc_id)
        clean_status = _validate_status(status)
        async with self._get_write_lock():
            await self._store.warmup()
            existing = [r for r in self._store.metadata().values() if r.get("doc_id") == clean_id]
            if not existing:
                raise NotFound(f"文档不存在：{clean_id}")
            try:
                await self._update_status(clean_id, clean_status)
                reloaded = await self._store.reload()
            except QdrantUnavailable as e:
                raise KnowledgeBackendError(f"更新文档状态失败：{e}") from e

        logger.info(
            "知识库文档状态已更新：doc_id=%s status=%s reload_ms=%.1f",
            clean_id,
            clean_status,
            reloaded["elapsed_ms"],
        )
        return {
            "doc_id": clean_id,
            "action": "status_updated",
            "status": clean_status,
            "n_chunks": len(existing),
            "total_chunks": reloaded["n_chunks"],
            "reload_ms": reloaded["elapsed_ms"],
        }

    async def delete_document(self, doc_id: str) -> KnowledgeMutationResponse:
        """在线删除文档全部分块并原子热刷新内存索引。"""
        clean_id = _validate_doc_id(doc_id)
        async with self._get_write_lock():
            await self._store.warmup()
            existing = [r for r in self._store.metadata().values() if r.get("doc_id") == clean_id]
            if not existing:
                raise NotFound(f"文档不存在：{clean_id}")
            try:
                await self._delete(clean_id)
                reloaded = await self._store.reload()
            except QdrantUnavailable as e:
                raise KnowledgeBackendError(f"删除文档失败：{e}") from e

        logger.info(
            "知识库文档已删除：doc_id=%s removed_chunks=%d total_chunks=%d reload_ms=%.1f",
            clean_id,
            len(existing),
            reloaded["n_chunks"],
            reloaded["elapsed_ms"],
        )
        return {
            "doc_id": clean_id,
            "action": "deleted",
            "status": "",
            "n_chunks": len(existing),
            "total_chunks": reloaded["n_chunks"],
            "reload_ms": reloaded["elapsed_ms"],
        }
