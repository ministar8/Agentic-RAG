"""知识库在线管理服务：文档列表、在线分块入库、版本状态切换与无停机热更新。

设计原则：
- 复用 `src.infra.chunker` 与离线入库共享同一套按 `## ` 节切分与块长阈值口径；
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

from src.infra.chunker import MAX_CHARS, build_blocks, sections_in, wrap_long_lines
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

MAX_CONTENT_CHARS = 200_000
MAX_TITLE_CHARS = 120
MAX_VERSION_CHARS = 32
MAX_FAMILY_CHARS = 64
MAX_DATE_CHARS = 32
MAX_KEYWORD_CHARS = 100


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
    """将 Markdown 或纯文本制度切分为符合 `ChunkPayload` 契约的块列表。

    复用 `src.infra.chunker` 的节切分与块长硬切逻辑；超长无换行段落先按
    `MAX_CHARS` 折行，首块自动补齐 H1 文档标题上下文。
    """
    body = wrap_long_lines(content.replace("\r\n", "\n").splitlines(), max_chars=MAX_CHARS)
    blocks = build_blocks(body, merge_sections=False)
    if not blocks:
        raise BadRequest("文档正文为空，无法切分")

    rows: list[dict[str, Any]] = []
    for idx, (s, e) in enumerate(blocks, start=1):
        names = sections_in(body, s, e)
        sec_name = names[0] or "正文"
        text = "\n".join(body[s:e]).strip()
        if idx == 1 and not text.lstrip().startswith("# "):
            text = f"# {doc_title}\n\n{text}"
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
                "section_span": names[1:],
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
            if len(kw) > MAX_KEYWORD_CHARS:
                raise BadRequest(f"keyword 超长（上限 {MAX_KEYWORD_CHARS} 字符）")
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
        if len(clean_version) > MAX_VERSION_CHARS:
            raise BadRequest(f"version 超长（上限 {MAX_VERSION_CHARS} 字符）")
        clean_family = family.strip()
        if len(clean_family) > MAX_FAMILY_CHARS:
            raise BadRequest(f"family 超长（上限 {MAX_FAMILY_CHARS} 字符）")
        clean_date = effective_date.strip()
        if len(clean_date) > MAX_DATE_CHARS:
            raise BadRequest(f"effective_date 超长（上限 {MAX_DATE_CHARS} 字符）")

        chunks = chunk_markdown(
            doc_id=clean_id,
            doc_title=clean_title,
            content=content,
            status=clean_status,
            version=clean_version,
            family=clean_family,
            effective_date=clean_date,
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
