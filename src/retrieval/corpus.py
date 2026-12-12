"""内存语料存储、证据投影与通用排序/估算工具。

提供三项核心能力：
- `CorpusStore`: 懒加载并缓存语料块、元数据回查表与内存 BM25 索引；
- `est_tokens`: 粗估文本 token 数供装包预算控制；
- `det_sort`: 按 `(-score, chunk_id)` 确定性排序。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from src.retrieval.bm25 import BM25Index
from src.retrieval.contracts import ChunkRow, EvidenceItem, ScoredCandidate, WarmupResult
from src.retrieval.ports import CorpusScanner


class CorpusStore:
    """进程内语料存储：持有语料块、元数据回查表与 BM25 索引。"""

    def __init__(
        self, rows: list[ChunkRow] | None = None, *, scanner: CorpusScanner | None = None
    ) -> None:
        """初始化语料存储：可直接传入预载语料，或注入扫描器延迟预热。

        Args:
            rows: 预加载的语料块列表；传入时立即构建回查表与 BM25 索引。
            scanner: 延迟扫描向量库语料的端口；`rows` 为 None 时必填。

        Raises:
            ValueError: `rows` 与 `scanner` 同时为 None。
        """
        if rows is None and scanner is None:
            raise ValueError("CorpusStore 需要 rows 或 scanner")
        self._rows = list(rows) if rows is not None else None
        self._scanner = scanner
        self._by_id = {r["chunk_id"]: r for r in self._rows} if self._rows is not None else None
        self._bm25 = (
            BM25Index([(r["chunk_id"], r["text"]) for r in self._rows])
            if self._rows is not None
            else None
        )
        self._warmup_lock: asyncio.Lock | None = None
        self._warmup_loop: asyncio.AbstractEventLoop | None = None

    def _get_warmup_lock(self) -> asyncio.Lock:
        """返回绑定到当前事件循环的预热锁，避免跨 loop 复用报错。"""
        loop = asyncio.get_running_loop()
        if self._warmup_lock is None or self._warmup_loop is not loop:
            self._warmup_lock = asyncio.Lock()
            self._warmup_loop = loop
        return self._warmup_lock

    async def warmup(self) -> WarmupResult:
        """按需扫描语料并构建回查表与 BM25 索引；已预热时直接返回。

        并发冷启动通过单飞锁合并为一次扫描，避免重复全量拉取向量库。

        Returns:
            包含已加载块数与耗时的 `WarmupResult`。

        Raises:
            RuntimeError: 尚未加载语料且未注入 `scanner`。
        """
        t0 = time.perf_counter()
        if self._rows is None or self._by_id is None or self._bm25 is None:
            async with self._get_warmup_lock():
                if self._rows is None:
                    if self._scanner is None:
                        raise RuntimeError("语料扫描器未注入")
                    self._rows = list(await self._scanner.scan())
                if self._by_id is None:
                    self._by_id = {r["chunk_id"]: r for r in self._rows}
                if self._bm25 is None:
                    self._bm25 = BM25Index([(r["chunk_id"], r["text"]) for r in self._rows])
        n = len(self._rows or [])
        return {"n_chunks": n, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def reset(self) -> None:
        """清空本实例已缓存的语料、回查表与 BM25 索引。"""
        self._rows = None
        self._by_id = None
        self._bm25 = None

    async def reload(self) -> WarmupResult:
        """原子热刷新内存语料、回查表与 BM25 索引（无停机、零半成品窗口）。

        先在锁内扫描最新语料并在局部变量中完整构建新索引，最后一次性切换引用，
        确保并发在线检索始终读到一致的完整快照。

        Returns:
            包含最新块数与耗时的 `WarmupResult`。

        Raises:
            RuntimeError: 未注入语料扫描器，无法重新加载。
        """
        t0 = time.perf_counter()
        async with self._get_warmup_lock():
            if self._scanner is None:
                raise RuntimeError("语料扫描器未注入，无法热刷新")
            new_rows = list(await self._scanner.scan())
            new_by_id = {r["chunk_id"]: r for r in new_rows}
            new_bm25 = BM25Index([(r["chunk_id"], r["text"]) for r in new_rows])
            self._rows = new_rows
            self._by_id = new_by_id
            self._bm25 = new_bm25
        return {
            "n_chunks": len(new_rows),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def metadata(self) -> dict[str, ChunkRow]:
        """返回预热后的 `chunk_id -> ChunkRow` 元数据回查表。

        Raises:
            RuntimeError: 实例尚未预热。
        """
        if self._by_id is None:
            raise RuntimeError("语料缓存未预热：先 await store.warmup() 或走 arun_chain()")
        return self._by_id

    def bm25_index(self) -> BM25Index:
        """返回预热后的 BM25 关键词索引。

        Raises:
            RuntimeError: 实例尚未预热。
        """
        if self._bm25 is None:
            raise RuntimeError("语料缓存未预热：先 await store.warmup() 或走 arun_chain()")
        return self._bm25

    def evidence_row(self, item: Mapping[str, Any], rank: int) -> EvidenceItem:
        """把内部候选条目投影成对外证据行。

        Args:
            item: 至少包含 `chunk_id` 与 `score` 的候选映射（可选 `hit_by` / `route`）。
            rank: 投影后的 1-based 排名。

        Returns:
            补全文档元数据与正文后的 `EvidenceItem`。
        """
        row = self.metadata()[item["chunk_id"]]
        raw_hit_by = item.get("hit_by")
        hit_by = list(raw_hit_by) if raw_hit_by is not None else [item.get("route", "semantic")]
        return {
            "content": row["text"],
            "chunk_id": item["chunk_id"],
            "doc_id": row["doc_id"],
            "doc_title": row["doc_title"],
            "version": row["version"],
            "status": row["status"],
            "section": row["section"],
            "page_start": row.get("page_start"),
            "score": item["score"],
            "rank": rank,
            "hit_by": hit_by,
        }


def est_tokens(text: str) -> int:
    """粗估文本 token 数：CJK 字符按 1 token、ASCII 按每 4 字符 1 token（向上取整）。"""
    cjk = sum(1 for ch in text if ord(ch) > 0x2E80)
    ascii_chars = len(text) - cjk
    return cjk + math.ceil(ascii_chars / 4) if text else 0


def det_sort[SortT: ScoredCandidate](items: Sequence[SortT]) -> list[SortT]:
    """按 `(-score, chunk_id)` 确定性排序，避免同分条目受输入顺序影响。"""
    return sorted(items, key=lambda x: (-x["score"], x["chunk_id"]))
