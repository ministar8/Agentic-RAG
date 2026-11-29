"""语料缓存、元数据投影与确定性排序。"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from src.retrieval.bm25 import BM25Index
from src.retrieval.contracts import ChunkRow, EvidenceItem, ScoredCandidate, WarmupResult
from src.retrieval.ports import CorpusScanner


class CorpusStore:
    """持有单份语料、BM25 索引与元数据回查表。"""

    def __init__(
        self, rows: list[ChunkRow] | None = None, *, scanner: CorpusScanner | None = None
    ) -> None:
        """传入预载语料，或注入扫描器延迟预热。"""
        if rows is None and scanner is None:
            raise ValueError("CorpusStore 需要 rows 或 scanner")
        self._rows = rows
        self._scanner = scanner
        self._by_id = {r["chunk_id"]: r for r in rows} if rows is not None else None
        self._bm25 = (
            BM25Index([(r["chunk_id"], r["text"]) for r in rows]) if rows is not None else None
        )

    async def warmup(self) -> WarmupResult:
        """按需扫描语料并建立索引；已预热的实例不重复扫描。"""
        t0 = time.perf_counter()
        if self._rows is None:
            if self._scanner is None:
                raise RuntimeError("语料扫描器未注入")
            rows = cast(list[ChunkRow], await self._scanner.scan())
            # await 期间只允许仍为空者写入，避免不同协程混用语料与索引对象。
            if self._rows is None:
                self._rows = rows
        if self._by_id is None:
            self._by_id = {r["chunk_id"]: r for r in self._rows}
        if self._bm25 is None:
            self._bm25 = BM25Index([(r["chunk_id"], r["text"]) for r in self._rows])
        n = len(self._rows or [])
        return {"n_chunks": n, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def reset(self) -> None:
        """丢弃本实例的语料与索引缓存。"""
        self._rows = None
        self._by_id = None
        self._bm25 = None

    def metadata(self) -> dict[str, ChunkRow]:
        """返回预热后的元数据回查表。"""
        if self._by_id is None:
            raise RuntimeError("语料缓存未预热：先 await store.warmup() 或走 arun_chain()")
        return self._by_id

    def bm25_index(self) -> BM25Index:
        """返回预热后的 BM25 索引。"""
        if self._bm25 is None:
            raise RuntimeError("语料缓存未预热：先 await store.warmup() 或走 arun_chain()")
        return self._bm25

    def evidence_row(self, item: Mapping[str, Any], rank: int) -> EvidenceItem:
        """把候选条目投影成对外 evidence 行。"""
        row = self.metadata()[item["chunk_id"]]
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
            "hit_by": item.get("hit_by", [item.get("route", "semantic")]),
        }


def est_tokens(text: str) -> int:
    """粗估 token 数：CJK 字符 ≈1 token，ASCII ≈4 字符 1 token。"""
    cjk = sum(1 for ch in text if ord(ch) > 0x2E80)
    ascii_chars = len(text) - cjk
    return cjk + math.ceil(ascii_chars / 4) if text else 0


def det_sort[SortT: ScoredCandidate](
    items: Sequence[SortT], score_key: Literal["score"] = "score"
) -> list[SortT]:
    """确定性排序：(-score, chunk_id)。"""
    return sorted(items, key=lambda x: (-x[score_key], x["chunk_id"]))
