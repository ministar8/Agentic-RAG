"""Qdrant 向量库异步客户端：连接复用、检索过滤、全量扫描与集合重建。

约定：
- 离线重建点 ID 为 `chunks.jsonl` 的 0-based 行序，在线增量写入使用
  `stable_point_id`（`>= 1_000_000`），业务标识统一见 `payload.chunk_id`；
- 检索必须显式传入 `exact`（无默认值），产品与评测默认走 `True`，ANN 仅用于规模化实验；
- 固定走异步 REST（`AsyncQdrantClient(prefer_grpc=False)`），离线建库与在线检索共用；
- qdrant-client 底层 httpx 默认 `trust_env=True`，若 shell 配了代理须在 `NO_PROXY` 中排除本机。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NotRequired, Protocol, TypedDict, cast

import httpx
import numpy as np
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ApiException

from src.infra import settings as C


class ChunkPayload(TypedDict):
    """Qdrant 向量库中每条块的 payload 契约（对应 `PAYLOAD_FIELDS`）。"""

    chunk_id: str
    doc_id: str
    doc_title: str
    status: str
    version: str
    family: str
    section: str
    section_span: list[str]
    dup_group: str
    is_template: bool
    char_len: int
    page_start: int
    text: str
    effective_date: NotRequired[str]


class VectorHit(ChunkPayload):
    """向量检索命中条目：payload 加上相关性分数与确定性名次。"""

    score: float
    rank: int


class ScannedChunk(ChunkPayload):
    """全量扫描返回的块条目：payload 加上 Qdrant 点 ID。"""

    point_id: int


class RebuildResult(TypedDict):
    """全量重建集合后的结果摘要。"""

    count: int
    dim: int


class _ScoredPoint(Protocol):
    """Qdrant 检索命中点的最小结构协议（仅需 `score` 与 `payload`）。"""

    @property
    def score(self) -> float:
        """相关性分数。"""
        ...

    @property
    def payload(self) -> dict[str, Any] | None:
        """块的元数据与正文。"""
        ...


_log = logging.getLogger(__name__)

# 检索时默认带回的 payload 字段（与 ChunkPayload 必填键一致）
PAYLOAD_FIELDS = [
    "chunk_id",
    "doc_id",
    "doc_title",
    "status",
    "version",
    "family",
    "section",
    "section_span",
    "dup_group",
    "is_template",
    "char_len",
    "page_start",
    "text",
]

# 建库时创建的 payload 索引；effective_date 含非日期值故用 keyword（预留，不进 PAYLOAD_FIELDS）
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "status": models.PayloadSchemaType.KEYWORD,
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "family": models.PayloadSchemaType.KEYWORD,
    "dup_group": models.PayloadSchemaType.KEYWORD,
    "is_template": models.PayloadSchemaType.BOOL,
    "effective_date": models.PayloadSchemaType.KEYWORD,
}

# 建库 HNSW 图结构常量，与 indexer.build_meta 共用单一来源。
HNSW_M = 16
HNSW_EF_CONSTRUCT = 100


class QdrantUnavailable(RuntimeError):
    """Qdrant 连接或请求失败（服务未启动、超时或接口异常）。"""


class QdrantPayloadError(RuntimeError):
    """Qdrant 点数据违反契约（缺 payload/chunk_id 或点 ID 异常，需重建索引）。"""


def _checked_payload(payload: object, *, context: str) -> dict[str, Any]:
    """校验 Qdrant payload 的最小检索契约，供检索与扫描共用。"""
    if not isinstance(payload, dict):
        raise QdrantPayloadError(f"{context}缺少 payload，集合可能建错")
    chunk_id = payload.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise QdrantPayloadError(f"{context} payload 缺 chunk_id：{sorted(payload)}")
    return payload


# ---------------------------------------------------------------- 过滤与排序
def build_filter(**eq_fields: str | int | bool | None) -> models.Filter | None:
    """按等值条件构造 Qdrant 过滤器；忽略 `None` 与空字符串。"""
    conditions: list[models.Condition] = [
        models.FieldCondition(key=k, match=models.MatchValue(value=v))
        for k, v in eq_fields.items()
        if v not in (None, "")
    ]
    return models.Filter(must=conditions) if conditions else None


def _rank_hits(points: Iterable[_ScoredPoint]) -> list[VectorHit]:
    """按 `(-score, chunk_id)` 对命中点确定性排序并赋 1-based `rank`。

    Qdrant 对同分点的返回序不稳定，必须显式打破并列以保证下游 RRF 融合可复现。
    """
    rows: list[dict[str, Any]] = []
    for p in points:
        score = float(p.score)
        if not math.isfinite(score):
            raise QdrantPayloadError(f"命中点 score 非有限值：{p.score!r}")
        payload = _checked_payload(p.payload, context=f"命中点 score={score}")
        rows.append({**payload, "score": score})
    rows.sort(key=lambda h: (-h["score"], h["chunk_id"]))
    return [cast(VectorHit, {**h, "rank": rank}) for rank, h in enumerate(rows, start=1)]


# ---------------------------------------------------------------- 客户端与读写入口
_ASYNC_CLIENT: AsyncQdrantClient | None = None
_ASYNC_CLIENT_LOOP: asyncio.AbstractEventLoop | None = None


async def get_async_client() -> AsyncQdrantClient:
    """返回按事件循环复用的异步 HTTP 客户端；探活失败抛 `QdrantUnavailable`。

    httpx 连接池绑定事件循环，loop 变化时自动重建并尽力关闭旧实例；
    冷启动并发探活时由后完成者关闭多余客户端，不引入跨 loop 易失效的模块级锁。
    """
    global _ASYNC_CLIENT, _ASYNC_CLIENT_LOOP
    loop = asyncio.get_running_loop()
    if _ASYNC_CLIENT is not None and _ASYNC_CLIENT_LOOP is loop:
        return _ASYNC_CLIENT

    client = AsyncQdrantClient(
        host=C.QDRANT_HOST,
        port=C.QDRANT_PORT,
        prefer_grpc=False,
        timeout=C.QDRANT_TIMEOUT,
        check_compatibility=False,
    )
    try:
        await client.get_collections()
    except Exception as e:  # noqa: BLE001 - 要把底层异常翻译成可操作的提示
        await client.close()
        raise QdrantUnavailable(
            f"无法连接 Qdrant（{C.QDRANT_HOST}:{C.QDRANT_PORT}，异步 HTTP）。"
            f"容器是否在运行？底层错误：{type(e).__name__}: {e}"
        ) from e
    except BaseException:
        await client.close()
        raise

    if _ASYNC_CLIENT is not None and _ASYNC_CLIENT_LOOP is loop:
        # 探活期间别的协程已建好：关掉自己这份，用赢家的。
        await client.close()
        return _ASYNC_CLIENT
    old_client = _ASYNC_CLIENT
    _ASYNC_CLIENT = client
    _ASYNC_CLIENT_LOOP = loop
    if old_client is not None:
        # 旧客户端属于另一个 loop：先原子切换再尽力关闭，避免切换期间并发竞态。
        try:
            await old_client.close()
        except Exception:  # noqa: BLE001 - 跨 loop 关闭可能失败，忽略
            pass
    return client


async def reset_async_client() -> None:
    """关闭并清空缓存的异步客户端（供服务关闭钩子与测试使用）。"""
    global _ASYNC_CLIENT, _ASYNC_CLIENT_LOOP
    client = _ASYNC_CLIENT
    _ASYNC_CLIENT = None
    _ASYNC_CLIENT_LOOP = None
    if client is not None:
        await client.close()


async def asearch(
    query_vec: np.ndarray,
    *,
    exact: bool,
    top_k: int = 20,
    query_filter: models.Filter | None = None,
    hnsw_ef: int = 128,
    client: AsyncQdrantClient | None = None,
) -> list[VectorHit]:
    """检索向量候选，返回按 `(-score, chunk_id)` 排序的命中列表。

    Args:
        query_vec: 已 L2 归一化的查询向量。
        exact: True 走全扫描，False 走 HNSW（仅规模化实验）。
        top_k: 返回条数上限。
        query_filter: 元数据等值过滤器。
        hnsw_ef: HNSW 搜索宽度，`exact=True` 时无效。
        client: 可选显式客户端（测试注入用）；None 时复用进程内实例。
    """
    client = client or await get_async_client()
    try:
        result = await client.query_points(
            collection_name=C.QDRANT_COLLECTION,
            query=query_vec.tolist(),
            limit=top_k,
            search_params=models.SearchParams(exact=exact, hnsw_ef=hnsw_ef),
            query_filter=query_filter,
            with_payload=PAYLOAD_FIELDS,
        )
    except (ApiException, httpx.HTTPError) as e:
        raise QdrantUnavailable(
            f"Qdrant 检索失败（{C.QDRANT_HOST}:{C.QDRANT_PORT}）：{type(e).__name__}: {e}"
        ) from e
    return _rank_hits(result.points)


async def ascan_points(
    client: AsyncQdrantClient | None = None, batch: int = 256
) -> list[ScannedChunk]:
    """全量扫描，返回按 chunk_id 升序的 payload 行（含 point_id）。"""
    client = client or await get_async_client()
    out: list[ScannedChunk] = []
    offset = None
    while True:
        try:
            points, offset = await client.scroll(
                C.QDRANT_COLLECTION, limit=batch, offset=offset, with_payload=True
            )
        except (ApiException, httpx.HTTPError) as e:
            raise QdrantUnavailable(
                f"Qdrant 扫描失败（{C.QDRANT_HOST}:{C.QDRANT_PORT}）：{type(e).__name__}: {e}"
            ) from e
        for p in points:
            pid = p.id
            if isinstance(pid, bool) or not isinstance(pid, int):
                raise QdrantPayloadError(f"扫描点 id 非整数：{pid!r}")
            payload = _checked_payload(p.payload, context=f"扫描点 id={pid}")
            row = dict(payload)
            row["point_id"] = pid
            out.append(cast(ScannedChunk, row))
        if offset is None:
            break
    out.sort(key=lambda r: r["chunk_id"])
    return out


async def arebuild_collection(
    client: AsyncQdrantClient,
    chunks: Sequence[Mapping[str, Any]],
    vectors: np.ndarray,
    batch_size: int = 64,
) -> RebuildResult:
    """全量重建集合（drop → create → payload 索引 → 分批 upsert），返回点数与维度摘要。"""
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正：{batch_size}")
    if vectors.ndim != 2:
        raise RuntimeError(f"向量矩阵必须是二维，实际 ndim={vectors.ndim}")
    if vectors.shape[0] != len(chunks):
        raise RuntimeError(f"向量数 {vectors.shape[0]} 与块数 {len(chunks)} 不符")

    collection = C.QDRANT_COLLECTION
    if await client.collection_exists(collection):
        await client.delete_collection(collection)

    await client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(
            size=int(vectors.shape[1]),
            distance=models.Distance.COSINE,
        ),
        hnsw_config=models.HnswConfigDiff(
            m=HNSW_M,
            ef_construct=HNSW_EF_CONSTRUCT,
            full_scan_threshold=C.QDRANT_FULL_SCAN_THRESHOLD_KB,
        ),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=C.QDRANT_INDEXING_THRESHOLD_KB,
        ),
        on_disk_payload=False,
    )

    for field, schema in PAYLOAD_INDEXES.items():
        await client.create_payload_index(
            collection_name=collection,
            field_name=field,
            field_schema=schema,
        )

    total_batches = (len(chunks) + batch_size - 1) // batch_size
    for bi, start in enumerate(range(0, len(chunks), batch_size), start=1):
        points = []
        for i in range(start, min(start + batch_size, len(chunks))):
            c = chunks[i]
            points.append(
                models.PointStruct(
                    id=i,
                    vector=vectors[i].tolist(),
                    payload={
                        "chunk_id": c["chunk_id"],
                        "doc_id": c["doc_id"],
                        "doc_title": c.get("doc_title", ""),
                        "status": c.get("status", ""),
                        "version": c.get("version", ""),
                        "effective_date": c.get("effective_date", ""),
                        "family": c.get("family", ""),
                        "section": c.get("section", ""),
                        "section_span": c.get("section_span", []),
                        "dup_group": c.get("dup_group", ""),
                        "is_template": bool(c.get("is_template", False)),
                        "char_len": int(c.get("char_len", 0)),
                        "page_start": int(c.get("page_start", 0)),
                        "text": c["text"],
                    },
                )
            )
        await client.upsert(collection, points=points, wait=True)
        if bi % 2 == 0 or bi == total_batches:
            _log.info("  写入 %d/%d", min(start + batch_size, len(chunks)), len(chunks))

    info = await client.get_collection(collection)
    return {"count": int(info.points_count or 0), "dim": int(vectors.shape[1])}


async def await_for_index(
    client: AsyncQdrantClient, expected: int, timeout: int = 90
) -> tuple[bool, int]:
    """轮询等待后台 HNSW 索引构建完成，返回 `(是否达标, 已索引点数)`。"""
    deadline = time.monotonic() + timeout
    n = 0
    while time.monotonic() < deadline:
        info = await client.get_collection(C.QDRANT_COLLECTION)
        n = info.indexed_vectors_count or 0
        if n >= expected:
            return True, n
        await asyncio.sleep(1)
    return False, n


async def adump_vectors(client: AsyncQdrantClient, batch: int = 256) -> np.ndarray:
    """全量读回集合向量并按 0-based 连续点 ID 组装为 float32 矩阵。"""
    collection = C.QDRANT_COLLECTION
    vectors_config = (await client.get_collection(collection)).config.params.vectors
    dim = cast(models.VectorParams, vectors_config).size
    total = (await client.count(collection, exact=True)).count
    out = np.zeros((total, dim), dtype=np.float32)
    seen: set[int] = set()

    offset = None
    while True:
        points, offset = await client.scroll(
            collection,
            limit=batch,
            offset=offset,
            with_payload=False,
            with_vectors=True,
        )
        for p in points:
            pid = p.id
            if isinstance(pid, bool) or not isinstance(pid, int) or not 0 <= pid < total:
                raise QdrantPayloadError(
                    f"向量点 ID 非连续整数或越界：{pid!r}（集合共 {total} 点）"
                )
            if pid in seen:
                raise QdrantPayloadError(f"向量点 ID 重复：{pid}")
            seen.add(pid)
            out[pid] = np.asarray(p.vector, dtype=np.float32)
        if offset is None:
            break
    if len(seen) != total:
        raise QdrantPayloadError(f"向量点不完整：期望 {total} 点，实际读回 {len(seen)} 点")
    return out


# ---------------------------------------------------------------- 在线增量维护（无停机热更新）
_DYNAMIC_POINT_ID_OFFSET = 1_000_000
_POINT_ID_MASK = (1 << 62) - 1


def stable_point_id(chunk_id: str) -> int:
    """为在线增量写入的块生成确定性 uint64 点 ID（避开离线连续下标区 0..999999）。"""
    digest = hashlib.sha256(chunk_id.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big") & _POINT_ID_MASK
    return _DYNAMIC_POINT_ID_OFFSET + (raw % (_POINT_ID_MASK - _DYNAMIC_POINT_ID_OFFSET))


async def aupsert_doc_chunks(
    doc_id: str,
    chunks: Sequence[Mapping[str, Any]],
    vectors: np.ndarray,
    *,
    batch_size: int = 64,
    client: AsyncQdrantClient | None = None,
) -> int:
    """增量覆盖写入单个文档的所有分块（先按 `doc_id` 删旧点，再按批写入新点）。

    注：Qdrant 不支持跨 delete/upsert 的原子事务；若写入中途失败，需由调用方重试。
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"块数 {len(chunks)} 与向量数 {len(vectors)} 不一致")
    cli = client if client is not None else await get_async_client()
    collection = C.QDRANT_COLLECTION
    flt = build_filter(doc_id=doc_id)
    try:
        if flt is not None:
            await cli.delete(
                collection,
                points_selector=models.FilterSelector(filter=flt),
                wait=True,
            )
        if not chunks:
            return 0
        points = [
            models.PointStruct(
                id=stable_point_id(str(c["chunk_id"])),
                vector=vectors[i].tolist(),
                payload={
                    "chunk_id": str(c["chunk_id"]),
                    "doc_id": str(c["doc_id"]),
                    "doc_title": str(c.get("doc_title") or ""),
                    "status": str(c.get("status") or ""),
                    "version": str(c.get("version") or ""),
                    "effective_date": str(c.get("effective_date") or ""),
                    "family": str(c.get("family") or ""),
                    "section": str(c.get("section") or ""),
                    "section_span": list(c.get("section_span") or []),
                    "dup_group": str(c.get("dup_group") or ""),
                    "is_template": bool(c.get("is_template", False)),
                    "char_len": int(c.get("char_len", len(str(c.get("text") or "")))),
                    "page_start": int(c.get("page_start", 1)),
                    "text": str(c["text"]),
                },
            )
            for i, c in enumerate(chunks)
        ]
        step = max(1, batch_size)
        for start in range(0, len(points), step):
            await cli.upsert(collection, points=points[start : start + step], wait=True)
    except (ApiException, httpx.HTTPError, OSError) as e:
        raise QdrantUnavailable(f"Qdrant 增量写入文档 {doc_id} 失败: {e}") from e
    return len(points)


async def aupdate_doc_status(
    doc_id: str,
    status: str,
    *,
    client: AsyncQdrantClient | None = None,
) -> None:
    """毫秒级在线更新单个文档所有分块的 `status` 字段（无需重算向量）。"""
    cli = client if client is not None else await get_async_client()
    flt = build_filter(doc_id=doc_id)
    if flt is None:
        return
    try:
        await cli.set_payload(
            C.QDRANT_COLLECTION,
            payload={"status": status},
            points=flt,
            wait=True,
        )
    except (ApiException, httpx.HTTPError, OSError) as e:
        raise QdrantUnavailable(f"Qdrant 更新文档 {doc_id} 状态失败: {e}") from e


async def adelete_doc(
    doc_id: str,
    *,
    client: AsyncQdrantClient | None = None,
) -> None:
    """在线删除单个文档在向量库中的全部点。"""
    cli = client if client is not None else await get_async_client()
    flt = build_filter(doc_id=doc_id)
    if flt is None:
        return
    try:
        await cli.delete(
            C.QDRANT_COLLECTION,
            points_selector=models.FilterSelector(filter=flt),
            wait=True,
        )
    except (ApiException, httpx.HTTPError, OSError) as e:
        raise QdrantUnavailable(f"Qdrant 删除文档 {doc_id} 失败: {e}") from e
