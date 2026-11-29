"""Qdrant 向量库封装：连接、建集合、灌入、检索、过滤。

调用约定：
- 点 ID 等于 chunks.jsonl 的行序（去掉 meta），业务标识见 payload.chunk_id；
- 检索必须显式指定 exact，不设默认值。评测与产品入口当前都走 `True`——
  491 点下 exact 精度不劣、延迟相当（p50 1.6 vs 1.5 ms），ANN 只用于规模化实验
  （CLI `--ann`），其召回损失见 `data/eval/reports/qdrant_ef_curve.md`。

**只有异步客户端**：`AsyncQdrantClient` 覆盖检索、全量扫描、建库与读向量，
离线作业也走同一套 `await`——同步客户端在事件循环里会阻塞，删掉它就不必维护
两份实现。排序与字段投影抽成 `_rank_hits` 单点实现，并列打破口径只有一份。

**代理由运行环境处理**（`NO_PROXY`），项目不介入。注意 qdrant-client 底层是
httpx，默认 `trust_env=True`，会读 `HTTP_PROXY`/`HTTPS_PROXY`——若 shell 里有代理
且没把 `localhost` 排除，连本地 Qdrant 也会被转发出去。这是环境配置问题。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable
from typing import Any, Protocol, cast

import numpy as np
from qdrant_client import AsyncQdrantClient, models

from src.infra import settings as C


class _ScoredPoint(Protocol):
    """检索命中点的最小结构（qdrant_client 的 ScoredPoint 满足它）。

    用 Protocol 而非 Any：返回类型（qdrant_client 的 ScoredPoint）结构固定，
    结构化类型比 Any 更能表达「只需要 score 与 payload」。
    """

    @property
    def score(self) -> float:
        """相关性分数。"""
        ...

    @property
    def payload(self) -> dict[str, Any] | None:
        """块的元数据与正文。"""
        ...


# 库代码只写日志，不 print；离线建库的进度由 src.ingestion.indexer 的 CLI
# 配置 logging 后照常可见（在线链不会触发这里的分支）。
_log = logging.getLogger(__name__)

# 集合名来自 .env（QDRANT_COLLECTION），离线建库与在线检索共用同一份。
# 保留模块级别名：ingestion / evals 都按 vs.COLLECTION 引用，不必逐处改。
COLLECTION = C.QDRANT_COLLECTION

# 检索时默认带回的 payload 字段（正文要给生成层用，元数据要给溯源和过滤用）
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

# 建 payload 索引的字段。491 点下收益接近于零，建它是为了过滤手段本身正确、
# 以及规模扩大时不用改设计。effective_date 用 keyword 而非 datetime，
# 因为有「长期有效」「未生效」这类非日期值。
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "status": models.PayloadSchemaType.KEYWORD,
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "family": models.PayloadSchemaType.KEYWORD,
    "dup_group": models.PayloadSchemaType.KEYWORD,
    "is_template": models.PayloadSchemaType.BOOL,
    # effective_date 建了索引但**不在 PAYLOAD_FIELDS**，故检索结果取不回该字段；
    # 目前也没有按日期过滤的代码（normalize 的 date_hint 只用于判 time_mode）。
    # 保留索引是为将来做日期区间过滤预留，**不是已具备的能力**。
    "effective_date": models.PayloadSchemaType.KEYWORD,
}


class QdrantUnavailable(RuntimeError):
    """连不上 Qdrant。最常见原因是容器没起。"""


class QdrantPayloadError(RuntimeError):
    """命中点的 payload 不合契约：缺 `chunk_id` 或整块缺失。

    与 `QdrantUnavailable` 分开：那是「服务没起来」，这是「数据建错了」。
    两者的处置完全不同（重启容器 vs 重建索引），合并会让排障走错方向。
    """


def _checked_payload(payload: object, *, context: str) -> dict[str, Any]:
    """校验 Qdrant payload 的最小检索契约，供检索与扫描共用。"""
    if not isinstance(payload, dict):
        raise QdrantPayloadError(f"{context}缺少 payload，集合可能建错")
    chunk_id = payload.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise QdrantPayloadError(f"{context} payload 缺 chunk_id：{sorted(payload)}")
    return payload


# ------------------------------------------------------------------ 建库
def build_filter(**eq_fields: str | int | bool | None) -> models.Filter | None:
    """按等值条件构造 Qdrant 过滤器；传入空值的字段不参与过滤。

    值类型放宽到 str/int/bool：payload 里 `is_template` 是 bool、`char_len` 是
    int，只标 str 会让「按布尔过滤」在类型层就写不出来。Qdrant 的 `MatchValue`
    原生支持这三种标量。
    """
    conditions: list[models.Condition] = [
        models.FieldCondition(key=k, match=models.MatchValue(value=v))
        for k, v in eq_fields.items()
        if v not in (None, "")
    ]
    return models.Filter(must=conditions) if conditions else None


def _rank_hits(points: Iterable[_ScoredPoint]) -> list[dict[str, Any]]:
    """把 Qdrant 返回点整理成确定性排序的命中列表。

    **并列必须自己打破**：Qdrant 对同分点的返回序不保证稳定（语料有 57 组
    完全同文块，实测同分三块返回 A79/A78/A77 降序）。rank 会进 RRF 的
    1/(k+rank)，一旦依赖服务端顺序，融合分就随之漂移，下游 det_sort 无从
    补救。口径与 bm25.BM25Index.search 一致。

    结构违规在这里翻译成带上下文的错误：payload 缺失会让 `**` 抛裸
    `TypeError`、缺 `chunk_id` 会抛裸 `KeyError`，两者都看不出是「集合建错」
    还是「代码 bug」。
    """
    rows: list[dict[str, Any]] = []
    for p in points:
        payload = _checked_payload(p.payload, context=f"命中点 score={p.score}")
        rows.append({"score": float(p.score), **payload})
    rows.sort(key=lambda h: (-h["score"], h["chunk_id"]))
    return [{"rank": rank, **h} for rank, h in enumerate(rows, start=1)]


# ───────────────────── 异步客户端与入口 ─────────────────────
#
# 检索、全量扫描、建库、读向量都走 AsyncQdrantClient：在线链与离线作业
# 共用一份传输层，避免「两套实现只有一边被修好」。

_ASYNC_CLIENT: AsyncQdrantClient | None = None
_ASYNC_CLIENT_LOOP: asyncio.AbstractEventLoop | None = None


async def get_async_client() -> AsyncQdrantClient:
    """返回异步 Qdrant 客户端（按事件循环复用；连不上时抛 QdrantUnavailable）。

    **传输层写死 HTTP**：asyncio 下 grpc.aio 通道与事件循环的绑定在多 loop 场景
    （测试、CLI、uvicorn reload）里不稳定，而 491 点 exact 检索下 HTTP 与 gRPC
    延迟相当（见模块头）。`QDRANT_PREFER_GRPC` 已随同步客户端一起移除，不让
    传输层随 `.env` 漂移，否则延迟对比不可复现。

    两条并发纪律：
    - **缓存绑定事件循环**：httpx 连接池绑 loop，跨 loop 复用会
      `Event loop is closed`。loop 变了就重建（测试/CLI 多 loop 场景）。
    - **冷启动竞态关掉落败者**：两个协程同时探活时，后完成者发现缓存已被
      填好就关闭自己新建的客户端，不泄漏连接。不用模块级 asyncio.Lock——
      它首次 await 时绑 loop，跨 loop 复用同样会炸。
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

    if _ASYNC_CLIENT is not None and _ASYNC_CLIENT_LOOP is loop:
        # 探活期间别的协程已建好：关掉自己这份，用赢家的。
        await client.close()
        return _ASYNC_CLIENT
    if _ASYNC_CLIENT is not None:
        # 旧客户端属于另一个 loop：尽力关闭，失败也不影响本 loop 新建。
        try:
            await _ASYNC_CLIENT.close()
        except Exception:  # noqa: BLE001 - 跨 loop 关闭可能失败，忽略
            pass
    _ASYNC_CLIENT = client
    _ASYNC_CLIENT_LOOP = loop
    return client


async def reset_async_client() -> None:
    """关闭并丢弃异步客户端。服务关闭钩子与测试用。"""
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
) -> list[dict[str, Any]]:
    """检索，返回按 (-score, chunk_id) 确定性排序的结果，rank 即该序名次。

    Args:
        query_vec: 查询向量（已 L2 归一）。
        exact: True 全扫描，False 走 HNSW（仅规模化实验）。
        top_k: 返回条数。
        query_filter: 元数据等值过滤器。
        hnsw_ef: HNSW 搜索宽度，exact=True 时无效。
        client: 显式客户端（测试打桩用）；None 时取进程内复用实例。

    Returns:
        按 (-score, chunk_id) 排序的命中列表，含 rank。
    """
    client = client or await get_async_client()
    result = await client.query_points(
        collection_name=COLLECTION,
        query=query_vec.tolist(),
        limit=top_k,
        search_params=models.SearchParams(exact=exact, hnsw_ef=hnsw_ef),
        query_filter=query_filter,
        with_payload=PAYLOAD_FIELDS,
    )
    return _rank_hits(result.points)


async def ascan_points(
    client: AsyncQdrantClient | None = None, batch: int = 256
) -> list[dict[str, Any]]:
    """全量扫描，返回按 chunk_id 升序的 payload 行（含 point_id）。"""
    client = client or await get_async_client()
    out: list[dict[str, Any]] = []
    offset = None
    while True:
        points, offset = await client.scroll(
            COLLECTION, limit=batch, offset=offset, with_payload=True
        )
        for p in points:
            payload = _checked_payload(p.payload, context=f"扫描点 id={p.id}")
            row = dict(payload)
            row["point_id"] = int(p.id)
            out.append(row)
        if offset is None:
            break
    out.sort(key=lambda r: r["chunk_id"])
    return out


async def arebuild_collection(
    client: AsyncQdrantClient,
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
    batch_size: int = 64,
) -> dict[str, Any]:
    """全量重建集合：drop → create → 建 payload 索引 → 分批 upsert。幂等。

    写入内容（点 ID、payload 字段、HNSW/优化器阈值）是建库契约的一部分：
    改了它，重建前后的集合就不再可比，450 题指标也随之失去基线。
    """
    if vectors.shape[0] != len(chunks):
        raise RuntimeError(f"向量数 {vectors.shape[0]} 与块数 {len(chunks)} 不符")

    if await client.collection_exists(COLLECTION):
        await client.delete_collection(COLLECTION)

    await client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=int(vectors.shape[1]),
            distance=models.Distance.COSINE,
        ),
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=100,
            full_scan_threshold=C.QDRANT_FULL_SCAN_THRESHOLD_KB,
        ),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=C.QDRANT_INDEXING_THRESHOLD_KB,
        ),
        on_disk_payload=False,
    )

    for field, schema in PAYLOAD_INDEXES.items():
        await client.create_payload_index(
            collection_name=COLLECTION,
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
        await client.upsert(COLLECTION, points=points, wait=True)
        if bi % 2 == 0 or bi == total_batches:
            _log.info("  写入 %d/%d", min(start + batch_size, len(chunks)), len(chunks))

    info = await client.get_collection(COLLECTION)
    return {"count": info.points_count, "dim": vectors.shape[1]}


async def await_for_index(
    client: AsyncQdrantClient, expected: int, timeout: int = 90
) -> tuple[bool, int]:
    """异步等后台优化器建好 HNSW 索引，返回（是否成功, 已索引点数）。"""
    deadline = time.time() + timeout
    n = 0
    while time.time() < deadline:
        info = await client.get_collection(COLLECTION)
        n = info.indexed_vectors_count or 0
        if n >= expected:
            return True, n
        await asyncio.sleep(1)
    return False, n


async def adump_vectors(client: AsyncQdrantClient, batch: int = 256) -> np.ndarray:
    """异步读回全部向量，按点 ID 升序组成矩阵。"""
    vectors_config = (await client.get_collection(COLLECTION)).config.params.vectors
    dim = cast(models.VectorParams, vectors_config).size
    total = (await client.count(COLLECTION, exact=True)).count
    out = np.zeros((total, dim), dtype=np.float32)

    offset = None
    while True:
        points, offset = await client.scroll(
            COLLECTION,
            limit=batch,
            offset=offset,
            with_payload=False,
            with_vectors=True,
        )
        for p in points:
            out[int(p.id)] = np.asarray(p.vector, dtype=np.float32)
        if offset is None:
            break
    return out
