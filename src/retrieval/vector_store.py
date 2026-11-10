"""Qdrant 向量库封装：建集合、灌入、检索、过滤。

设计依据 docs/09-Qdrant向量库设计.md。三条要点：

1. **点 ID 用 uint64 序号**，与 chunks.jsonl 行序（去掉 meta）一一对应，
   便于和 vectors.npy 做逐题一致性校验。业务标识 `chunk_id` 放在 payload 里。
2. **text 也存 payload**，避免「Qdrant 返回 id → 回查 chunks.jsonl」的双源结构。
   两处存同一份正文就有漂移可能，只在一处存则不可能。
3. **exact 参数是一等公民**：`exact=True` 强制暴力扫描，与 numpy 结果一致，
   用于评测基准；`exact=False` 走 HNSW，是产品路径。两者之差即 ANN 召回损失。
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import numpy as np
from qdrant_client import QdrantClient, models

from src.core import config as C
from src.ingestion.indexer import sha256_of

COLLECTION = "bank_chunks_v1"

# httpx 默认 trust_env=True，会读 HTTP_PROXY/HTTPS_PROXY，把发往 localhost 的请求
# 也交给系统代理——而本机 Qdrant 根本不该走代理。QdrantClient 不接受 trust_env
# 参数，所以只能通过 NO_PROXY 让本地地址直连。用增量合并，不覆盖已有配置。
_LOCAL_HOSTS = "localhost,127.0.0.1,::1"


def _bypass_proxy_for_localhost() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(key, "")
        if "127.0.0.1" not in existing:
            os.environ[key] = f"{existing},{_LOCAL_HOSTS}".strip(",")


_bypass_proxy_for_localhost()

# 检索时默认带回的 payload 字段（正文要给生成层用，元数据要给溯源和过滤用）
PAYLOAD_FIELDS = [
    "chunk_id", "doc_id", "doc_title", "status", "version",
    "family", "section", "section_span", "dup_group", "is_template",
    "char_len", "page_start", "text",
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
    "effective_date": models.PayloadSchemaType.KEYWORD,
}


class QdrantUnavailable(RuntimeError):
    """连不上 Qdrant。最常见原因是容器没起。"""


_CLIENT: QdrantClient | None = None


def get_client(url: str | None = None, prefer_grpc: bool | None = None) -> QdrantClient:
    """返回 Qdrant 客户端，**默认复用同一个实例**。

    复用不只是省一次对象构造：每次构造都会重建连接池，且下面的健康检查
    （`get_collections`）本身就是一次 RPC。实测每次新建多开销约 **30 ms**
    （31.4 vs 1.6 ms）——比换 gRPC 省下的 3.4 ms 大一个量级。

    传入 `url` 时总是新建（用于连别的实例，如测试）。
    """
    global _CLIENT
    if url is None and _CLIENT is not None:
        return _CLIENT

    prefer_grpc = C.QDRANT_PREFER_GRPC if prefer_grpc is None else prefer_grpc
    if url:
        client = QdrantClient(url=url, timeout=C.QDRANT_TIMEOUT)
    else:
        client = QdrantClient(
            host=C.QDRANT_HOST,
            port=C.QDRANT_PORT,
            grpc_port=C.QDRANT_GRPC_PORT,
            prefer_grpc=prefer_grpc,
            timeout=C.QDRANT_TIMEOUT,
        )
    try:
        client.get_collections()
    except Exception as e:  # noqa: BLE001 - 要把底层异常翻译成可操作的提示
        raise QdrantUnavailable(
            f"无法连接 Qdrant（{C.QDRANT_HOST}:{C.QDRANT_PORT}"
            f"{' / gRPC ' + str(C.QDRANT_GRPC_PORT) if prefer_grpc else ''}）。"
            f"容器是否在运行？\n"
            f"  docker ps | grep qdrant\n"
            f"  docker run -d --name qdrant -p 6333:6333 -p 6334:6334 "
            f'-v "<项目>/data/index/qdrant:/qdrant/storage" qdrant/qdrant:latest\n'
            f"底层错误：{type(e).__name__}: {e}"
        ) from e

    if url is None:
        _CLIENT = client
    return client


def reset_client() -> None:
    """丢弃缓存的客户端。测试或多实例切换时用。"""
    global _CLIENT
    _CLIENT = None


# ------------------------------------------------------------------ 建库
def rebuild_collection(
    client: QdrantClient,
    chunks: list[dict],
    vectors: np.ndarray,
    batch_size: int = 64,
) -> dict:
    """全量重建：drop → create → 建 payload 索引 → 分批 upsert。

    幂等：重复执行结果一致。491 块重建只需数秒，不做增量。
    """
    if vectors.shape[0] != len(chunks):
        raise RuntimeError(f"向量数 {vectors.shape[0]} 与块数 {len(chunks)} 不符")

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=int(vectors.shape[1]),
            distance=models.Distance.COSINE,
        ),
        # 两个阈值必须下调，否则 2 MB 的集合既不建索引、查询也走全扫描，
        # exact 与 ANN 变成同一条路径，"ANN 召回损失"就成了假象。详见 config 注释。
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
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field,
            field_schema=schema,
        )

    total_batches = (len(chunks) + batch_size - 1) // batch_size
    for bi, start in enumerate(range(0, len(chunks), batch_size), start=1):
        points = []
        for i in range(start, min(start + batch_size, len(chunks))):
            c = chunks[i]
            points.append(models.PointStruct(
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
            ))
        client.upsert(COLLECTION, points=points, wait=True)
        if bi % 2 == 0 or bi == total_batches:
            print(f"  写入 {min(start + batch_size, len(chunks))}/{len(chunks)}", flush=True)

    info = client.get_collection(COLLECTION)
    return {"count": info.points_count, "dim": vectors.shape[1]}


# ------------------------------------------------------------------ 检索
def wait_for_index(client: QdrantClient, expected: int, timeout: int = 90) -> tuple[bool, int]:
    """等优化器把 HNSW 索引建好。

    `create_collection` 里设 `indexing_threshold` 只是"允许建"，真正建索引是后台
    optimizer 异步做的。不等它，`indexed_vectors_count` 会是 0——此时标称的 ANN
    查询仍然走全扫描，exact/ANN 对照会得到"完全一致"的假结论。
    """
    deadline = time.time() + timeout
    n = 0
    while time.time() < deadline:
        info = client.get_collection(COLLECTION)
        n = info.indexed_vectors_count or 0
        if n >= expected:
            return True, n
        time.sleep(1)
    return False, n


def build_filter(**eq_fields) -> models.Filter | None:
    """按等值条件构造过滤器，如 build_filter(status="现行有效")。空值表示不过滤。"""
    conditions = [
        models.FieldCondition(key=k, match=models.MatchValue(value=v))
        for k, v in eq_fields.items() if v not in (None, "")
    ]
    return models.Filter(must=conditions) if conditions else None


def search(
    client: QdrantClient,
    query_vec: np.ndarray,
    *,
    exact: bool,
    top_k: int = 20,
    query_filter: models.Filter | None = None,
    hnsw_ef: int = 128,
) -> list[dict]:
    """检索，返回按分数降序的 dict 列表。

    `exact` 刻意**不给默认值**，强制调用方每次声明。原因是两种误用的代价不对称：

    - 评测忘了传 `exact=True` → 指标混入 ANN 误差（0–0.4pp），而且**看不出来**，
      因为 ANN 的结果本身完全正常，不会报错；
    - 产品忘了传 `exact=False` → 只是少了 0.0X ms，无实质损失。

    所以不给默认值。两条路径的约定：

    - **评测 / 实验**：`exact=True`，全扫描，与 numpy 逐题可比、可归因
    - **产品 / 演示**：`exact=False`，走 HNSW。ef=128 时指标与 exact 持平
      （实测差异 0–0.4pp，在噪声内），而语料扩大后会自动受益
    """
    result = client.query_points(
        collection_name=COLLECTION,
        query=query_vec.tolist(),
        limit=top_k,
        search_params=models.SearchParams(exact=exact, hnsw_ef=hnsw_ef),
        query_filter=query_filter,
        with_payload=PAYLOAD_FIELDS,
    )
    return [
        {"score": float(p.score), "rank": rank, **p.payload}
        for rank, p in enumerate(result.points, start=1)
    ]


# ------------------------------------------------------------------ 元数据与失效
def write_meta(chunks_sha: str, vectors_sha: str, count: int, dim: int) -> None:
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "collection": COLLECTION,
        "count": count,
        "dim": dim,
        "model": C.EMBEDDING_MODEL,
        "metric": "cosine",
        "query_prefix_mode": C.QUERY_PREFIX_MODE,
        "chunks_sha256": chunks_sha,
        "vectors_sha256": vectors_sha,
        "hnsw": {"m": 16, "ef_construct": 100},
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    C.QDRANT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def check_fresh() -> tuple[bool, str]:
    """比对 chunks.jsonl 的指纹，判断当前 collection 是否还能用。

    不用时间戳判断——重跑一次时间就变，但内容可能没变（S2 已经踩过这个坑）。
    """
    if not C.QDRANT_META.exists():
        return False, "缺少 qdrant_meta.json，需要重建"
    meta = json.loads(C.QDRANT_META.read_text(encoding="utf-8"))
    current = sha256_of(C.CHUNKS)
    if meta.get("chunks_sha256") != current:
        return False, "chunks.jsonl 已变化，collection 需重建"
    return True, "ok"
