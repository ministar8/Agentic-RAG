"""索引只读自检：向量层（I1–I7）与集合层（Q1–Q5）断言。

`avector_checks` 校验内存向量矩阵，`acollection_checks` 校验落库后的 Qdrant 集合；
所有检查均只读不写，结果由 `indexer` 统一判决并写入构建报告。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import CollectionInfo

from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts
from src.ingestion.contract import ChunkRecord

# 断言三元组：(断言名, 是否通过, 实测展示串)。
Check = tuple[str, bool, str]


def _sample_indices(total: int, count: int) -> np.ndarray:
    """在 `[0, total)` 内等间隔取不超过 `total` 个唯一整数下标。"""
    if total <= 0 or count <= 0:
        return np.array([], dtype=int)
    return np.linspace(0, total - 1, min(total, count)).astype(int)


def self_retrieval_check(
    vectors: np.ndarray, chunks: list[ChunkRecord], k: int = 20
) -> dict[str, Any]:
    """等间隔抽样自检索，验证归一化向量至少能把自己（或同重复组块）排到 top-1。

    Args:
        vectors: `(n, dim)` 归一化向量矩阵，行序须与 `chunks` 一致。
        chunks: 块记录列表。
        k: 等间隔抽样块数，默认 20。

    Returns:
        含 `sampled`、`perfect`、`same_group` 的统计字典。
    """
    # 等间隔抽样以覆盖各文档族（块序即文档序）。
    idx = _sample_indices(len(chunks), k)
    perfect = 0
    same_group = 0

    for i in idx:
        scores = vectors @ vectors[i]
        if abs(float(scores[i]) - 1.0) <= C.NORM_TOLERANCE:
            perfect += 1

        top = int(np.argmax(scores))
        gi, gt = chunks[i]["dup_group"], chunks[top]["dup_group"]
        # 同重复组模板块余弦同为 1.0，并列第一不算失败。
        if top == i or (gi and gi == gt):
            same_group += 1

    return {
        "sampled": len(idx),
        "perfect": perfect,
        "same_group": same_group,
    }


def duplicate_impact(
    vectors: np.ndarray, chunks: list[ChunkRecord], topk: int = 5
) -> dict[str, Any]:
    """抽样统计近重复块对 top-k 邻域的挤占情况，用于评估排序层降权需求（非索引缺陷）。

    Args:
        vectors: `(n, dim)` 归一化向量矩阵。
        chunks: 块记录列表，`dup_group` 为空表示不属于任何重复组。
        topk: 考察的邻居数，默认 5。

    Returns:
        含 `probes`、`avg_occupied`、`worst`、`full_occupied` 的统计字典。
    """
    probe_idx = _sample_indices(len(chunks), 20)
    if len(probe_idx) == 0:
        return {"probes": 0, "avg_occupied": 0.0, "worst": 0, "full_occupied": 0}
    occupied: list[int] = []
    for i in probe_idx:
        group = chunks[i]["dup_group"]
        if not group:
            occupied.append(0)
            continue
        scores = vectors @ vectors[i]

        top = [int(k) for k in np.argsort(-scores)[: topk + 1] if int(k) != i][:topk]
        occupied.append(sum(1 for k in top if chunks[k]["dup_group"] == group))

    return {
        "probes": len(probe_idx),
        "avg_occupied": sum(occupied) / len(occupied),
        "worst": max(occupied),
        "full_occupied": sum(1 for x in occupied if x == topk),
    }


async def avector_checks(
    vectors: np.ndarray, chunks: list[ChunkRecord], texts: list[str]
) -> list[Check]:
    """执行向量层 I1–I7 断言（形状、维度、L2 范数、有限值、dtype、重编码稳定性、自检索）。

    Args:
        vectors: `(n, dim)` 归一化向量矩阵，行序须与 `chunks` 一致。
        chunks: 块记录列表。
        texts: 块正文列表，取首条连编两次作 I6 稳定性探针。

    Returns:
        断言三元组列表；任一项失败均阻止落库。
    """
    if not texts:
        return _assert_vectors(vectors, chunks, 0.0)
    # 仅探首条以控制 TEI 调用开销，足以捕获批处理或 float16 抖动。
    probe = texts[0]
    v1 = (await aembed_texts([probe]))[0]
    v2 = (await aembed_texts([probe]))[0]
    return _assert_vectors(vectors, chunks, float(v1 @ v2))


def _assert_vectors(
    vectors: np.ndarray, chunks: list[ChunkRecord], stability: float
) -> list[Check]:
    """I1–I7 断言判定本体。"""
    is_2d = vectors.ndim == 2
    n_rows = vectors.shape[0] if vectors.ndim >= 1 else 0
    dim = vectors.shape[1] if is_2d else 0
    finite = bool(np.isfinite(vectors).all()) if vectors.size else False

    if is_2d and n_rows > 0:
        norms = np.linalg.norm(vectors, axis=1)
        # float32 归一化范数存在 1e-7 量级舍入误差，按 NORM_TOLERANCE 容差判定。
        norm_dev = float(np.abs(norms - 1.0).max())
        norm_ok = norm_dev < C.NORM_TOLERANCE
        norm_detail = f"最大偏差 {norm_dev:.2e}"
    else:
        norm_ok = False
        norm_detail = f"非法形状 {vectors.shape}"

    if is_2d and n_rows == len(chunks) and n_rows > 0:
        selfcheck = self_retrieval_check(vectors, chunks)
        self_ok = selfcheck["perfect"] == selfcheck["sampled"]
        self_detail = f"{selfcheck['perfect']}/{selfcheck['sampled']}"
        top_ok = selfcheck["same_group"] == selfcheck["sampled"]
        top_detail = f"{selfcheck['same_group']}/{selfcheck['sampled']}"
    else:
        self_ok = False
        self_detail = "跳过（向量形状或数量异常）"
        top_ok = False
        top_detail = "跳过（向量形状或数量异常）"

    return [
        (
            "I1 向量数 = 块数",
            is_2d and n_rows == len(chunks) and n_rows > 0,
            f"{n_rows} vs {len(chunks)}",
        ),
        ("I2 维度", is_2d and dim == C.EMBEDDING_DIM, str(dim)),
        ("I3 每行 L2 范数", norm_ok, norm_detail),
        ("I4 无 NaN/Inf", finite, "ok" if finite else "发现非有限值或空矩阵"),
        ("I5 dtype = float32", vectors.dtype == np.float32, str(vectors.dtype)),
        ("I6 重编码稳定性", stability > 0.9999, f"余弦 {stability:.6f}"),
        ("I7a 自得分 = 1.0", self_ok, self_detail),
        ("I7b top-1 与自己同组", top_ok, top_detail),
    ]


async def acollection_checks(
    client: AsyncQdrantClient,
    col: CollectionInfo,
    chunks: list[ChunkRecord],
    dim: int,
    idx_ok: bool,
    idx_n: int,
    sample: int = 20,
) -> list[Check]:
    """执行集合层 Q1–Q5 断言（点数、维度/距离、抽样正文与必填 payload、HNSW 就绪）。

    点 ID 直接等于块下标（见 `vectorstore.arebuild_collection`），可直接按抽样下标回捞。

    Args:
        client: 异步 Qdrant 客户端。
        col: `client.get_collection` 返回的集合快照。
        chunks: 块记录列表，顺序须与写入一致。
        dim: 期望维度（取自实际向量矩阵）。
        idx_ok: HNSW 是否在等待窗口内建成。
        idx_n: 已索引向量数，仅用于报告展示。
        sample: 抽样回捞块数，默认 20。

    Returns:
        断言三元组列表；Q5 失败表示 ANN 退化为全扫描，不影响数据正确性。
    """
    ids = _sample_indices(len(chunks), sample)
    fetched = (
        await client.retrieve(
            C.QDRANT_COLLECTION,
            ids=[int(i) for i in ids],
            with_payload=True,
            with_vectors=False,
        )
        if len(ids) > 0
        else []
    )
    return _assert_collection(fetched, col, chunks, dim, idx_ok, idx_n, ids)


def _assert_collection(
    fetched: list[Any],
    col: CollectionInfo,
    chunks: list[ChunkRecord],
    dim: int,
    idx_ok: bool,
    idx_n: int,
    ids: np.ndarray,
) -> list[Check]:
    """Q1–Q5 断言判定本体。"""
    vec_cfg = col.config.params.vectors
    by_id = {p.id: (p.payload or {}) for p in fetched}
    required = set(vs.PAYLOAD_FIELDS)
    text_mismatch = [
        chunks[i]["chunk_id"] for i in ids if by_id.get(int(i), {}).get("text") != chunks[i]["text"]
    ]
    missing = [chunks[i]["chunk_id"] for i in ids if required - set(by_id.get(int(i), {}))]

    return [
        ("Q1 点数 = 块数", col.points_count == len(chunks), f"{col.points_count} vs {len(chunks)}"),
        (
            "Q2 维度与距离",
            getattr(vec_cfg, "size", 0) == dim
            and str(getattr(vec_cfg, "distance", "")).upper().endswith("COSINE"),
            f"{getattr(vec_cfg, 'size', '?')} / {getattr(vec_cfg, 'distance', '?')}",
        ),
        (
            "Q3 text 与源数据一致",
            not text_mismatch,
            f"抽查 {len(ids)} 块" + (f"，不一致 {text_mismatch[:3]}" if text_mismatch else ""),
        ),
        ("Q4 必填 payload 字段齐全", not missing, "ok" if not missing else str(missing[:3])),
        (
            "Q5 HNSW 索引已建立",
            idx_ok,
            f"indexed_vectors_count={idx_n}/{len(chunks)}"
            + ("" if idx_ok else "（未建成，ANN 对照将失效）"),
        ),
    ]
