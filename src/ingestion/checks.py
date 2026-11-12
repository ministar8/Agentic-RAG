"""建索引过程的正确性校验：编码结果与 Qdrant 集合。

断言按被测对象分组，indexer 只负责调用与汇总。
数据契约（chunks.jsonl 的字段与自洽性）在 chunks.load_chunks() 读取时校验，不在这里。
"""

from __future__ import annotations

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import CollectionInfo

from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import embed_texts

Check = tuple[str, bool, str]  # (名称, 是否通过, 实测描述)


def self_retrieval_check(vectors: np.ndarray, chunks: list[dict], k: int = 20) -> dict:
    """自检索检查：自得分应为满分，top-1 应落在同一重复组内。"""
    idx = np.linspace(0, len(chunks) - 1, k).astype(int)
    perfect = 0
    same_group = 0
    bad_self: list[str] = []
    bad_top: list[str] = []

    for i in idx:
        scores = vectors @ vectors[i]
        if scores[i] >= 1.0 - C.NORM_TOLERANCE:
            perfect += 1
        else:
            bad_self.append(f"{chunks[i]['chunk_id']}={scores[i]:.6f}")

        top = int(np.argmax(scores))
        gi, gt = chunks[i]["dup_group"], chunks[top]["dup_group"]
        if top == i or (gi and gi == gt):
            same_group += 1
        else:
            bad_top.append(f"{chunks[i]['chunk_id']} → {chunks[top]['chunk_id']}")

    return {
        "sampled": len(idx),
        "perfect": perfect,
        "same_group": same_group,
        "bad_self": bad_self,
        "bad_top": bad_top,
    }


def duplicate_impact(vectors: np.ndarray, chunks: list[dict], topk: int = 5) -> dict:
    """统计样本块做 top-k 检索时，名额被自身重复组占用的比例。"""
    probe_idx = np.linspace(0, len(chunks) - 1, 20).astype(int)
    occupied: list[int] = []
    for i in probe_idx:
        group = chunks[i]["dup_group"]
        if not group:
            occupied.append(0)
            continue
        scores = vectors @ vectors[i]
        top = np.argsort(-scores)[:topk]
        occupied.append(sum(1 for k in top if chunks[k]["dup_group"] == group))

    return {
        "probes": len(probe_idx),
        "avg_occupied": sum(occupied) / len(occupied),
        "worst": max(occupied),
        "full_occupied": sum(1 for x in occupied if x == topk),
    }


def vector_checks(vectors: np.ndarray, chunks: list[dict], texts: list[str]) -> list[Check]:
    """编码结果的属性：形状、数值、确定性、自检索。"""
    norms = np.linalg.norm(vectors, axis=1)
    norm_dev = float(np.abs(norms - 1.0).max())
    finite = bool(np.isfinite(vectors).all())
    selfcheck = self_retrieval_check(vectors, chunks)

    probe = texts[0]
    v1, v2 = embed_texts([probe])[0], embed_texts([probe])[0]
    stability = float(v1 @ v2)

    return [
        (
            "I1 向量数 = 块数",
            vectors.shape[0] == len(chunks),
            f"{vectors.shape[0]} vs {len(chunks)}",
        ),
        ("I2 维度", vectors.shape[1] == C.EMBEDDING_DIM, str(vectors.shape[1])),
        ("I3 每行 L2 范数", norm_dev < C.NORM_TOLERANCE, f"最大偏差 {norm_dev:.2e}"),
        ("I4 无 NaN/Inf", finite, "ok" if finite else "发现非有限值"),
        ("I5 dtype = float32", vectors.dtype == np.float32, str(vectors.dtype)),
        ("I6 重编码稳定性", stability > 0.9999, f"余弦 {stability:.6f}"),
        (
            "I7a 自得分 = 1.0",
            selfcheck["perfect"] == selfcheck["sampled"],
            f"{selfcheck['perfect']}/{selfcheck['sampled']}",
        ),
        (
            "I7b top-1 与自己同组",
            selfcheck["same_group"] == selfcheck["sampled"],
            f"{selfcheck['same_group']}/{selfcheck['sampled']}",
        ),
    ]


def collection_checks(
    client: QdrantClient,
    col: CollectionInfo,
    chunks: list[dict],
    dim: int,
    idx_ok: bool,
    idx_n: int,
    sample: int = 20,
) -> list[Check]:
    """Qdrant 集合的属性：规模、配置、payload 一致性、HNSW 索引。"""
    vec_cfg = col.config.params.vectors

    ids = np.linspace(0, len(chunks) - 1, sample).astype(int)
    fetched = client.retrieve(
        vs.COLLECTION, ids=[int(i) for i in ids], with_payload=True, with_vectors=False
    )
    by_id = {p.id: p.payload for p in fetched}
    required = {"chunk_id", "doc_id", "status", "section", "text", "is_template", "dup_group"}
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
            f"抽查 {sample} 块" + (f"，不一致 {text_mismatch[:3]}" if text_mismatch else ""),
        ),
        ("Q4 必填 payload 字段齐全", not missing, "ok" if not missing else str(missing[:3])),
        # 索引没建成时，标称的 ANN 查询会静默退化为全扫描，两者结果必然相同——
        # 看起来"零损失"，实际是没测到。这个坑已经踩过一次。
        (
            "Q5 HNSW 索引已建立",
            idx_ok,
            f"indexed_vectors_count={idx_n}/{len(chunks)}"
            + ("" if idx_ok else "（未建成，ANN 对照将失效）"),
        ),
    ]
