"""索引自检：向量层与集合层两组断言，结果由 `indexer` 汇总进构建报告。

`avector_checks` 只看内存里的矩阵（归一化、自得分），`acollection_checks` 只看落库后的
集合（点数、payload、HNSW）。两者都只读不改：自检只回答「这份索引能不能信」，
修复动作留给重建流程，避免自检顺手改数据导致两份结论无法对照。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import CollectionInfo

from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts

# 断言三元组：(断言名, 是否通过, 实测值)。实测值只用于报告表格，不参与判定逻辑。
Check = tuple[str, bool, str]


def self_retrieval_check(vectors: np.ndarray, chunks: list[dict], k: int = 20) -> dict:
    """用自身向量检索全库，验证「每个块至少能把自己排到第一」。

    向量已归一化，点积即余弦。抽样而非全量：全库自检索是 O(n²)，几百块也会明显拖慢
    构建，等间隔样本足以暴露归一化错误或写入错位。

    Args:
        vectors: `(n, dim)` 的归一化向量矩阵，行序须与 `chunks` 一致。
        chunks: 块字典列表，需含 `chunk_id` 与 `dup_group`。
        k: 抽样块数，默认 20；超过块数时 `linspace` 会重复取点，只影响统计口径。

    Returns:
        统计字典：`sampled`（样本数）、`perfect`（自得分达标的块数）、`same_group`
        （top-1 落在自己或同一重复组内的块数），以及 `bad_self`/`bad_top` 两份明细。
    """
    # 等间隔抽样而非随机：块序即文档序，等间隔必然覆盖每个文档族，随机抽样可能整族漏掉。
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
        # 同文块并列第一不算失败：语料里同名条款本就是完全重复，硬要求 top-1 == i
        # 会让模板化文档永远报警，判据就失去意义。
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
    """量化模板化重复块对 top-k 的挤占程度。

    取 20 个样本做 top-5 邻域统计，看结果里有几个席位被自身重复组占走。这是语料
    属性而非索引缺陷，结论只用于说明「排序层为什么必须降权或组内限量」。

    Args:
        vectors: `(n, dim)` 的归一化向量矩阵。
        chunks: 块字典列表；`dup_group` 为空串表示该块不属于任何重复组。
        topk: 每个样本考察的邻居数，默认 5，与线上召回口径保持一致。

    Returns:
        `probes`（样本数）、`avg_occupied`（平均被占席数）、`worst`（最坏样本的
        占席数）、`full_occupied`（被完全占满的样本数）。
    """
    # 20 个样本：够覆盖各文档族，又不至于让 top-k 检索成为构建耗时的主要来源。
    probe_idx = np.linspace(0, len(chunks) - 1, 20).astype(int)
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


async def avector_checks(vectors: np.ndarray, chunks: list[dict], texts: list[str]) -> list[Check]:
    """对内存里的向量矩阵做 I1–I7 断言（形状、维度、归一化、有限值、稳定性）。

    I6 用同一句文本连编两次取余弦：TEI 侧若因批处理切分或 float16 引入抖动，这一项会
    最先掉下来，比等检索指标准确率下滑更早暴露问题。

    Args:
        vectors: `(n, dim)` 的归一化向量矩阵，行序须与 `chunks` 一致。
        chunks: 块字典列表，供自检索断言比对 `dup_group`。
        texts: 块正文列表，只取首条做重编码探针，因此**不能为空**。

    Returns:
        断言三元组列表；任一项失败都意味着这份向量不可落库。
    """
    # 只探一句：每句要打两次 TEI，逐块探会让构建耗时翻倍；这里只是查抖动的冒烟测试。
    probe = texts[0]
    v1 = (await aembed_texts([probe]))[0]
    v2 = (await aembed_texts([probe]))[0]
    return _assert_vectors(vectors, chunks, float(v1 @ v2))
    probe = texts[0]
    v1 = (await aembed_texts([probe]))[0]
    v2 = (await aembed_texts([probe]))[0]
    return _assert_vectors(vectors, chunks, float(v1 @ v2))


def _assert_vectors(vectors: np.ndarray, chunks: list[dict], stability: float) -> list[Check]:
    """I1–I7 的判定本体；稳定性得分由调用方按各自传输方式取得。"""
    norms = np.linalg.norm(vectors, axis=1)
    # 容差 1e-5 而非要求严格等于 1：float32 归一化后的范数自带 1e-7 量级误差，
    # 不同 BLAS 实现还会再放大一个量级，卡死会把正常矩阵误判成失败。
    norm_dev = float(np.abs(norms - 1.0).max())
    finite = bool(np.isfinite(vectors).all())
    selfcheck = self_retrieval_check(vectors, chunks)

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


async def acollection_checks(
    client: AsyncQdrantClient,
    col: CollectionInfo,
    chunks: list[dict],
    dim: int,
    idx_ok: bool,
    idx_n: int,
    sample: int = 20,
) -> list[Check]:
    """对已落库的集合做 Q1–Q5 断言（点数、维度/距离、payload、HNSW）。

    从服务端按点 ID 回捞抽样块，逐条比对正文与必填 payload。点 ID 直接取块下标
    （见 `vectorstore.arebuild_collection`），所以抽样下标可以当点 ID 用，
    不必另建映射。

    Args:
        client: 已连通的异步 Qdrant 客户端。
        col: 集合信息快照，取自 `await client.get_collection`。
        chunks: 块字典列表，行序须与建库写入顺序一致。
        dim: 期望维度，取自实际矩阵而非配置，避免配置漂移掩盖真实维度。
        idx_ok: HNSW 是否在建库等待窗口内建成；未建成时 Q5 记失败。
        idx_n: 已索引向量数，仅用于报告展示，不参与判定。
        sample: 回捞比对的块数，默认 20。

    Returns:
        断言三元组列表。Q5 失败不影响数据正确性，只说明 ANN 对照会退化成全扫描，
        这一点在报告里必须说清，否则容易被当成召回率损失。
    """
    ids = np.linspace(0, len(chunks) - 1, sample).astype(int)
    fetched = await client.retrieve(
        vs.COLLECTION, ids=[int(i) for i in ids], with_payload=True, with_vectors=False
    )
    return _assert_collection(fetched, col, chunks, dim, idx_ok, idx_n, ids, sample)


def _assert_collection(
    fetched: list[Any],
    col: CollectionInfo,
    chunks: list[dict],
    dim: int,
    idx_ok: bool,
    idx_n: int,
    ids: np.ndarray,
    sample: int,
) -> list[Check]:
    """Q1–Q5 的判定本体；回捞方式由调用方决定。"""
    vec_cfg = col.config.params.vectors
    by_id = {p.id: p.payload for p in fetched}
    # 这 7 个是检索与排序的最小依赖面：少任何一个，在线链路都会静默取到空值，
    # 而不会报错——所以只能在这里显式查。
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
        (
            "Q5 HNSW 索引已建立",
            idx_ok,
            f"indexed_vectors_count={idx_n}/{len(chunks)}"
            + ("" if idx_ok else "（未建成，ANN 对照将失效）"),
        ),
    ]
