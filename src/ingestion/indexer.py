"""把 chunks 编码后灌入 Qdrant 集合，写索引元数据并校验。

用法：python -m src.ingestion.indexer
前置：Qdrant 容器在跑（端口见 src/core/config.py）
产出：data/index/index_meta.json、data/index/index_report.md
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from src.core import config as C
from src.ingestion.chunks import load_chunks, sha256_of
from src.core.embedder import embed_texts, served_norm_probe
from src.retrieval import vector_store as vs

SAMPLE = 20


def check_fresh() -> tuple[bool, str]:
    """判断集合是否与 chunks.jsonl 匹配，返回（是否可用, 原因）。"""
    if not C.INDEX_META.exists():
        return False, "缺少 index_meta.json，需要重建索引"
    meta = json.loads(C.INDEX_META.read_text(encoding="utf-8"))
    if meta.get("chunks_sha256") != sha256_of(C.CHUNKS):
        return False, "chunks.jsonl 已变化，需重建索引"
    return True, "ok"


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


def main() -> int:
    if not C.CHUNKS.exists():
        raise SystemExit(f"缺少 {C.CHUNKS}，先跑 src.ingestion.chunking")

    _, chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    print(f"块 {len(chunks)}，开始编码（{C.EMBEDDING_MODEL}）")

    vectors = embed_texts(texts)          # 内部已归一化，不落盘

    # ---- 编码断言 ----
    norms = np.linalg.norm(vectors, axis=1)
    norm_dev = float(np.abs(norms - 1.0).max())
    finite = bool(np.isfinite(vectors).all())
    selfcheck = self_retrieval_check(vectors, chunks)
    dup_impact = duplicate_impact(vectors, chunks)

    probe_text = texts[0]
    v1 = embed_texts([probe_text])[0]
    v2 = embed_texts([probe_text])[0]
    stability = float(v1 @ v2)
    served = served_norm_probe()

    # ---- 灌库 ----
    client = vs.get_client()
    info = vs.rebuild_collection(client, chunks, vectors)
    print(f"  集合就绪：{info['count']} 点 / {info['dim']} 维")

    # 索引是后台异步建的，必须等——否则 indexed_vectors_count=0，
    # 标称的 ANN 查询仍走全扫描，"ANN 召回损失"会测出 0 的假象。
    print("  等待 HNSW 索引建立…")
    idx_ok, idx_n = vs.wait_for_index(client, len(chunks))
    print(f"  indexed_vectors_count = {idx_n}/{len(chunks)}")

    # ---- 集合断言 ----
    col = client.get_collection(vs.COLLECTION)
    vec_cfg = col.config.params.vectors

    sample = np.linspace(0, len(chunks) - 1, SAMPLE).astype(int)
    fetched = client.retrieve(
        vs.COLLECTION, ids=[int(i) for i in sample], with_payload=True, with_vectors=False
    )
    by_id = {p.id: p.payload for p in fetched}
    required = {"chunk_id", "doc_id", "status", "section", "text", "is_template", "dup_group"}
    text_mismatch = [chunks[i]["chunk_id"] for i in sample
                     if by_id.get(int(i), {}).get("text") != chunks[i]["text"]]
    missing = [chunks[i]["chunk_id"] for i in sample if required - set(by_id.get(int(i), {}))]

    checks = [
        ("I1 向量数 = 块数", vectors.shape[0] == len(chunks), f"{vectors.shape[0]} vs {len(chunks)}"),
        ("I2 维度", vectors.shape[1] == C.EMBEDDING_DIM, str(vectors.shape[1])),
        ("I3 每行 L2 范数", norm_dev < C.NORM_TOLERANCE, f"最大偏差 {norm_dev:.2e}"),
        ("I4 无 NaN/Inf", finite, "ok" if finite else "发现非有限值"),
        ("I5 dtype = float32", vectors.dtype == np.float32, str(vectors.dtype)),
        ("I6 重编码稳定性", stability > 0.9999, f"余弦 {stability:.6f}"),
        ("I7a 自得分 = 1.0", selfcheck["perfect"] == selfcheck["sampled"],
         f"{selfcheck['perfect']}/{selfcheck['sampled']}"),
        ("I7b top-1 与自己同组", selfcheck["same_group"] == selfcheck["sampled"],
         f"{selfcheck['same_group']}/{selfcheck['sampled']}"),
        ("Q1 点数 = 块数", col.points_count == len(chunks),
         f"{col.points_count} vs {len(chunks)}"),
        ("Q2 维度与距离",
         getattr(vec_cfg, "size", 0) == C.EMBEDDING_DIM
         and str(getattr(vec_cfg, "distance", "")).upper().endswith("COSINE"),
         f"{getattr(vec_cfg, 'size', '?')} / {getattr(vec_cfg, 'distance', '?')}"),
        ("Q3 text 与源数据一致", not text_mismatch,
         f"抽查 {SAMPLE} 块" + (f"，不一致 {text_mismatch[:3]}" if text_mismatch else "")),
        ("Q4 必填 payload 字段齐全", not missing,
         "ok" if not missing else str(missing[:3])),
        # 索引没建成时，标称的 ANN 查询会静默退化为全扫描，两者结果必然相同——
        # 看起来"零损失"，实际是没测到。这个坑已经踩过一次。
        ("Q5 HNSW 索引已建立", idx_ok,
         f"indexed_vectors_count={idx_n}/{len(chunks)}"
         + ("" if idx_ok else "（未建成，ANN 对照将失效）")),
    ]

    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index_meta = {
        "collection": vs.COLLECTION,
        "model": C.EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(col.points_count),
        "dtype": str(vectors.dtype),
        "metric": "cosine",
        "normalized": True,
        "served_norm": round(served, 6),
        "query_prefix_mode": C.QUERY_PREFIX_MODE,
        "query_prefix": C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE],
        "hnsw": {
            "m": 16,
            "ef_construct": 100,
            "full_scan_threshold_kb": C.QDRANT_FULL_SCAN_THRESHOLD_KB,
            "indexing_threshold_kb": C.QDRANT_INDEXING_THRESHOLD_KB,
        },
        "chunks_sha256": sha256_of(C.CHUNKS),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    C.INDEX_META.write_text(json.dumps(index_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 报告 ----
    passed = sum(1 for _, ok, _ in checks if ok)
    lines = [
        "# 索引构建报告",
        "",
        f"- 生成时间：{index_meta['created_at']}",
        f"- 集合：`{vs.COLLECTION}`，{col.points_count} 点 / {vectors.shape[1]} 维 / COSINE",
        f"- 模型：`{C.EMBEDDING_MODEL}`，服务端范数探针 {served:.6f}",
        f"- 阈值：indexing_threshold={C.QDRANT_INDEXING_THRESHOLD_KB} KB、"
        f"full_scan_threshold={C.QDRANT_FULL_SCAN_THRESHOLD_KB} KB（默认均 10000 KB）",
        f"- payload 索引：{', '.join(vs.PAYLOAD_INDEXES)}",
        f"- chunks 指纹：`{index_meta['chunks_sha256'][:16]}…`",
        "",
        f"## 断言（{passed}/{len(checks)} 通过）",
        "",
        "| 结果 | 断言 | 实测 |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        lines.append(f"| {'✅' if ok else '❌'} | {name} | {detail} |")

    lines += [
        "",
        "## 近重复对 top-k 的挤占",
        "",
        f"抽样 {dup_impact['probes']} 块做 top-5 检索：",
        "",
        f"- 平均被自身重复组占 **{dup_impact['avg_occupied']:.1f} / 5** 席",
        f"- 完全占满（5/5）的：**{dup_impact['full_occupied']} / {dup_impact['probes']}**",
        f"- 最坏：**{dup_impact['worst']} / 5**",
        "",
        "该现象源于语料的模板化，需在排序层处理（降权或组内限量），不属索引缺陷。",
        "",
    ]
    C.INDEX_DIR.joinpath("index_report.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"\n元数据 → {C.INDEX_META}")
    print(f"报告 → {C.INDEX_DIR / 'index_report.md'}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
