"""把 chunks.jsonl + vectors.npy 灌入 Qdrant，并跑 Q1/Q4/Q5/Q6 断言。

用法：python -m src.ingestion.qdrant_indexer

前置：Qdrant 容器在跑
    docker run -d --name qdrant -p 6333:6333 \
      -v "<项目>/data/index/qdrant:/qdrant/storage" qdrant/qdrant:latest

一致性断言 Q2/Q3（exact 模式与 numpy 逐题对齐）需要 450 题评测，
放在 evals/qdrant_consistency.py，不在这里做。
"""

from __future__ import annotations

import hashlib

import numpy as np

from src.core import config as C
from src.ingestion.indexer import load_chunks, sha256_of
from src.retrieval import vector_store as vs

SAMPLE = 20


def main() -> int:
    if not C.CHUNKS.exists():
        raise SystemExit(f"缺少 {C.CHUNKS}，先跑 S2")
    if not C.VECTORS.exists():
        raise SystemExit(f"缺少 {C.VECTORS}，先跑 S3 的 indexer")

    meta, chunks = load_chunks()
    vectors = np.load(C.VECTORS)
    print(f"块 {len(chunks)}，向量 {vectors.shape}，开始灌入 Qdrant")

    client = vs.get_client()
    print(f"已连接 {C.QDRANT_URL}")

    info = vs.rebuild_collection(client, chunks, vectors)
    print(f"  集合就绪：{info['count']} 点 / {info['dim']} 维")

    # 索引是后台异步建的，必须等——否则 indexed_vectors_count=0，
    # 标称的 ANN 查询仍走全扫描，"ANN 召回损失"会测出 0 的假象。
    print("  等待 HNSW 索引建立…")
    idx_ok, idx_n = vs.wait_for_index(client, len(chunks))
    print(f"  indexed_vectors_count = {idx_n}/{len(chunks)}")

    # ---- 断言 ----
    col = client.get_collection(vs.COLLECTION)
    vec_cfg = col.config.params.vectors
    dim_ok = getattr(vec_cfg, "size", None) == C.EMBEDDING_DIM
    metric_ok = str(getattr(vec_cfg, "distance", "")).upper().endswith("COSINE")

    count_ok = col.points_count == len(chunks)

    # Q4/Q5：抽查 payload 与源数据一致、必填字段齐全
    idx = np.linspace(0, len(chunks) - 1, SAMPLE).astype(int)
    fetched = client.retrieve(vs.COLLECTION, ids=[int(i) for i in idx], with_payload=True, with_vectors=False)
    by_id = {p.id: p.payload for p in fetched}

    text_mismatch: list[str] = []
    missing_fields: list[str] = []
    required = {"chunk_id", "doc_id", "status", "section", "text", "is_template", "dup_group"}

    for i in idx:
        pl = by_id.get(int(i))
        if pl is None:
            missing_fields.append(f"id={i} 未取回")
            continue
        if pl.get("text") != chunks[i]["text"]:
            text_mismatch.append(chunks[i]["chunk_id"])
        lacking = required - set(pl)
        if lacking:
            missing_fields.append(f"{chunks[i]['chunk_id']} 缺 {sorted(lacking)}")

    checks = [
        ("Q1 点数 = 块数", count_ok, f"{col.points_count} vs {len(chunks)}"),
        ("Q6a 维度", dim_ok, str(getattr(vec_cfg, "size", "?"))),
        ("Q6b 距离 = COSINE", metric_ok, str(getattr(vec_cfg, "distance", "?"))),
        ("Q4 text 与源数据一致", not text_mismatch,
         f"抽查 {SAMPLE} 块" + (f"，不一致 {text_mismatch[:3]}" if text_mismatch else "，全一致")),
        ("Q5 必填 payload 字段齐全", not missing_fields,
         "ok" if not missing_fields else str(missing_fields[:3])),
        # 这一条是为 exact/ANN 对照成立而存在的。索引没建成时，
        # 标称的 ANN 查询会静默退化为全扫描，两者结果必然相同——看起来"零损失"，
        # 实际是没测到。这个坑已经踩过一次。
        ("Q7 HNSW 索引已建立", idx_ok,
         f"indexed_vectors_count={idx_n}/{len(chunks)}"
         + ("" if idx_ok else "（未建成，ANN 对照将失效）")),
    ]

    vs.write_meta(
        chunks_sha=sha256_of(C.CHUNKS),
        vectors_sha=hashlib.sha256(C.VECTORS.read_bytes()).hexdigest(),
        count=info["count"],
        dim=info["dim"],
    )

    passed = sum(1 for _, ok, _ in checks if ok)
    lines = [
        "# Qdrant 灌库报告",
        "",
        f"- 集合：`{vs.COLLECTION}`",
        f"- 点数：**{col.points_count}**，维度 {getattr(vec_cfg, 'size', '?')}，距离 COSINE",
        f"- HNSW：m=16，ef_construct=100（491 点远低于适用规模，参数影响可忽略）",
        f"- **阈值已下调**：indexing_threshold={C.QDRANT_INDEXING_THRESHOLD_KB} KB、"
        f"full_scan_threshold={C.QDRANT_FULL_SCAN_THRESHOLD_KB} KB"
        f"（Qdrant 默认均为 10000 KB = 10 MB）。集合仅 2 MB，用默认值会导致"
        f"**索引不建、查询全扫描**，exact 与 ANN 变成同一条路径，"
        f"\"ANN 召回损失\"会测出 0 的假象。下调是为了让对照成立，不是性能需要。",
        f"- payload 索引字段：{', '.join(vs.PAYLOAD_INDEXES)}",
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
        "Q2/Q3（exact 模式与 numpy 逐题一致性）见 `evals/qdrant_consistency.py`。",
        "",
    ]
    C.INDEX_DIR.joinpath("qdrant_report.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"\n报告 → {C.INDEX_DIR / 'qdrant_report.md'}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
