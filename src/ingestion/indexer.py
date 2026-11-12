"""把 chunks 编码后灌入 Qdrant 集合，写索引元数据并校验。

用法：python -m src.ingestion.indexer
前置：Qdrant 容器在跑（端口见 src/infra/settings.py）
产出：data/index/index_meta.json、data/index/index_report.md
"""

from __future__ import annotations

import json
from datetime import datetime

from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import embed_texts, served_norm_probe
from src.infra.logging import setup_logging
from src.ingestion.checks import collection_checks, duplicate_impact, vector_checks
from src.ingestion.chunks import load_chunks, md_manifest_digest, sha256_of


def check_fresh() -> tuple[bool, str]:
    """判断集合是否与 chunks.jsonl 匹配，返回（是否可用, 原因）。"""
    if not C.INDEX_META.exists():
        return False, "缺少 index_meta.json，需要重建索引"
    meta = json.loads(C.INDEX_META.read_text(encoding="utf-8"))
    if meta.get("chunks_sha256") != sha256_of(C.CHUNKS):
        return False, "chunks.jsonl 已变化，需重建索引"
    return True, "ok"


def check_corpus_fresh() -> tuple[bool, str]:
    """`documents/*.md` 与 `chunks.jsonl` 是否同源。

    indexer 只读 chunks.jsonl、不读 md。改了 md 却没重跑切分时，chunks.jsonl
    本身没变，任何「基于 chunks.jsonl 自己的 sha 校验」都发现不了——索引会静默
    建立在过期语料上。这里比对 chunking 写进 meta 的 md 清单指纹，把这种情况
    挡在编码之前（编码要十几秒，没必要先跑完再发现）。
    """
    if not C.CHUNKS.exists():
        return False, f"缺少 {C.CHUNKS}，先跑 src.ingestion.chunking"
    meta, _ = load_chunks()
    if meta.get("md_manifest_sha256") != md_manifest_digest():
        return False, "documents/*.md 已变化，先跑 python -m src.ingestion.chunking"
    return True, "ok"


def build_index() -> dict:
    """读数据 → 编码 → 灌库 → 校验，返回报告所需的结果。"""
    _, chunks = load_chunks()  # 读取时已校验数据契约
    texts = [c["text"] for c in chunks]
    print(f"块 {len(chunks)}，开始编码（{C.EMBEDDING_MODEL}）")

    vectors = embed_texts(texts)
    checks = vector_checks(vectors, chunks, texts)

    client = vs.get_client()
    info = vs.rebuild_collection(client, chunks, vectors)
    print(f"  集合就绪：{info['count']} 点 / {info['dim']} 维")

    # 索引是后台异步建的，必须等——否则 indexed_vectors_count=0，
    # 标称的 ANN 查询仍走全扫描，"ANN 召回损失"会测出 0 的假象。
    print("  等待 HNSW 索引建立…")
    idx_ok, idx_n = vs.wait_for_index(client, len(chunks))
    print(f"  indexed_vectors_count = {idx_n}/{len(chunks)}")

    col = client.get_collection(vs.COLLECTION)
    checks += collection_checks(client, col, chunks, int(vectors.shape[1]), idx_ok, idx_n)

    return {
        "vectors": vectors,
        "col": col,
        "checks": checks,
        "served": served_norm_probe(),
        "dup_impact": duplicate_impact(vectors, chunks),
    }


def write_meta(r: dict) -> dict:
    """写 index_meta.json（索引层的唯一元数据）。"""
    vectors, col = r["vectors"], r["col"]
    meta = {
        "collection": vs.COLLECTION,
        "model": C.EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(col.points_count),
        "dtype": str(vectors.dtype),
        "metric": "cosine",
        "normalized": True,
        "served_norm": round(r["served"], 6),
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
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    C.INDEX_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def write_report(r: dict, meta: dict) -> None:
    """写 index_report.md。"""
    checks, vectors, col = r["checks"], r["vectors"], r["col"]
    dup, served = r["dup_impact"], r["served"]
    passed = sum(1 for _, ok, _ in checks if ok)

    lines = [
        "# 索引构建报告",
        "",
        f"- 生成时间：{meta['created_at']}",
        f"- 集合：`{vs.COLLECTION}`，{col.points_count} 点 / {vectors.shape[1]} 维 / COSINE",
        f"- 模型：`{C.EMBEDDING_MODEL}`，服务端范数探针 {served:.6f}",
        f"- 阈值：indexing_threshold={C.QDRANT_INDEXING_THRESHOLD_KB} KB、"
        f"full_scan_threshold={C.QDRANT_FULL_SCAN_THRESHOLD_KB} KB（默认均 10000 KB）",
        f"- payload 索引：{', '.join(vs.PAYLOAD_INDEXES)}",
        f"- chunks 指纹：`{meta['chunks_sha256'][:16]}…`",
        "",
        f"## 断言（{passed}/{len(checks)} 通过）",
        "",
        "| 结果 | 断言 | 实测 |",
        "|---|---|---|",
    ]
    lines += [f"| {'✅' if ok else '❌'} | {name} | {detail} |" for name, ok, detail in checks]
    lines += [
        "",
        "## 近重复对 top-k 的挤占",
        "",
        f"抽样 {dup['probes']} 块做 top-5 检索：",
        "",
        f"- 平均被自身重复组占 **{dup['avg_occupied']:.1f} / 5** 席",
        f"- 完全占满（5/5）的：**{dup['full_occupied']} / {dup['probes']}**",
        f"- 最坏：**{dup['worst']} / 5**",
        "",
        "该现象源于语料的模板化，需在排序层处理（降权或组内限量），不属索引缺陷。",
        "",
    ]
    C.INDEX_DIR.joinpath("index_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """CLI 入口：建索引、写元数据与报告，全部断言通过返回 0。"""
    if not C.CHUNKS.exists():
        raise SystemExit(f"缺少 {C.CHUNKS}，先跑 src.ingestion.chunking")

    ok, why = check_corpus_fresh()
    if not ok:
        raise SystemExit(why)

    # 编码 / 写入进度由 infra.embeddings 与 infra.vectorstore 用 logging 发出，
    # 库代码不 print；这里作为 CLI 入口统一配置，只输出消息、不要时间戳。
    setup_logging(plain=True)

    r = build_index()
    meta = write_meta(r)
    write_report(r, meta)

    checks = r["checks"]
    passed = sum(1 for _, ok, _ in checks if ok)
    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"\n元数据 → {C.INDEX_META}")
    print(f"报告 → {C.INDEX_DIR / 'index_report.md'}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
