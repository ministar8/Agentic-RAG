"""索引构建：块 → 向量 → Qdrant 集合，并落盘构建报告与元数据。

流程固定为：编码 → 向量层自检 → 全量重建集合 → 集合层复核 → 写报告；仅当全部断言
通过时才写 `index_meta.json` 作为集合可用凭据。向量层失败保留旧集合与旧元数据；
破坏性重建前先移除旧元数据，集合层失败不予登记。
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Any

from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts, aserved_norm_probe
from src.infra.logging import setup_logging
from src.ingestion.checks import acollection_checks, avector_checks, duplicate_impact
from src.ingestion.contract import load_chunks, md_manifest_digest, sha256_text_file


async def check_fresh() -> tuple[bool, str]:
    """检查已落库索引是否与当前 `chunks.jsonl` 一致。

    校验四项：元数据存在、chunks 指纹一致、集合存在、点数与登记数相符（防止半途中断）。

    Returns:
        `(是否可用, 说明)`。
    """
    if not C.INDEX_META.exists():
        return False, "缺少 index_meta.json，需要重建索引"
    try:
        meta = json.loads(C.INDEX_META.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, "index_meta.json 格式损坏，需要重建索引"
    if not isinstance(meta, dict):
        return False, "index_meta.json 内容非法，需要重建索引"
    if not C.CHUNKS.exists():
        return False, f"缺少 {C.CHUNKS}，先跑 src.ingestion.chunking"
    if meta.get("collection") and meta.get("collection") != C.QDRANT_COLLECTION:
        return False, f"集合名已变更（{meta['collection']} → {C.QDRANT_COLLECTION}），需重建索引"
    if meta.get("chunks_sha256") != sha256_text_file(C.CHUNKS):
        return False, "chunks.jsonl 已变化，需重建索引"
    client = await vs.get_async_client()
    if not await client.collection_exists(C.QDRANT_COLLECTION):
        return False, f"集合 {C.QDRANT_COLLECTION} 不存在，需重建索引"
    n = (await client.count(C.QDRANT_COLLECTION, exact=True)).count
    want = meta.get("count")
    if want is not None and n != want:
        return False, f"集合 {n} 点与元数据 {want} 点不符（疑似重建中断），需重建索引"
    return True, "ok"


def check_corpus_fresh() -> tuple[bool, str]:
    """比对 `chunks.jsonl` 记录的语料指纹与当前 `documents/*.md` 是否一致。

    Returns:
        `(是否可用, 说明)`。

    Raises:
        ChunkDataError: `chunks.jsonl` 存在但违反数据契约。
    """
    if not C.CHUNKS.exists():
        return False, f"缺少 {C.CHUNKS}，先跑 src.ingestion.chunking"
    meta, _ = load_chunks()
    if meta.get("md_manifest_sha256") != md_manifest_digest():
        return False, "documents/*.md 已变化，先跑 python -m src.ingestion.chunking"
    return True, "ok"


def invalidate_meta() -> None:
    """使旧索引元数据失效；必须在破坏性重建前调用。"""
    C.INDEX_META.unlink(missing_ok=True)


async def build_index() -> dict[str, Any]:
    """编码全部块、重建集合并收集向量层与集合层断言，不负责写元数据。

    重建无回滚（会先删除旧集合）：向量层断言失败时不触碰旧集合；通过后先使旧元数据
    失效再重建，最终由 `main` 决定是否登记 `index_meta.json`。

    Returns:
        含 `vectors`、`col`（向量层失败时为 `None`）、`checks`、`served`、`dup_impact`
        的构建结果字典。
    """
    _, chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    print(f"块 {len(chunks)}，开始编码（{C.EMBEDDING_MODEL}）")

    vectors = await aembed_texts(texts)
    checks = await avector_checks(vectors, chunks, texts)
    served = await aserved_norm_probe()
    dup_impact = (
        duplicate_impact(vectors, chunks)
        if vectors.ndim == 2 and vectors.shape[0] == len(chunks)
        else {"probes": 0, "avg_occupied": 0.0, "worst": 0, "full_occupied": 0}
    )

    if not all(ok for _, ok, _ in checks):
        print("  向量层断言失败，保留旧集合并停止重建")
        return {
            "vectors": vectors,
            "col": None,
            "checks": checks,
            "served": served,
            "dup_impact": dup_impact,
        }

    client = await vs.get_async_client()
    invalidate_meta()
    info = await vs.arebuild_collection(client, chunks, vectors)
    print(f"  集合就绪：{info['count']} 点 / {info['dim']} 维")

    print("  等待 HNSW 索引建立…")
    idx_ok, idx_n = await vs.await_for_index(client, len(chunks))
    print(f"  indexed_vectors_count = {idx_n}/{len(chunks)}")

    col = await client.get_collection(C.QDRANT_COLLECTION)
    checks += await acollection_checks(client, col, chunks, int(vectors.shape[1]), idx_ok, idx_n)

    return {
        "vectors": vectors,
        "col": col,
        "checks": checks,
        "served": served,
        "dup_impact": dup_impact,
    }


def build_meta(r: dict[str, Any]) -> dict[str, Any]:
    """组装 `index_meta.json` 字典，记录集合、模型、HNSW 参数、查询前缀与语料指纹。

    Args:
        r: `build_index` 的返回值。

    Returns:
        可 JSON 序列化的元数据字典，`count` 取集合实际点数。
    """
    vectors, col = r["vectors"], r["col"]
    return {
        "collection": C.QDRANT_COLLECTION,
        "model": C.EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "count": int(col.points_count) if col is not None else 0,
        "dtype": str(vectors.dtype),
        "metric": "cosine",
        "normalized": True,
        "served_norm": round(r["served"], 6),
        "query_prefix_mode": C.QUERY_PREFIX_MODE,
        "query_prefix": C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE],
        "hnsw": {
            "m": vs.HNSW_M,
            "ef_construct": vs.HNSW_EF_CONSTRUCT,
            "full_scan_threshold_kb": C.QDRANT_FULL_SCAN_THRESHOLD_KB,
            "indexing_threshold_kb": C.QDRANT_INDEXING_THRESHOLD_KB,
        },
        "chunks_sha256": sha256_text_file(C.CHUNKS),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_meta(meta: dict[str, Any]) -> None:
    """将元数据写入 `index_meta.json`（UTF-8），必要时先创建父目录。

    Args:
        meta: `build_meta` 组装的字典。
    """
    C.INDEX_META.parent.mkdir(parents=True, exist_ok=True)
    C.INDEX_META.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )


def write_report(r: dict[str, Any], meta: dict[str, Any]) -> None:
    """写出 `index_report.md`（断言表与重复块挤占统计）；无论断言成败均落盘以便排查。

    Args:
        r: `build_index` 的返回值。
        meta: `build_meta` 返回的展示元数据。
    """
    checks, vectors, col = r["checks"], r["vectors"], r["col"]
    dup, served = r["dup_impact"], r["served"]
    passed = sum(1 for _, ok, _ in checks if ok)
    dim = vectors.shape[1] if vectors.ndim == 2 else 0
    collection = (
        f"{col.points_count} 点 / {dim} 维 / COSINE"
        if col is not None
        else "未重建（向量层断言失败，旧集合保留）"
    )

    lines = [
        "# 索引构建报告",
        "",
        f"- 生成时间：{meta['created_at']}",
        f"- 集合：`{C.QDRANT_COLLECTION}`，{collection}",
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
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    C.INDEX_DIR.joinpath("index_report.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )


async def main() -> int:
    """CLI 入口：新鲜度检查 → 建索引 → 断言 → 写报告（全部通过才写 `index_meta.json`）。

    Returns:
        0 表示断言全过并已登记元数据；1 表示有断言失败。

    Raises:
        SystemExit: 缺少 `chunks.jsonl` 或语料已过期。
    """
    ok, why = check_corpus_fresh()
    if not ok:
        raise SystemExit(why)

    setup_logging(plain=True)

    r = await build_index()
    checks = r["checks"]
    passed = sum(1 for _, ok, _ in checks if ok)
    all_ok = bool(checks) and passed == len(checks)

    meta = build_meta(r)

    write_report(r, meta)

    if all_ok:
        write_meta(meta)

    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"\n报告 → {C.INDEX_DIR / 'index_report.md'}")
    if all_ok:
        print(f"元数据 → {C.INDEX_META}")
    else:
        detail = (
            "向量层断言失败，旧集合与原元数据保留"
            if r["col"] is None
            else "集合层断言失败，旧元数据已失效，新集合不予登记"
        )
        print(f"断言 {passed}/{len(checks)} 通过，**未写元数据**：{detail}。")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
