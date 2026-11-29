"""建索引：块 → 向量 → Qdrant 集合，并落一份可复核的构建报告。

流程固定：编码 → 向量层自检 → 全量重建集合 → 集合层复核 → 汇总报告。所有断言都在
`main` 里统一判决，全过才写 `index_meta.json`——它是「这份集合可用」的唯一凭据。
向量层断言失败时保留旧集合与旧元数据；破坏性重建前先移除旧元数据，失败后不登记新集合。
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Any, cast

from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_texts, aserved_norm_probe
from src.infra.logging import setup_logging
from src.ingestion.checks import acollection_checks, avector_checks, duplicate_impact
from src.ingestion.contract import load_chunks, md_manifest_digest, sha256_text_file


async def check_fresh() -> tuple[bool, str]:
    """检查已落库的索引是否仍与当前 chunks 一致。

    四条判据：元数据存在、chunks 指纹未变、集合存在、点数与登记数相同。点数不同通常
    意味着上次重建中断在 upsert 阶段——集合里是半份数据，比完全没有索引更危险。

    Returns:
        `(是否可用, 原因)`。原因会被写进退出信息或日志，按「可直接照着操作」来写。
    """
    if not C.INDEX_META.exists():
        return False, "缺少 index_meta.json，需要重建索引"
    meta = json.loads(C.INDEX_META.read_text(encoding="utf-8"))
    if meta.get("chunks_sha256") != sha256_text_file(C.CHUNKS):
        return False, "chunks.jsonl 已变化，需重建索引"
    client = await vs.get_async_client()
    if not await client.collection_exists(vs.COLLECTION):
        return False, f"集合 {vs.COLLECTION} 不存在，需重建索引"
    n = (await client.count(vs.COLLECTION, exact=True)).count
    want = meta.get("count")
    if want is not None and n != want:
        return False, f"集合 {n} 点与元数据 {want} 点不符（疑似重建中断），需重建索引"
    return True, "ok"


def check_corpus_fresh() -> tuple[bool, str]:
    """检查 `chunks.jsonl` 是否还对应当前的 `documents/*.md`。

    比对 meta 里记录的语料指纹与现场重算的指纹，拦住「改了 md 却没重新切块」这种
    最常见、也最难从检索效果上看出来的错配。

    Returns:
        `(是否可用, 原因)`。不可用时原因里带上该跑的命令，省掉一次来回追问。

    Raises:
        ChunkDataError: `chunks.jsonl` 存在但违反数据契约（由 `load_chunks` 抛出）。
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
    """编码全部块、重建集合、等 HNSW 就绪，并收集向量层与集合层断言。

    注意是「重建」而非「更新」：`arebuild_collection` 会先 drop 旧集合同名集合，旧数据
    不留副本，所以这一步不带任何回滚能力，须在确认语料正确后调用。

    这里刻意不落任何元数据：结果全交给 `main` 判决，断言不过就不写盘，避免出现
    「有元数据但集合不可信」的中间态。向量层断言失败时连旧集合也不碰；只有向量可用
    才使旧元数据失效并执行破坏性重建。

    Returns:
        构建结果字典：`vectors`（编码矩阵，供元数据取维度）、`col`（集合快照；向量层
        断言失败时为 None）、`checks`（两组断言）、`served`（服务端范数探针）、
        `dup_impact`（重复块挤占统计）。
    """
    _, chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    print(f"块 {len(chunks)}，开始编码（{C.EMBEDDING_MODEL}）")

    vectors = await aembed_texts(texts)
    checks = await avector_checks(vectors, chunks, texts)
    served = await aserved_norm_probe()
    dup_impact = duplicate_impact(vectors, chunks)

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
    info = await vs.arebuild_collection(client, cast(list[dict[str, Any]], chunks), vectors)
    print(f"  集合就绪：{info['count']} 点 / {info['dim']} 维")

    print("  等待 HNSW 索引建立…")
    idx_ok, idx_n = await vs.await_for_index(client, len(chunks))
    print(f"  indexed_vectors_count = {idx_n}/{len(chunks)}")

    col = await client.get_collection(vs.COLLECTION)
    checks += await acollection_checks(client, col, chunks, int(vectors.shape[1]), idx_ok, idx_n)

    return {
        "vectors": vectors,
        "col": col,
        "checks": checks,
        "served": served,
        "dup_impact": dup_impact,
    }


def build_meta(r: dict[str, Any]) -> dict[str, Any]:
    """组装 `index_meta.json` 的内容：集合、模型、维度、HNSW 阈值与语料指纹。

    把 HNSW 参数与查询前缀方案写进元数据是有意的：前缀改变查询向量、索引参数改变
    ANN 行为，两者一换就影响结果，记下来才查得到「线上到底用的哪套」。

    Args:
        r: `build_index` 的返回值。

    Returns:
        可直接序列化成 JSON 的字典；`count` 取集合实际点数而非块数，便于发现写入缺失。
    """
    vectors, col = r["vectors"], r["col"]
    return {
        "collection": vs.COLLECTION,
        "model": C.EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(col.points_count) if col is not None else 0,
        "dtype": str(vectors.dtype),
        "metric": "cosine",
        "normalized": True,
        "served_norm": round(r["served"], 6),
        "query_prefix_mode": C.QUERY_PREFIX_MODE,
        "query_prefix": C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE],
        # 与 vectorstore.rebuild_collection 的建库参数逐项对应；改这里必须同步改那里，
        # 否则元数据描述的是另一套索引，之后的对照实验都建立在错误前提上。
        "hnsw": {
            "m": 16,
            "ef_construct": 100,
            "full_scan_threshold_kb": C.QDRANT_FULL_SCAN_THRESHOLD_KB,
            "indexing_threshold_kb": C.QDRANT_INDEXING_THRESHOLD_KB,
        },
        "chunks_sha256": sha256_text_file(C.CHUNKS),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_meta(meta: dict[str, Any]) -> None:
    """写 `index_meta.json`（UTF-8、缩进 2、不转义中文），落盘前先建目录。

    Args:
        meta: `build_meta` 组装好的字典。
    """
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    C.INDEX_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def write_report(r: dict[str, Any], meta: dict[str, Any]) -> None:
    """生成 `index_report.md`：断言表 + 重复块对 top-k 的挤占统计。

    报告不看断言结果、照写不误：失败时它正是唯一的排查依据，所以必须先于元数据写出。

    Args:
        r: `build_index` 的返回值。
        meta: `build_meta` 的结果，只取时间、指纹等展示字段。
    """
    checks, vectors, col = r["checks"], r["vectors"], r["col"]
    dup, served = r["dup_impact"], r["served"]
    passed = sum(1 for _, ok, _ in checks if ok)
    collection = (
        f"{col.points_count} 点 / {vectors.shape[1]} 维 / COSINE"
        if col is not None
        else "未重建（向量层断言失败，旧集合保留）"
    )

    lines = [
        "# 索引构建报告",
        "",
        f"- 生成时间：{meta['created_at']}",
        f"- 集合：`{vs.COLLECTION}`，{collection}",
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


async def main() -> int:
    """CLI 入口：前置检查 → 建索引 → 断言 → 写报告（全过才写元数据）。

    Returns:
        0 断言全过并已写元数据；1 有断言失败：向量层失败时旧集合与原元数据均保留，
        集合层失败时旧元数据已在重建前移除，新集合不予登记。

    Raises:
        SystemExit: 缺 `chunks.jsonl` 或语料已过期时直接退出，消息里给出下一步命令。
    """
    if not C.CHUNKS.exists():
        raise SystemExit(f"缺少 {C.CHUNKS}，先跑 src.ingestion.chunking")

    ok, why = check_corpus_fresh()
    if not ok:
        raise SystemExit(why)

    setup_logging(plain=True)

    r = await build_index()
    checks = r["checks"]
    passed = sum(1 for _, ok, _ in checks if ok)
    all_ok = passed == len(checks)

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
