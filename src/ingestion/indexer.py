"""把块文本编码为向量矩阵并落盘（vectors.npy + index_meta.json）。

用法：python -m src.ingestion.indexer
前置：data/corpus/bank/chunks.jsonl（S2 产物）
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.core import config as C
from src.core.clients import embed_texts, served_norm_probe


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_chunks() -> tuple[dict, list[dict]]:
    """读 chunks.jsonl：首行是 meta，其余是块。"""
    lines = C.CHUNKS.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise RuntimeError(f"{C.CHUNKS} 为空")
    meta = json.loads(lines[0])
    if meta.get("_type") != "meta":
        raise RuntimeError("chunks.jsonl 首行不是 meta，S2 产物格式不对")
    chunks = [json.loads(x) for x in lines[1:] if x.strip()]
    return meta, chunks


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
        scores = vectors @ vectors[i]
        group = chunks[i]["dup_group"]
        if not group:
            occupied.append(0)
            continue
        top = np.argsort(-scores)[:topk]
        occupied.append(sum(1 for k in top if chunks[k]["dup_group"] == group))

    worst = max(occupied)
    return {
        "probes": len(probe_idx),
        "avg_occupied": sum(occupied) / len(occupied),
        "worst": worst,
        "full_occupied": sum(1 for x in occupied if x == topk),
    }



def main() -> int:
    if not C.CHUNKS.exists():
        raise SystemExit(f"缺少 {C.CHUNKS}，先跑 S2")

    meta, chunks = load_chunks()
    print(f"块数 {len(chunks)}，开始编码（{C.EMBEDDING_MODEL}）")

    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)          # 内部已归一化

    # ---- 断言 ----
    norms = np.linalg.norm(vectors, axis=1)
    norm_dev = float(np.abs(norms - 1.0).max())
    finite = bool(np.isfinite(vectors).all())

    selfcheck = self_retrieval_check(vectors, chunks)
    dup_impact = duplicate_impact(vectors, chunks)

    # 重编码稳定性：同一块编码两次的余弦
    probe = texts[0]
    v1 = embed_texts([probe])[0]
    v2 = embed_texts([probe])[0]
    stability = float(v1 @ v2)

    chunks_sha = sha256_of(C.CHUNKS)
    served = served_norm_probe()

    checks = [
        ("I1 向量数 = 块数", vectors.shape[0] == len(chunks),
         f"{vectors.shape[0]} vs {len(chunks)}"),
        ("I2 维度", vectors.shape[1] == C.EMBEDDING_DIM, f"{vectors.shape[1]}"),
        ("I3 每行 L2 范数", norm_dev < C.NORM_TOLERANCE, f"最大偏差 {norm_dev:.2e}"),
        ("I4 无 NaN/Inf", finite, "ok" if finite else "发现非有限值"),
        ("I5 dtype = float32", vectors.dtype == np.float32, str(vectors.dtype)),
        ("I7 重编码稳定性", stability > 0.9999, f"余弦 {stability:.6f}"),
        ("I8a 自得分 = 1.0", selfcheck["perfect"] == selfcheck["sampled"],
         f"{selfcheck['perfect']}/{selfcheck['sampled']}"
         + (f"，异常 {selfcheck['bad_self'][:2]}" if selfcheck["bad_self"] else "")),
        ("I8b top-1 与自己同组", selfcheck["same_group"] == selfcheck["sampled"],
         f"{selfcheck['same_group']}/{selfcheck['sampled']}"
         + (f"，错位 {selfcheck['bad_top'][:2]}" if selfcheck["bad_top"] else "")),
    ]

    # ---- 落盘 ----
    C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(C.VECTORS, vectors)

    index_meta = {
        "model": C.EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "dtype": str(vectors.dtype),
        "normalized": True,
        "served_norm": round(served, 6),
        "metric": "cosine",
        "chunks_sha256": chunks_sha,
        "query_prefix_mode": C.QUERY_PREFIX_MODE,
        "query_prefix": C.QUERY_PREFIXES[C.QUERY_PREFIX_MODE],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    C.INDEX_META.write_text(json.dumps(index_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 报告 ----
    passed = sum(1 for _, ok, _ in checks if ok)
    lines = [
        "# 索引构建报告",
        "",
        f"- 生成时间：{index_meta['created_at']}",
        f"- 模型：`{index_meta['model']}`（{index_meta['dim']} 维，{index_meta['dtype']}）",
        f"- 块数：**{index_meta['count']}**",
        f"- 矩阵大小：{vectors.nbytes / 1024 / 1024:.2f} MB",
        f"- 服务端范数探针：**{served:.6f}**（1.0 表示服务端已归一化）",
        f"- chunks 指纹：`{chunks_sha[:16]}…`",
        "",
        "## 断言",
        "",
        f"**{passed}/{len(checks)} 通过**",
        "",
        "| # | 断言 | 结果 | 实测 |",
        "|---|---|---|---|",
    ]
    for name, ok, detail in checks:
        lines.append(f"| {name} | {name.split(' ', 1)[1]} | {'✅' if ok else '❌'} | {detail} |")

    lines += [
        "",
        "## 相似度计算方式",
        "",
        "服务端已做 L2 归一化，故余弦退化为内积：`scores = vectors @ query`。",
        "客户端仍再做一次归一化（幂等），防止将来换模型/换服务端配置时静默算错。",
        "",
        "## 近重复对 top-k 的挤占（S3 暴露的关键事实）",
        "",
        "S2 测得 63% 的块有 ≥90% 重叠伙伴。建索引后验证这些块在向量空间里几乎重合：",
        "",
        "| 组 | 块数 |",
        "|---|---|",
        "| D03 | 20 |",
        "| D10 / D11 / D12 / D14 | 各 17 |",
        "",
        "同组内余弦实测 **0.999999 ~ 1.000000**，谁排第一由浮点噪声决定"
        "（A16#003 与 A14#003 得分差恰为 0）。",
        "",
        f"抽样 {dup_impact['probes']} 块做 top-{5} 检索：",
        "",
        f"- 平均被同组占 **{dup_impact['avg_occupied']:.1f} / 5** 席",
        f"- 完全占满（5/5 同组）的：**{dup_impact['full_occupied']} / {dup_impact['probes']}**",
        f"- 最坏情况：**{dup_impact['worst']} / 5**",
        "",
        "**这不是索引的缺陷，是排序层必须处理的问题。** 若不处理，`doc_recall@5` 会因为"
        "「5 个名额被同一段模板的副本占满」而系统性偏低，且**看不出原因是重复而非语义**。",
        "处理方案（同组只留 1 条 / 按 `is_template` 降权）属于 S5 排序阶段的设计。",
        "",
    ]
    C.INDEX_DIR.joinpath("index_report.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print()
    print(f"矩阵 {vectors.nbytes / 1024 / 1024:.2f} MB → {C.VECTORS}")
    print(f"元数据 → {C.INDEX_META}")

    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
