"""块的读取与指纹：chunks.jsonl 的公共访问入口。

被 embedder、qdrant_builder、vector_store 与评测脚本共用，因此独立成模块，
避免从"向量化"或"灌库"模块里反向导入数据读取函数。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.core import config as C


def sha256_of(path: Path) -> str:
    """计算文件内容的 sha256。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_chunks() -> tuple[dict, list[dict]]:
    """读 chunks.jsonl，返回（meta, 块列表）。"""
    lines = C.CHUNKS.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise RuntimeError(f"{C.CHUNKS} 为空")
    meta = json.loads(lines[0])
    if meta.get("_type") != "meta":
        raise RuntimeError("chunks.jsonl 首行不是 meta，chunking 产物格式不对")
    chunks = [json.loads(x) for x in lines[1:] if x.strip()]
    return meta, chunks
