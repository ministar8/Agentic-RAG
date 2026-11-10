"""检查两条边界：在线链不反向依赖离线链；RAG 检索链不依赖任何框架。

用法：python scripts/check_deps.py
退出码 0 = 无违规，1 = 发现违规（可直接接进 CI 或提交前检查）。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# 在线链的包：允许依赖 core/，但绝不能依赖 ingestion/（离线链）
ONLINE_PACKAGES = ("retrieval", "tools", "workflow", "service", "memory")
FORBIDDEN = "ingestion"

# R20：检索链必须自研。这些顶层包一旦出现在 src/retrieval/ 就说明设计被破坏。
# 只约束 retrieval/——生成侧用 ChatModel、workflow/ 用 LangGraph 是允许的。
RETRIEVAL_FRAMEWORKS = {
    "langchain", "langchain_core", "langchain_openai", "langchain_community",
    "langgraph", "llama_index",
}


def imported_roots(tree: ast.AST) -> set[str]:
    """收集 `from src.X import ...` / `import src.X` 里的一级包名。"""
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if len(parts) >= 2 and parts[0] == "src":
                roots.add(parts[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if len(parts) >= 2 and parts[0] == "src":
                    roots.add(parts[1])
    return roots


def all_import_roots(tree: ast.AST) -> set[str]:
    """收集所有 import 语句的顶层包名（不限 src.*）。"""
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
    return roots


def main() -> int:
    violations: list[str] = []
    checked = 0

    for pkg in ONLINE_PACKAGES:
        for f in sorted((SRC / pkg).rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            checked += 1
            for root in imported_roots(tree):
                if root == FORBIDDEN:
                    violations.append(
                        f"{f.relative_to(ROOT)} → src.{root} "
                        "(在线链不得依赖离线链)"
                    )

    # R20：检索链零框架依赖。检索策略是本文的研究对象，交给框架就没有可归因的部分。
    retrieval_files = sorted((SRC / "retrieval").rglob("*.py"))
    for f in retrieval_files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for root in all_import_roots(tree) & RETRIEVAL_FRAMEWORKS:
            violations.append(
                f"{f.relative_to(ROOT)} → {root} "
                "(RAG 检索链必须自研，不得依赖框架)"
            )

    # 共用能力必须留在 core/：embedder 出现在 ingestion/ 就是放错了
    if (SRC / FORBIDDEN / "embedder.py").exists():
        violations.append(
            f"src/{FORBIDDEN}/embedder.py 存在；共用客户端应在 src/core/"
        )

    print(f"检查 {checked} 个在线链文件")
    if violations:
        for v in violations:
            print(f"  VIOLATION  {v}")
        return 1
    print("依赖方向 OK：在线链不依赖离线链")
    print(f"检索链自研 OK：{len(retrieval_files)} 个文件零框架 import")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
