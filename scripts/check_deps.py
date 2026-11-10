"""检查在线链是否反向依赖离线链。只读源码，不改文件。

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
