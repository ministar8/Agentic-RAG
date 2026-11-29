"""检查五条边界：分层方向、检索链零框架、infra 不反向依赖、共用能力归位、注入边界。

用法：python scripts/check_deps.py
退出码 0 = 无违规，1 = 发现违规（可直接接进 CI 或提交前检查）。

规则一览：
1. 在线链（infra/retrieval/tools/agents/service/memory）不得 import `ingestion/`；
2. `retrieval/` 零框架（R20），且不得向上 import 任何上层包或 infra 的框架模块；
3. `infra/` 是底座，不得 import 任何上层包（会成环）；
4. 共用客户端（embeddings / vectorstore）必须留在 `infra/`；
5. `retrieval/` 策略模块不得直接 import `infra/`，具体实现只在 bootstrap / pipeline 组合。

历史编排 `src/workflow/` 已于 2026-11-28 删除，原来的「两套编排互斥」规则
随代码一起下线；`agents/` 仍不得 import `service/`（编排不反向依赖接入层）。
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# 在线链的包：允许依赖 infra/，但绝不能依赖 ingestion/（离线链）
ONLINE_PACKAGES = (
    "infra",
    "retrieval",
    "tools",
    "agents",
    "service",
    "memory",
)
FORBIDDEN = "ingestion"

# R20：检索链必须零框架。这些顶层包一旦出现在 src/retrieval/ 就说明设计被破坏。
# 只约束 retrieval/——生成侧用 ChatModel、agents/ 用 LangGraph 是允许的。
RETRIEVAL_FRAMEWORKS = {
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_community",
    "langgraph",
    "llama_index",
}

# 检索链的上层包。向上 import 会间接把框架依赖带进检索链，与 R20 同一条纪律。
RETRIEVAL_FORBIDDEN_SRC = {"tools", "agents", "service"}

# infra/ 里依赖框架的两个模块：retrieval 一旦 import 它们，R20 就被绕过
INFRA_FRAMEWORK_MODULES = {"src.infra.llm", "src.infra.checkpointer"}

# infra 是底座，向上依赖会成环
INFRA_FORBIDDEN_SRC = {
    "retrieval",
    "tools",
    "agents",
    "service",
    "ingestion",
    "memory",
}

# 编排不反向依赖接入层：agents/ 一旦 import service/，分层就成环
AGENTS_FORBIDDEN_SRC = {"service"}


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


def imported_modules(tree: ast.AST) -> set[str]:
    """收集 `src.*` 的完整模块名，用于精确到子模块的禁令。"""
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "src" or node.module.startswith("src."):
                mods.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "src" or alias.name.startswith("src."):
                    mods.add(alias.name)
    return mods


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
    """命令行入口。"""
    violations: list[str] = []
    checked = 0

    for pkg in ONLINE_PACKAGES:
        for f in sorted((SRC / pkg).rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            checked += 1
            for root in imported_roots(tree):
                if root == FORBIDDEN:
                    violations.append(f"{f.relative_to(ROOT)} → src.{root} (在线链不得依赖离线链)")

    # R20：检索链零框架依赖。检索策略是本文的研究对象，交给框架就没有可归因的部分。
    retrieval_files = sorted((SRC / "retrieval").rglob("*.py"))
    for f in retrieval_files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for root in all_import_roots(tree) & RETRIEVAL_FRAMEWORKS:
            violations.append(f"{f.relative_to(ROOT)} → {root} (RAG 检索链不得依赖框架)")
        for root in imported_roots(tree) & RETRIEVAL_FORBIDDEN_SRC:
            violations.append(f"{f.relative_to(ROOT)} → src.{root} (检索链不得依赖上层)")
        for mod in imported_modules(tree) & INFRA_FRAMEWORK_MODULES:
            violations.append(
                f"{f.relative_to(ROOT)} → {mod} (该模块依赖框架，检索链 import 它会绕过 R20)"
            )
        if f.name not in {"bootstrap.py", "pipeline.py"}:
            for mod in imported_modules(tree):
                if mod == "src.infra" or mod.startswith("src.infra."):
                    violations.append(
                        f"{f.relative_to(ROOT)} → {mod} "
                        "(检索策略必须依赖端口，不得直接 import infra)"
                    )

    # infra 是底座：向上 import 会成环
    for f in sorted((SRC / "infra").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        checked += 1
        for root in imported_roots(tree) & INFRA_FORBIDDEN_SRC:
            violations.append(f"{f.relative_to(ROOT)} → src.{root} (infra 是底座，不得依赖上层)")

    # 编排不反向依赖接入层
    for f in sorted((SRC / "agents").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        checked += 1
        for root in imported_roots(tree) & AGENTS_FORBIDDEN_SRC:
            violations.append(f"{f.relative_to(ROOT)} → src.{root} (编排层不得依赖接入层)")

    # 共用客户端必须留在 infra/：出现在 ingestion/ 就是放错了
    for stray in ("embedder.py", "embeddings.py", "vectorstore.py"):
        if (SRC / FORBIDDEN / stray).exists():
            violations.append(f"src/{FORBIDDEN}/{stray} 存在；共用客户端应在 src/infra/")

    print(f"检查 {checked} 个在线链文件")
    if violations:
        for v in violations:
            print(f"  VIOLATION  {v}")
        return 1
    print("依赖方向 OK：在线链不依赖离线链，infra 不依赖上层")
    print(f"检索链 OK：{len(retrieval_files)} 个文件零框架 import，策略模块无直接 infra import")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
