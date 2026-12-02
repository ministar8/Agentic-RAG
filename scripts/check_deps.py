"""检查六条边界：分层方向、检索链零框架、infra 不反向依赖、共用能力归位、注入边界、接入层单向。

用法：python scripts/check_deps.py
退出码 0 = 无违规，1 = 发现违规（可直接接进 CI 或提交前检查）。

规则一览：
1. 在线链（infra/retrieval/tools/agents/api/services/stores/memory）不得 import `ingestion/`；
2. `retrieval/` 零框架（R20），且不得向上 import 任何上层包或 infra 的框架模块；
3. `infra/` 是底座，不得 import 任何上层包（会成环）；
4. 共用客户端（embeddings / vectorstore）必须留在 `infra/`；
5. `retrieval/` 策略模块不得直接 import `infra/`，具体实现只在 bootstrap 组合；
6. 接入层单向：`api` 只依赖 `services`；`services`/`stores` 不得 import `api`，
   `stores` 不得 import `services`。

`src/service/` 已在 2026-12 拆成 api / services / stores 三层，旧的「单包」规则随之改写；
`agents/` 仍不得 import 接入层任何包（编排不反向依赖 HTTP）。
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 在线链的包：允许依赖 infra/，但绝不能依赖 ingestion/（离线链）
ONLINE_PACKAGES = (
    "infra",
    "retrieval",
    "tools",
    "agents",
    "api",
    "services",
    "stores",
    "memory",
)
FORBIDDEN = "ingestion"

# 接入层三包：检索链、infra、agents 都不得碰它们
UPPER_PACKAGES = {"api", "services", "stores"}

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
RETRIEVAL_FORBIDDEN_SRC = {"tools", "agents"} | UPPER_PACKAGES

# infra/ 里依赖框架的两个模块：retrieval 一旦 import 它们，R20 就被绕过
INFRA_FRAMEWORK_MODULES = {"src.infra.llm", "src.infra.checkpointer"}

# infra 是底座，向上依赖会成环
INFRA_FORBIDDEN_SRC = {"retrieval", "tools", "agents", "ingestion", "memory"} | UPPER_PACKAGES

# 编排不反向依赖接入层：agents/ 一旦 import api/services/stores，分层就成环
AGENTS_FORBIDDEN_SRC = set(UPPER_PACKAGES)

# 接入层内部单向：api → services → stores。
# api 只认 services：类型与常量也由 services 转出，跳层 import 会把实现细节带进 HTTP 层。
API_FORBIDDEN_SRC = {"agents", "infra", "memory", "retrieval", "stores", "tools"}
# services/stores 反向 import api、stores import services 都是绕过事务边界。
LAYER_FORBIDDEN_SRC = {
    "services": {"api"},
    "stores": {"api", "services"},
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


def main(root: Path = ROOT) -> int:
    """命令行入口；`root` 可注入以便用临时目录自测规则真的会触发。"""
    violations: list[str] = []
    checked = 0
    src = root / "src"

    for pkg in ONLINE_PACKAGES:
        for f in sorted((src / pkg).rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            checked += 1
            for root_pkg in imported_roots(tree):
                if root_pkg == FORBIDDEN:
                    violations.append(
                        f"{f.relative_to(root)} → src.{root_pkg} (在线链不得依赖离线链)"
                    )

    # R20：检索链零框架依赖。检索策略是本文的研究对象，交给框架就没有可归因的部分。
    retrieval_files = sorted((src / "retrieval").rglob("*.py"))
    for f in retrieval_files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for pkg in all_import_roots(tree) & RETRIEVAL_FRAMEWORKS:
            violations.append(f"{f.relative_to(root)} → {pkg} (RAG 检索链不得依赖框架)")
        for root_pkg in imported_roots(tree) & RETRIEVAL_FORBIDDEN_SRC:
            violations.append(f"{f.relative_to(root)} → src.{root_pkg} (检索链不得依赖上层)")
        for mod in imported_modules(tree) & INFRA_FRAMEWORK_MODULES:
            violations.append(
                f"{f.relative_to(root)} → {mod} (该模块依赖框架，检索链 import 它会绕过 R20)"
            )
        if f.name != "bootstrap.py":
            for mod in imported_modules(tree):
                if mod == "src.infra" or mod.startswith("src.infra."):
                    violations.append(
                        f"{f.relative_to(root)} → {mod} "
                        "(检索策略必须依赖端口，不得直接 import infra)"
                    )

    # infra 是底座：向上 import 会成环（文件已在在线链循环计数，这里只查规则）
    for f in sorted((src / "infra").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for root_pkg in imported_roots(tree) & INFRA_FORBIDDEN_SRC:
            violations.append(
                f"{f.relative_to(root)} → src.{root_pkg} (infra 是底座，不得依赖上层)"
            )

    # 编排不反向依赖接入层
    for f in sorted((src / "agents").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for root_pkg in imported_roots(tree) & AGENTS_FORBIDDEN_SRC:
            violations.append(f"{f.relative_to(root)} → src.{root_pkg} (编排层不得依赖接入层)")

    # api 只依赖 services：stores/agents/infra 等实现层不得直接进 HTTP 层
    for f in sorted((src / "api").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for root_pkg in imported_roots(tree) & API_FORBIDDEN_SRC:
            violations.append(
                f"{f.relative_to(root)} → src.{root_pkg} (api 只能依赖 services，不得跳层)"
            )

    # 接入层单向：services 不得 import api，stores 不得 import api / services
    for pkg, forbidden in LAYER_FORBIDDEN_SRC.items():
        for f in sorted((src / pkg).rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            for root_pkg in imported_roots(tree) & forbidden:
                violations.append(
                    f"{f.relative_to(root)} → src.{root_pkg} ({pkg} 是下层，不得反向 import 上层)"
                )

    # 共用客户端必须留在 infra/：出现在 ingestion/ 就是放错了
    for stray in ("embedder.py", "embeddings.py", "vectorstore.py"):
        if (src / FORBIDDEN / stray).exists():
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
