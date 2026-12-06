"""架构依赖边界检查：分层方向、检索链零框架、底座单向与接入层隔离。

用法：python scripts/check_deps.py
退出码 0 表示无违规，1 表示发现违规（可直接接入 CI 或 pre-commit）。

核心规则：
1. 在线链（infra/prompts/retrieval/tools/agents/memory/stores/services/api）不得依赖 `ingestion`；
2. `retrieval` 保持零框架依赖，不得向上依赖上层包或 `infra` 中依赖框架的模块；
3. `infra` 为最底层底座，不得依赖任何上层包；
4. 共用客户端（embeddings / vectorstore）必须留在 `infra`；
5. `retrieval` 策略模块不得直接 import `infra`（仅 `src/retrieval/bootstrap.py` 豁免）；
6. 分层单向：`prompts` 零跨包依赖，`tools` 不向上依赖，`agents` 不依赖 `memory` 及接入层，
   `memory` 不依赖接入层，`api` 只依赖 `services`，`services`/`stores` 不反向依赖上层。
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 在线链全部包：均不得依赖离线链 `ingestion`。
ONLINE_PACKAGES = (
    "infra",
    "prompts",
    "retrieval",
    "tools",
    "agents",
    "memory",
    "stores",
    "services",
    "api",
)
FORBIDDEN = "ingestion"

# 接入层三包：底座、提示词、检索、工具、编排、记忆层均不得依赖它们。
UPPER_PACKAGES = {"api", "services", "stores"}

# 检索链禁止引入的框架顶层包。
RETRIEVAL_FRAMEWORKS = {
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_community",
    "langgraph",
    "llama_index",
}

# 检索链禁止依赖的上层包。
RETRIEVAL_FORBIDDEN_SRC = {"prompts", "tools", "agents", "memory"} | UPPER_PACKAGES

# `infra` 中依赖框架的模块：检索链（含 bootstrap）不得引入，避免绕过零框架约束。
INFRA_FRAMEWORK_MODULES = {"src.infra.llm", "src.infra.checkpointer"}

# `infra` 为最底层底座，向上依赖会形成循环依赖。
INFRA_FORBIDDEN_SRC = {
    "prompts",
    "retrieval",
    "tools",
    "agents",
    "ingestion",
    "memory",
} | UPPER_PACKAGES

# 编排层不反向依赖记忆读投影或接入层。
AGENTS_FORBIDDEN_SRC = {"memory"} | UPPER_PACKAGES

# HTTP 层只依赖 `services`，不得跳层直连实现包。
API_FORBIDDEN_SRC = {"agents", "infra", "memory", "prompts", "retrieval", "stores", "tools"}

# 其余包的单向禁令表。
LAYER_FORBIDDEN_SRC: dict[str, set[str]] = {
    "prompts": {"infra", "retrieval", "tools", "agents", "memory"} | UPPER_PACKAGES,
    "tools": {"prompts", "agents", "memory"} | UPPER_PACKAGES,
    "memory": set(UPPER_PACKAGES),
    "services": {"api"},
    "stores": {"api", "services"},
}


def _resolved_targets(tree: ast.AST, *, package: tuple[str, ...] = ()) -> set[str]:
    """解析 AST 中的全部 import 目标为绝对模块名（展开 `ImportFrom` 与相对导入）。"""
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base_parts: tuple[str, ...]
            if node.level > 0:
                if not package:
                    continue
                trim = node.level - 1
                if trim > len(package):
                    continue
                prefix = package[: len(package) - trim]
                mod_parts = tuple(node.module.split(".")) if node.module else ()
                base_parts = prefix + mod_parts
            elif node.module:
                base_parts = tuple(node.module.split("."))
            else:
                continue

            if base_parts:
                base = ".".join(base_parts)
                targets.add(base)
                for alias in node.names:
                    if alias.name != "*":
                        targets.add(f"{base}.{alias.name}")
            else:
                for alias in node.names:
                    if alias.name != "*":
                        targets.add(alias.name)
    return targets


def _package_of(path: Path, root: Path) -> tuple[str, ...]:
    """返回源文件相对 `root` 所在包的路径分段（用于解析相对导入）。"""
    return path.relative_to(root).parent.parts


def imported_roots(tree: ast.AST, *, package: tuple[str, ...] = ()) -> set[str]:
    """收集 `src.<pkg>` 的一级包名，覆盖 `from src import X` 与跨包相对导入。"""
    roots: set[str] = set()
    for target in _resolved_targets(tree, package=package):
        parts = target.split(".")
        if len(parts) >= 2 and parts[0] == "src":
            roots.add(parts[1])
    return roots


def imported_modules(tree: ast.AST, *, package: tuple[str, ...] = ()) -> set[str]:
    """收集 `src.*` 完整模块名（含 `from src.infra import llm` 展开出的 `src.infra.llm`）。"""
    return {
        target
        for target in _resolved_targets(tree, package=package)
        if target == "src" or target.startswith("src.")
    }


def all_import_roots(tree: ast.AST, *, package: tuple[str, ...] = ()) -> set[str]:
    """收集所有 import 目标的顶层包名（不限 `src.*`）。"""
    return {target.split(".")[0] for target in _resolved_targets(tree, package=package)}


def main(root: Path = ROOT) -> int:
    """执行全仓依赖边界检查；`root` 可注入以便单元测试使用临时目录。"""
    violations: list[str] = []
    checked = 0
    src = root / "src"

    for pkg in ONLINE_PACKAGES:
        pkg_dir = src / pkg
        if not pkg_dir.exists():
            continue
        for f in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            pkg_parts = _package_of(f, root)
            checked += 1
            for root_pkg in sorted(imported_roots(tree, package=pkg_parts)):
                if root_pkg == FORBIDDEN:
                    violations.append(
                        f"{f.relative_to(root)} → src.{root_pkg} (在线链不得依赖离线链)"
                    )

    retrieval_dir = src / "retrieval"
    retrieval_files = sorted(retrieval_dir.rglob("*.py")) if retrieval_dir.exists() else []
    bootstrap_path = retrieval_dir / "bootstrap.py"
    for f in retrieval_files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        pkg_parts = _package_of(f, root)
        for pkg in sorted(all_import_roots(tree, package=pkg_parts) & RETRIEVAL_FRAMEWORKS):
            violations.append(f"{f.relative_to(root)} → {pkg} (RAG 检索链不得依赖框架)")
        for root_pkg in sorted(imported_roots(tree, package=pkg_parts) & RETRIEVAL_FORBIDDEN_SRC):
            violations.append(f"{f.relative_to(root)} → src.{root_pkg} (检索链不得依赖上层)")
        mods = imported_modules(tree, package=pkg_parts)
        for mod in sorted(mods & INFRA_FRAMEWORK_MODULES):
            violations.append(f"{f.relative_to(root)} → {mod} (该模块依赖框架，检索链不得引入)")
        if f != bootstrap_path:
            for mod in sorted(mods):
                if mod == "src.infra" or mod.startswith("src.infra."):
                    violations.append(
                        f"{f.relative_to(root)} → {mod} "
                        "(检索策略必须依赖端口，不得直接 import infra)"
                    )

    infra_dir = src / "infra"
    if infra_dir.exists():
        for f in sorted(infra_dir.rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            pkg_parts = _package_of(f, root)
            for root_pkg in sorted(imported_roots(tree, package=pkg_parts) & INFRA_FORBIDDEN_SRC):
                violations.append(
                    f"{f.relative_to(root)} → src.{root_pkg} (infra 是底座，不得依赖上层)"
                )

    agents_dir = src / "agents"
    if agents_dir.exists():
        for f in sorted(agents_dir.rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            pkg_parts = _package_of(f, root)
            for root_pkg in sorted(imported_roots(tree, package=pkg_parts) & AGENTS_FORBIDDEN_SRC):
                violations.append(
                    f"{f.relative_to(root)} → src.{root_pkg} (编排层不得依赖记忆或接入层)"
                )

    api_dir = src / "api"
    if api_dir.exists():
        for f in sorted(api_dir.rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            pkg_parts = _package_of(f, root)
            for root_pkg in sorted(imported_roots(tree, package=pkg_parts) & API_FORBIDDEN_SRC):
                violations.append(
                    f"{f.relative_to(root)} → src.{root_pkg} (api 只能依赖 services，不得跳层)"
                )

    for pkg, forbidden in LAYER_FORBIDDEN_SRC.items():
        pkg_dir = src / pkg
        if not pkg_dir.exists():
            continue
        for f in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            pkg_parts = _package_of(f, root)
            for root_pkg in sorted(imported_roots(tree, package=pkg_parts) & forbidden):
                violations.append(
                    f"{f.relative_to(root)} → src.{root_pkg} ({pkg} 是下层，不得反向 import 上层)"
                )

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
