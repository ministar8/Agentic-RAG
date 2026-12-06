"""check_deps 自测：护栏本身也得被证明会触发。

用临时目录搭最小 src 树，逐条塞入违规 import，断言退出码与违规文案；
同时放一条合法样例证明 bootstrap 豁免仍然有效、不会误报。
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from scripts import check_deps

_PACKAGES = check_deps.ONLINE_PACKAGES


def _build(root: Path, files: dict[str, str]) -> None:
    """建最小 src 树：六个在线链包目录齐全，再写入给定文件。"""
    for pkg in _PACKAGES:
        (root / "src" / pkg).mkdir(parents=True, exist_ok=True)
    for rel, code in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")


def _run(root: Path) -> tuple[int, str]:
    """跑检查并捕获 stdout，避免自测输出污染测试报告。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = check_deps.main(root)
    return code, buf.getvalue()


class CheckDepsTests(unittest.TestCase):
    """每条规则至少一条正例一条反例。"""

    def test_clean_tree_passes(self) -> None:
        """全合法的树应返回 0，且报告检查过文件。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/agents/graph.py": "from src.infra.llm import ChatModel\n"})
            code, out = _run(root)
        self.assertEqual(code, 0)
        self.assertIn("检查 1 个在线链文件", out)
        self.assertNotIn("VIOLATION", out)

    def test_online_package_importing_ingestion_is_rejected(self) -> None:
        """agents/ 一旦 import 离线链就违规。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/agents/graph.py": "from src.ingestion.indexer import main\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("在线链不得依赖离线链", out)

    def test_retrieval_strategy_importing_framework_is_rejected(self) -> None:
        """retrieval/ 出现框架顶层包即违反 R20。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/retrieval/fusion.py": "import langgraph\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("不得依赖框架", out)

    def test_retrieval_strategy_importing_infra_is_rejected(self) -> None:
        """非 bootstrap 的策略模块直接 import infra 即违规。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/retrieval/fusion.py": "from src.infra import embeddings\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("不得直接 import infra", out)

    def test_bootstrap_is_exempt_from_infra_rule(self) -> None:
        """bootstrap 是唯一允许组合具体实现的文件，不应被误报。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(
                root,
                {"src/retrieval/bootstrap.py": "from src.infra.vectorstore import QdrantStore\n"},
            )
            code, out = _run(root)
        self.assertEqual(code, 0, out)

    def test_infra_importing_upward_is_rejected(self) -> None:
        """infra/ 向上依赖会成环。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/infra/x.py": "from src.retrieval.ports import Embedder\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("infra 是底座", out)

    def test_stray_shared_client_in_ingestion_is_rejected(self) -> None:
        """共用客户端出现在 ingestion/ 即放错位置。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/ingestion/embeddings.py": "", "src/agents/graph.py": ""})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("共用客户端应在 src/infra/", out)

    def test_services_importing_api_is_rejected(self) -> None:
        """services 反向 import api：用例层就会知道状态码与帧，分层白拆。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/services/chat.py": "from src.api.contracts import SseStart\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("services 是下层", out)

    def test_stores_importing_services_is_rejected(self) -> None:
        """stores 只能有 SQL，import services 说明业务判断漏进了仓储。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/stores/runs.py": "from src.services.errors import Conflict\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("stores 是下层", out)

    def test_api_importing_services_passes(self) -> None:
        """api 只依赖 services（类型/常量也由 services 转出）时不违规。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(
                root,
                {"src/api/routes.py": "from src.services.chat import ChatService\n"},
            )
            code, out = _run(root)
        self.assertEqual(code, 0, out)

    def test_api_importing_lower_layers_is_rejected(self) -> None:
        """api 跳层 import stores/agents/infra 会把实现细节带进 HTTP 层。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(
                root,
                {
                    "src/api/routes.py": (
                        "from src.stores.sessions import SessionStore\n"
                        "from src.agents.response import ChatResponse\n"
                        "from src.infra.llm import LLMError\n"
                    )
                },
            )
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("api 只能依赖 services", out)

    def test_agents_importing_api_is_rejected(self) -> None:
        """编排层不得依赖接入层，否则改 HTTP 会牵动图。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/agents/run.py": "from src.api.contracts import SseStart\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("编排层不得依赖记忆或接入层", out)

    def test_from_src_import_package_cannot_bypass_rules(self) -> None:
        """`from src import ingestion` 不得绕过一级包禁令。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/agents/graph.py": "from src import ingestion\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("在线链不得依赖离线链", out)

    def test_from_src_infra_import_framework_module_cannot_bypass_r20(self) -> None:
        """`from src.infra import llm` 在 bootstrap 中也不得绕过零框架禁令。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/retrieval/bootstrap.py": "from src.infra import llm\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("src.infra.llm", out)

    def test_relative_import_across_packages_cannot_bypass_rules(self) -> None:
        """跨包相对导入（`from ..agents import graph`）同样受边界约束。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build(root, {"src/retrieval/chain.py": "from ..agents import graph\n"})
            code, out = _run(root)
        self.assertEqual(code, 1)
        self.assertIn("检索链不得依赖上层", out)

    def test_prompts_tools_memory_layer_boundaries(self) -> None:
        """`prompts` 零跨包依赖，`tools` / `memory` 不得向上依赖。"""
        cases = [
            ("src/prompts/base.py", "from src.agents import prompt\n", "prompts 是下层"),
            ("src/tools/agent_tools.py", "from src.agents import schemas\n", "tools 是下层"),
            ("src/memory/sessions.py", "from src.services import sessions\n", "memory 是下层"),
            (
                "src/retrieval/sub/bootstrap.py",
                "from src.infra import settings\n",
                "不得直接 import infra",
            ),
        ]
        for rel, snippet, expected in cases:
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _build(root, {rel: snippet})
                code, out = _run(root)
            self.assertEqual(code, 1, out)
            self.assertIn(expected, out)


if __name__ == "__main__":
    unittest.main()
