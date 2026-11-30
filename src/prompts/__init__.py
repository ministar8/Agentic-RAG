"""提示词加载：文本放 .md，代码只负责读取、展开、渲染。

每个 .md 可用一行 `---USER---` 分隔 system 段与 user 段；user 段可省略——只有
system 段的提示词（如 `answer`）由 agent 的消息与工具结果承担问题与证据，
不再在模板里渲染。共享片段用严格整行标记 `@@INCLUDE: name@@` 引入
`_partials/<name>.md`（先于模板解析替换，不递归）。
占位符沿用 `ChatPromptTemplate` 的 `{name}` 语法（字面花括号写双花括号）。

机制：
- **内容寻址缓存**：key = 展开后文本的 sha256，片段改动即重解析，不拿旧模板；
- **PROMPTS 注册表**是占位符契约的单一真源，`load()` 逐份校验；
- `validate()` 启动期跑契约 + 哑值/空值剖面 + 卫生不变量（service lifespan 调用）；
- `prompt_sha()` 无参，哈希全部提示词 + 片段，写进 meta 供溯源。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

_DIR = Path(__file__).resolve().parent
_PARTIAL_DIR = _DIR / "_partials"
_SEP = "---USER---"
_INCLUDE_RE = re.compile(r"^@@INCLUDE:[ \t]*([a-z_]+)[ \t]*@@$", re.MULTILINE)

# 名称 → 占位符契约。新增提示词 = 加一行 + 加一个文件。
# `answer` 只有 system 段：问题、历史与证据由 agent 消息与 ToolMessage 承担，无占位符。
PROMPTS: dict[str, tuple[str, ...]] = {
    "assess": ("evidence", "question"),
    "rewrite": ("question", "reason", "tried", "history"),
    "answer": (),
}

_TEMPLATE_CACHE: dict[str, ChatPromptTemplate] = {}


def _read_partial(name: str) -> str:
    """读片段原文；不存在或含 INCLUDE 标记（禁止递归）即抛错。"""
    path = _PARTIAL_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"缺少提示词片段 {path}")
    text = path.read_text(encoding="utf-8").strip()
    if _INCLUDE_RE.search(text):
        raise ValueError(f"片段 {name!r} 含 INCLUDE 标记（不允许递归）")
    return text


def partial(name: str) -> str:
    """读片段原文，供节点作为变量值注入（值上下文，花括号不会被二次解析）。"""
    return _read_partial(name)


def _expand(text: str) -> str:
    """把 `@@INCLUDE: name@@` 整行替换为片段内容（单次、不递归）。"""

    def repl(m: re.Match[str]) -> str:
        return _read_partial(m.group(1))

    return _INCLUDE_RE.sub(repl, text)


def load(name: str) -> ChatPromptTemplate:
    """读取并展开提示词，返回缓存的模板；逐份校验占位符契约。"""
    if name not in PROMPTS:
        raise ValueError(f"未注册的提示词 {name!r}（先在 PROMPTS 登记；片段不能独立 load）")
    path = _DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"缺少提示词文件 {path}")
    raw = _expand(path.read_text(encoding="utf-8"))
    key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    template = _TEMPLATE_CACHE.get(key)
    if template is None:
        system, _, user = raw.partition(_SEP)
        if not system.strip():
            raise ValueError(f"{path.name} 缺少 system 段")
        parts: list[tuple[str, str]] = [("system", system.strip())]
        if user.strip():
            parts.append(("human", user.strip()))
        template = ChatPromptTemplate.from_messages(parts)
        _TEMPLATE_CACHE[key] = template
    actual = tuple(sorted(template.input_variables))
    expected = tuple(sorted(PROMPTS[name]))
    if actual != expected:
        raise ValueError(f"{name} 占位符与契约不一致：模板 {actual}，登记 {expected}")
    return template


def prompt_sha() -> str:
    """全部注册提示词 + 全部片段的內容指纹（前 8 位），写进 meta 供答案溯源。

    `read_text` 归一 CRLF，指纹不随检出平台变化；按名排序保证确定。
    """
    h = hashlib.sha256()
    for name in sorted(PROMPTS):
        h.update((_DIR / f"{name}.md").read_text(encoding="utf-8").encode("utf-8"))
    for path in sorted(_PARTIAL_DIR.glob("*.md")):
        h.update(path.read_text(encoding="utf-8").encode("utf-8"))
    return h.hexdigest()[:8]


def _check_hygiene(
    name: str,
    label: str,
    template: ChatPromptTemplate,
    values: dict[str, str],
    *,
    no_blank_run: bool,
) -> None:
    """渲染一组取值并查卫生不变量：不尾随空白；no_blank_run 时禁三连换行。"""
    for msg in template.format_messages(**values):
        content = msg.content
        if not isinstance(content, str):
            raise ValueError(f"{name} [{label}] 渲染出非文本消息")
        if content != content.rstrip():
            raise ValueError(f"{name} [{label}] 渲染以空白结尾（多余空行 / 粘连）")
        if no_blank_run and "\n\n\n" in content:
            raise ValueError(f"{name} [{label}] 渲染含三连换行（多余空行）")


def validate() -> None:
    """启动期校验：契约一致 + 哑值/空值剖面渲染 + 卫生不变量。

    空值剖面覆盖「非降级 / 空字段」线上路径；空字段产生的合法空行不计三连换行
    违规（故 no_blank_run 只对哑值剖面）。只有 system 段的提示词无占位符，两个剖面等价。
    """
    for name, variables in PROMPTS.items():
        template = load(name)
        _check_hygiene(name, "dummy", template, {v: "x" for v in variables}, no_blank_run=True)
        _check_hygiene(name, "empty", template, {v: "" for v in variables}, no_blank_run=False)
