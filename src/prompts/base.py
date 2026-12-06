"""提示词模板基类与契约校验。

通过不可变 `PromptSpec` 统一管理每个提示词的标识、版本、LangChain `ChatPromptTemplate`、
必填/可选变量契约、样例取值、确定性指纹与渲染日志。
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)

logger = logging.getLogger(__name__)

# 合法提示词标识：小写字母开头，仅含小写字母、数字与下划线。
_PROMPT_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# 提示词占位变量允许的值类型：标量文本/数值，或用于 MessagesPlaceholder 的消息序列。
PromptValue = str | int | float | bool | Sequence[BaseMessage]


class PromptMeta(TypedDict):
    """单个提示词的版本与内容溯源元数据。"""

    id: str
    version: str
    sha: str


def _message_fingerprint_parts(template: ChatPromptTemplate) -> list[str]:
    """抽取模板各消息段的角色与源码文本，用于计算确定性内容指纹。"""
    parts: list[str] = []
    for msg in template.messages:
        if isinstance(msg, MessagesPlaceholder):
            parts.append(f"placeholder:{msg.variable_name}:opt={msg.optional}")
            continue
        prompt = getattr(msg, "prompt", None)
        raw = getattr(prompt, "template", None)
        if not isinstance(raw, str):
            raw = str(getattr(msg, "content", ""))
        normalized = raw.replace("\r\n", "\n")
        parts.append(f"{type(msg).__name__}:{normalized}")
    return parts


def _check_hygiene(
    prompt_id: str,
    label: str,
    messages: list[BaseMessage],
    *,
    no_blank_run: bool,
) -> None:
    """校验渲染结果的文本卫生不变量：非空文本、无尾随空白、可选禁三连换行。"""
    for msg in messages:
        content = msg.content
        if not isinstance(content, str):
            raise TypeError(f"提示词 {prompt_id!r} [{label}] 渲染出非文本消息")
        if content != content.rstrip():
            raise ValueError(f"提示词 {prompt_id!r} [{label}] 渲染以空白结尾（多余空行或尾随空格）")
        if no_blank_run and "\n\n\n" in content:
            raise ValueError(f"提示词 {prompt_id!r} [{label}] 渲染含三连换行（多余空行）")


@dataclass(frozen=True)
class PromptSpec:
    """结构化提示词规格：封装 LangChain 模板、变量契约、内容指纹与安全渲染。

    Attributes:
        id: 提示词全局唯一标识（小写字母与下划线）。
        version: 语义化或日期版本号，用于变更追踪。
        description: 提示词用途简述。
        template: 原生 LangChain `ChatPromptTemplate`（支持 `MessagesPlaceholder` 与多角色）。
        required_vars: 模板必填占位变量名元组，构造期自动与 `template.input_variables` 核对。
        optional_vars: 模板可选占位变量名元组（如可选 `MessagesPlaceholder`）。
        example_vars: 供启动期自检与 CLI 预览使用的样例变量取值。
    """

    id: str
    version: str
    description: str
    template: ChatPromptTemplate
    required_vars: tuple[str, ...] = ()
    optional_vars: tuple[str, ...] = ()
    example_vars: Mapping[str, PromptValue] = field(default_factory=dict)
    _sha: str = field(init=False, repr=False, compare=False)

    def _validate_variable_contract(self) -> None:
        req = set(self.required_vars)
        opt = set(self.optional_vars)
        if len(req) != len(self.required_vars):
            raise ValueError(f"提示词 {self.id!r} 的 required_vars 存在重复项")
        if len(opt) != len(self.optional_vars):
            raise ValueError(f"提示词 {self.id!r} 的 optional_vars 存在重复项")
        if req & opt:
            raise ValueError(f"提示词 {self.id!r} 的必填与可选变量重叠：{sorted(req & opt)}")

        actual_req = set(self.template.input_variables)
        if actual_req != req:
            raise ValueError(
                f"提示词 {self.id!r} 必填变量与模板不一致："
                f"模板 {sorted(actual_req)}，声明 {sorted(req)}"
            )

        actual_opt = set(self.template.optional_variables)
        if actual_opt != opt:
            raise ValueError(
                f"提示词 {self.id!r} 可选变量与模板不一致："
                f"模板 {sorted(actual_opt)}，声明 {sorted(opt)}"
            )

        example_keys = set(self.example_vars)
        missing_examples = req - example_keys
        if missing_examples:
            raise ValueError(f"提示词 {self.id!r} 的 example_vars 缺少：{sorted(missing_examples)}")
        extra_examples = example_keys - (req | opt)
        if extra_examples:
            raise ValueError(
                f"提示词 {self.id!r} 的 example_vars 含未声明键：{sorted(extra_examples)}"
            )

    def _compute_sha(self) -> str:
        digest = hashlib.sha256()
        for part in _message_fingerprint_parts(self.template):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x00")
        return digest.hexdigest()[:8]

    def __post_init__(self) -> None:
        """构造期强校验：确保标识、消息段、变量声明与样例取值严格自洽，并冻结缓存字段。"""
        if not _PROMPT_ID_RE.fullmatch(self.id):
            raise ValueError(f"提示词 id 非法：{self.id!r}（须匹配 ^[a-z][a-z0-9_]*$）")
        if not self.version.strip():
            raise ValueError(f"提示词 {self.id!r} 的 version 不能为空")
        if not self.template.messages:
            raise ValueError(f"提示词 {self.id!r} 至少需要一条消息模板")
        self._validate_variable_contract()
        object.__setattr__(self, "example_vars", MappingProxyType(dict(self.example_vars)))
        object.__setattr__(self, "_sha", self._compute_sha())

    @property
    def sha(self) -> str:
        """基于模板各消息角色与源码内容的 8 位确定性 SHA-256 指纹。"""
        return self._sha

    @property
    def meta(self) -> PromptMeta:
        """返回供日志与 LangChain `Runnable` 元数据追踪的 `PromptMeta`。"""
        return {"id": self.id, "version": self.version, "sha": self.sha}

    def to_chat_prompt(self) -> ChatPromptTemplate:
        """返回原生 LangChain `ChatPromptTemplate`，可直接参与 `prompt | model` 管道。"""
        return self.template

    def _validate_kwargs(
        self, allowed: set[str], required: set[str], kwargs: Mapping[str, PromptValue]
    ) -> None:
        provided = set(kwargs)
        missing = required - provided
        if missing:
            raise ValueError(f"提示词 {self.id!r} 缺少必填变量：{sorted(missing)}")
        extra = provided - allowed
        if extra:
            raise ValueError(f"提示词 {self.id!r} 传入未声明变量：{sorted(extra)}")

    def format_messages(self, **kwargs: PromptValue) -> list[BaseMessage]:
        """校验变量并渲染完整消息列表，同时输出结构化调试日志。

        Args:
            **kwargs: 模板占位变量取值（须覆盖全部 `required_vars`，禁止传未声明变量）。

        Returns:
            渲染后的 LangChain `BaseMessage` 列表。

        Raises:
            ValueError: 缺少必填变量或传入未声明变量。
        """
        req = set(self.required_vars)
        allowed = req | set(self.optional_vars)
        self._validate_kwargs(allowed, req, kwargs)
        messages = self.template.format_messages(**kwargs)
        total_chars = sum(len(m.content) for m in messages if isinstance(m.content, str))
        logger.debug(
            "渲染提示词 id=%s version=%s sha=%s msgs=%d chars=%d vars=%s",
            self.id,
            self.version,
            self.sha,
            len(messages),
            total_chars,
            sorted(kwargs),
        )
        return messages

    def _render_single_role(
        self,
        role_cls: type[SystemMessagePromptTemplate | HumanMessagePromptTemplate],
        role_label: str,
        kwargs: Mapping[str, PromptValue],
    ) -> str:
        target = next((m for m in self.template.messages if isinstance(m, role_cls)), None)
        if target is None:
            raise ValueError(f"提示词 {self.id!r} 不包含 {role_label} 消息段")
        req = set(target.input_variables)
        self._validate_kwargs(req, req, kwargs)
        rendered = target.format(**kwargs).content
        if not isinstance(rendered, str) or not rendered.strip():
            raise ValueError(f"提示词 {self.id!r} 的 {role_label} 段渲染结果为空")
        logger.debug(
            "渲染单段提示词 id=%s role=%s version=%s sha=%s chars=%d",
            self.id,
            role_label,
            self.version,
            self.sha,
            len(rendered),
        )
        return rendered

    def render_system(self, **kwargs: PromptValue) -> str:
        """渲染并返回 `system` 段文本（供 `create_agent` 等仅需 system 字符串的入口）。

        Args:
            **kwargs: `system` 段所需的占位变量取值。

        Returns:
            渲染后的 system 文本。

        Raises:
            ValueError: 模板不含 `system` 段、变量不匹配或渲染结果为空。
        """
        return self._render_single_role(SystemMessagePromptTemplate, "system", kwargs)

    def render_human(self, **kwargs: PromptValue) -> str:
        """渲染并返回 `human` 段文本（供单条用户指令/修复提示词场景）。

        Args:
            **kwargs: `human` 段所需的占位变量取值。

        Returns:
            渲染后的 human 文本。

        Raises:
            ValueError: 模板不含 `human` 段、变量不匹配或渲染结果为空。
        """
        return self._render_single_role(HumanMessagePromptTemplate, "human", kwargs)

    def validate(self) -> None:
        """执行样例渲染与空值剖面卫生校验。

        Raises:
            ValueError: 渲染结果存在非文本、尾随空白或三连空行等卫生违规。
        """
        sample_msgs = self.format_messages(**dict(self.example_vars))
        _check_hygiene(self.id, "example", sample_msgs, no_blank_run=True)
        if self.required_vars:
            empty_kwargs = {
                k: ("" if isinstance(self.example_vars[k], str) else self.example_vars[k])
                for k in self.required_vars
            }
            empty_msgs = self.format_messages(**empty_kwargs)
            _check_hygiene(self.id, "empty", empty_msgs, no_blank_run=False)
