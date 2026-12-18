"""轻量提示词模板封装：变量契约、确定性 SHA-256 指纹与安全渲染。"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)

logger = logging.getLogger(__name__)

PromptValue = str | int | float | bool


def _fingerprint_parts(template: ChatPromptTemplate) -> list[str]:
    parts: list[str] = []
    for msg in template.messages:
        prompt = getattr(msg, "prompt", None)
        raw = getattr(prompt, "template", None)
        if not isinstance(raw, str):
            raw = str(getattr(msg, "content", ""))
        parts.append(f"{type(msg).__name__}:{raw.replace('\r\n', '\n')}")
    return parts


def _check_hygiene(prompt_id: str, messages: list[BaseMessage]) -> None:
    """校验渲染结果无尾随空白与三连空行。"""
    for msg in messages:
        content = msg.content
        if not isinstance(content, str):
            raise TypeError(f"提示词 {prompt_id!r} 渲染出非文本消息")
        if content != content.rstrip():
            raise ValueError(f"提示词 {prompt_id!r} 渲染以空白结尾（多余空行或尾随空格）")
        if "\n\n\n" in content:
            raise ValueError(f"提示词 {prompt_id!r} 渲染含三连换行（多余空行）")


@dataclass(frozen=True)
class PromptSpec:
    """单个在线提示词的不可变定义（含变量核对、指纹与渲染入口）。"""

    id: str
    version: str
    template: ChatPromptTemplate
    required_vars: tuple[str, ...] = ()
    _sha: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """构造期核对标识、消息段与模板占位变量一致性，并冻结 8 位 SHA-256 指纹。"""
        if not self.id.strip() or not self.version.strip():
            raise ValueError("提示词 id 与 version 不能为空")
        if not self.template.messages:
            raise ValueError(f"提示词 {self.id!r} 至少需要一条消息模板")
        req = set(self.required_vars)
        if len(req) != len(self.required_vars):
            raise ValueError(f"提示词 {self.id!r} 的 required_vars 存在重复项")
        actual = set(self.template.input_variables)
        if actual != req:
            raise ValueError(
                f"提示词 {self.id!r} 必填变量与模板不一致："
                f"模板 {sorted(actual)}，声明 {sorted(req)}"
            )
        digest = hashlib.sha256()
        for part in _fingerprint_parts(self.template):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x00")
        object.__setattr__(self, "_sha", digest.hexdigest()[:8])

    @property
    def sha(self) -> str:
        """基于模板各消息角色与源码内容的 8 位确定性 SHA-256 指纹。"""
        return self._sha

    def _validate_kwargs(self, expected: set[str], kwargs: Mapping[str, PromptValue]) -> None:
        provided = set(kwargs)
        missing = expected - provided
        if missing:
            raise ValueError(f"提示词 {self.id!r} 缺少必填变量：{sorted(missing)}")
        extra = provided - expected
        if extra:
            raise ValueError(f"提示词 {self.id!r} 传入未声明变量：{sorted(extra)}")

    def format_messages(self, **kwargs: PromptValue) -> list[BaseMessage]:
        """校验变量并渲染完整消息列表。"""
        self._validate_kwargs(set(self.required_vars), kwargs)
        messages = self.template.format_messages(**kwargs)
        logger.debug(
            "渲染提示词 id=%s version=%s sha=%s msgs=%d",
            self.id,
            self.version,
            self.sha,
            len(messages),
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
        self._validate_kwargs(set(target.input_variables), kwargs)
        rendered = target.format(**kwargs).content
        if not isinstance(rendered, str) or not rendered.strip():
            raise ValueError(f"提示词 {self.id!r} 的 {role_label} 段渲染结果为空")
        return rendered

    def render_system(self, **kwargs: PromptValue) -> str:
        """渲染并返回 `system` 段文本。"""
        return self._render_single_role(SystemMessagePromptTemplate, "system", kwargs)

    def render_human(self, **kwargs: PromptValue) -> str:
        """渲染并返回 `human` 段文本。"""
        return self._render_single_role(HumanMessagePromptTemplate, "human", kwargs)

    def validate(self) -> None:
        """用占位取值执行渲染与卫生校验（供启动期自检调用）。"""
        sample = {k: "x" for k in self.required_vars}
        _check_hygiene(self.id, self.format_messages(**sample))
