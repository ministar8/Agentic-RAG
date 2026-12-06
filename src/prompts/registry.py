"""提示词统一注册表、启动期全量校验、全局指纹与调试 CLI。

运行 `python -m src.prompts.registry` 可查看所有已注册提示词的版本、变量契约与内容指纹；
附加 `--dump [ID]` 可打印样例渲染结果，便于离线核对与调试。
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping
from types import MappingProxyType

from src.prompts.base import PromptMeta, PromptSpec
from src.prompts.templates import ALL_SPECS


def _build_registry(specs: tuple[PromptSpec, ...]) -> Mapping[str, PromptSpec]:
    registry: dict[str, PromptSpec] = {}
    for spec in specs:
        if spec.id in registry:
            raise ValueError(f"重复注册的提示词 id：{spec.id!r}")
        registry[spec.id] = spec
    return MappingProxyType(registry)


# 全局只读提示词注册表。
REGISTRY: Mapping[str, PromptSpec] = _build_registry(ALL_SPECS)


def get_prompt(prompt_id: str) -> PromptSpec:
    """按标识获取已注册的 `PromptSpec`。

    Args:
        prompt_id: 提示词唯一标识。

    Returns:
        对应的 `PromptSpec`。

    Raises:
        KeyError: `prompt_id` 未在注册表中登记。
    """
    if prompt_id not in REGISTRY:
        raise KeyError(f"未注册的提示词 {prompt_id!r}，可选：{sorted(REGISTRY)}")
    return REGISTRY[prompt_id]


def validate_all() -> None:
    """启动期校验全部已注册提示词的变量契约、样例渲染与文本卫生。"""
    for spec in REGISTRY.values():
        spec.validate()


def prompt_manifest() -> dict[str, PromptMeta]:
    """返回所有已注册提示词的 `(id, version, sha)` 溯源清单。"""
    return {pid: REGISTRY[pid].meta for pid in sorted(REGISTRY)}


def prompt_fingerprint() -> str:
    """计算全套在线提示词的单一真源组合指纹，供写入运行元数据与日志追踪。

    Returns:
        形如 `<总sha8>|answer_repair:<sha8>|policy_answer:<sha8>|route:<sha8>` 的确定性指纹。
    """
    digest = hashlib.sha256()
    segments: list[str] = []
    for pid in sorted(REGISTRY):
        spec = REGISTRY[pid]
        digest.update(f"{spec.id}\x00{spec.version}\x00{spec.sha}\x00".encode())
        segments.append(f"{spec.id}:{spec.sha}")
    overall = digest.hexdigest()[:8]
    return "|".join([overall, *segments])


def main(argv: list[str] | None = None) -> int:
    """命令行入口：校验并查看已注册提示词的元信息与样例渲染结果。"""
    parser = argparse.ArgumentParser(description="提示词注册表校验与调试预览")
    parser.add_argument(
        "--dump",
        nargs="?",
        const="*",
        default=None,
        help="输出样例渲染正文（不带参数打印全部，或指定单个 prompt_id）",
    )
    args = parser.parse_args(argv)

    validate_all()
    print(f"指纹：{prompt_fingerprint()}")
    for pid in sorted(REGISTRY):
        spec = REGISTRY[pid]
        req = ", ".join(spec.required_vars) or "无"
        opt = ", ".join(spec.optional_vars) or "无"
        print(f"- {spec.id}  v={spec.version}  sha={spec.sha}  必填=[{req}]  可选=[{opt}]")

    if args.dump is not None:
        targets = sorted(REGISTRY) if args.dump == "*" else [args.dump]
        for pid in targets:
            spec = get_prompt(pid)
            print(f"\n=== {spec.id} ({spec.version} / {spec.sha}) ===")
            for msg in spec.format_messages(**dict(spec.example_vars)):
                print(f"[{msg.type}]\n{msg.content}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
