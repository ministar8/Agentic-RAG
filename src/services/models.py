"""模型目录：把静态渠道配置投影成前端可用的白名单。

路由不该直接读 `infra.settings`——「哪些渠道、哪些模型可选」是业务规则，不是 HTTP 细节。
现在它在这里成形，api 只把结果翻成响应形状；哪天要按用户/租户过滤渠道，改这一个文件即可。

安全边界：`CHANNEL_CONFIGS` 里的 base_url 与密钥一律不出现在返回值里。
"""

from __future__ import annotations

from src.infra import settings as C
from src.services.dto import ModelChannelRow, ModelsCatalog


def catalog() -> ModelsCatalog:
    """当前可选渠道与默认模型；stub 时 `default_model` 为 None。"""
    channels: list[ModelChannelRow] = [
        {
            "channel_id": cid,
            "label": str(cfg["label"]),
            "models": [str(m) for m in cfg["models"]],
        }
        for cid, cfg in C.CHANNEL_CONFIGS.items()
    ]
    provider = (C.LLM_PROVIDER or "stub").strip().lower()
    is_stub = provider == "stub"
    return {
        "channels": channels,
        "is_stub": is_stub,
        "default_model": None if is_stub else C.LLM_MODEL,
    }
