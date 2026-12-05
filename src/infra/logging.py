"""日志初始化：全项目唯一的 `basicConfig` 入口。

库代码仅通过 `logging.getLogger(__name__)` 输出日志，不自行配置 handler 或 level；
进程入口（`src/main.py`、各 CLI）统一调用 `setup_logging()`。
"""

from __future__ import annotations

import logging

from src.infra import settings as C

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s  %(message)s"
_DATE = "%H:%M:%S"
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3")


def setup_logging(level: str | None = None, *, plain: bool = False) -> int:
    """配置根 logger 并返回生效级别；可重复调用（`force=True` 替换旧 handler）。

    Args:
        level: 日志级别名；为空时回退到 `settings.LOG_LEVEL`（默认 INFO）。
        plain: True 时仅输出消息正文，适用于离线进度类 CLI。
    """
    raw = (level or "").strip() or (C.LOG_LEVEL or "").strip() or "INFO"
    value = logging.getLevelNamesMapping().get(raw.upper(), logging.INFO)
    logging.basicConfig(
        level=value,
        format="%(message)s" if plain else _FORMAT,
        datefmt=_DATE,
        force=True,
    )
    # 压低第三方 HTTP 客户端的 INFO 噪音，同时不低于根日志级别
    noisy_level = max(value, logging.WARNING)
    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(noisy_level)
    return value
