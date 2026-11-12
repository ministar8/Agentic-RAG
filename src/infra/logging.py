"""日志配置：全项目**唯一**的 `basicConfig` 入口。

库代码（`infra/` `retrieval/` `workflow/` `tools/`）只
`logging.getLogger(__name__)`，不配置 handler、不设 level——否则模块被 import
一次就会污染宿主进程的日志，CLI、服务、评测脚本会互相打架。

入口负责调 `setup_logging()`：`indexer` 这类 CLI、`service/app.py` 的 lifespan。

进度类日志的规矩：**批量作业才打**。单条查询不该在服务日志里留「编码 1/1」
这种行——这条规则落在 `embeddings` 里（`len(texts) > batch_size` 才输出）。
"""

from __future__ import annotations

import logging

from src.infra import settings as C

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s  %(message)s"
_DATE = "%H:%M:%S"


def setup_logging(level: str | None = None, *, plain: bool = False) -> int:
    """配置根 logger，返回生效的级别。可重复调用（`force=True` 会替换旧 handler）。

    `plain=True` 只输出消息本身，给离线 CLI 用（建索引时只想要「写入 320/491」
    这种进度行，不想要时间戳前缀）。
    """
    name = (level or C.LOG_LEVEL or "INFO").upper()
    value = getattr(logging, name, None)
    if not isinstance(value, int):
        value = logging.INFO
    logging.basicConfig(
        level=value,
        format="%(message)s" if plain else _FORMAT,
        datefmt=_DATE,
        force=True,
    )
    # 第三方库的 INFO 噪音压到 WARNING：httpx 每个请求打一行，
    # 服务跑起来会把业务日志淹掉（Qdrant 一次查询一行、TEI 一次编码一行）。
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return value
