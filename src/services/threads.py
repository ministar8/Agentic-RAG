"""同步数据库调用卸载：通过 `anyio.to_thread` 将同步 SQLite 读写移出事件循环。

统一使用 `anyio`，与 `src.services.chat` 的 `CancelScope` 保持一致的取消语义。
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import anyio.to_thread


async def run_db[**P, T](fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """在线程池里执行一次同步 DB 调用，返回其结果。

    用法与 `asyncio.to_thread` 一致：`await run_db(self.sessions.list, owner)`。
    只用于「短、可重试、无跨调用状态」的 store 方法；有事务语义的多步写入仍应留在
    服务层用一个调用包住，否则会拆成多次线程切换、失去原子性。
    """
    return await anyio.to_thread.run_sync(partial(fn, *args, **kwargs))
