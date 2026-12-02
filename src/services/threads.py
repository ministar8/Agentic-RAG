"""把同步 SQLite 调用挪出事件循环。

`stores` 的每次操作都是「新开短连接 → 用完即关」（内存模式则是
`check_same_thread=False` + 互斥锁），连接不跨线程共享，所以丢进线程池是安全的。

**为什么需要这一层**：`async def` 只有在 `await` 处才让出控制权。事件循环里直接调
`sqlite3` 是占着线程干活，同一进程的所有请求（包括正在推送的 SSE 流）都要等它——
`_conn()` 里的 `timeout=5.0` 意味着一次写锁等待就能把整个 worker 冻住 5 秒。

**只用 anyio**：与 `services/chat.py` 的 `CancelScope`、`get_cancelled_exc_class` 同一套
取消语义。混用 `asyncio.to_thread` 会在取消传播上产生两套规则。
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
