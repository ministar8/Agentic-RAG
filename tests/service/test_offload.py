"""同步 store 调用必须离开事件循环：一条慢查询不能拖住同进程的其它请求。

不用 `TestClient`：这里要证明的是「两个协程能否重叠执行」，直接在同一事件循环里
`gather` 两个 service 调用最干净，也不用依赖 FastAPI 线程门户的调度细节。

判定方式是时间差：把某次 store 调用打桩成固定耗时，串行执行是 2 倍，并发接近 1 倍。
这比断言「有没有调用 run_db」稳——后者是实现细节，前者才是要守住的承诺。
"""

from __future__ import annotations

import asyncio
import time
import unittest
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver

from src.services.sessions import SessionService
from src.stores.sessions import SessionStore

# 单次慢查询的桩耗时与判定阈值：阈值取 1.7 倍，串行（2 倍）必失败、并发（约 1 倍）有余量。
SLOW = 0.3
LIMIT = SLOW * 1.7


class OffloadTests(unittest.IsolatedAsyncioTestCase):
    """用并发耗时证明同步 SQLite 已经挪进线程池。"""

    async def asyncSetUp(self) -> None:
        self.store = SessionStore(":memory:")
        self.service = SessionService(checkpointer=InMemorySaver(), sessions=self.store)
        self.meta, _ = await self.service.create("local", "并发", None)

    async def test_slow_list_does_not_block_another_list(self) -> None:
        original = self.store.list

        def slow_list(owner: str):
            time.sleep(SLOW)
            return original(owner)

        with patch.object(self.store, "list", side_effect=slow_list):
            started = time.perf_counter()
            results = await asyncio.gather(self.service.list("local"), self.service.list("local"))
            elapsed = time.perf_counter() - started

        self.assertEqual(len(results[0]), 1, "打桩只改耗时，不该改结果")
        self.assertLess(
            elapsed,
            LIMIT,
            f"两次 list 串行执行（{elapsed:.2f}s）：同步 SQLite 又回到事件循环里了",
        )

    async def test_slow_auth_does_not_block_another_detail(self) -> None:
        """`detail` 走 authorize → `store.get`，这是全部会话端点的公共前置。"""
        original = self.store.get

        def slow_get(owner: str, session_id: str):
            time.sleep(SLOW)
            return original(owner, session_id)

        with patch.object(self.store, "get", side_effect=slow_get):
            started = time.perf_counter()
            await asyncio.gather(
                self.service.detail("local", self.meta.session_id),
                self.service.detail("local", self.meta.session_id),
            )
            elapsed = time.perf_counter() - started

        self.assertLess(
            elapsed, LIMIT, f"两次鉴权串行（{elapsed:.2f}s）：authorize 没有离开事件循环"
        )
