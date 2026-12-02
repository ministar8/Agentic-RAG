"""进行中运行的取消开关：`run_id` → 取消作用域。

**为什么需要独立登记**：聊天端点是长连接流，用户点「停止」时还在等模型或工具返回。
只靠「客户端断开」不可靠——浏览器关了页面、代理缓冲、或者前端刻意保留连接想看终止帧，
都会让后端任务继续跑到底。取消接口需要一个**能触达那个正在跑的任务**的句柄，
`run_id` 是唯一在 `start` 帧里就给出去的标识，所以拿它做键。

**为什么用 `anyio.CancelScope` 而不是 `task.cancel()`**：`task.cancel()` 会把取消
抛到响应发送那一层，客户端大概率收不到终止帧，只能看到连接被掐；而 CancelScope 只
取消「包在里面的那一段」——作用域退出后取消被吞掉，生成器还能继续发一帧
`error(code="CANCELLED")`，让前端把气泡收尾成「已停止」而不是「网络错误」。

**限制**：句柄只在本进程内存里，和多 worker 不兼容（与占用集合同一前提）。跨进程取消
需要把取消请求写进库里再让工作进程轮询或订阅，属于换传输层的事。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import anyio

_lock = threading.Lock()
_runs: dict[str, RunHandle] = {}


@dataclass
class RunHandle:
    """一次进行中运行的取消入口；`owner` 用于取消接口的归属校验。"""

    run_id: str
    session_id: str
    owner: str
    scope: anyio.CancelScope = field(repr=False)


def register(handle: RunHandle) -> None:
    """登记进行中的运行（同一 run_id 覆盖旧值：id 唯一，重复登记只可能是重试）。"""
    with _lock:
        _runs[handle.run_id] = handle


def unregister(run_id: str) -> None:
    """注销进行中的运行。

    运行结束后必须调用，否则取消接口会把已完成的运行当成可取消的
    （回 200 + `cancelled=true`，而实际上没有任务被掐到）。
    """
    with _lock:
        _runs.pop(run_id, None)


def lookup(run_id: str) -> RunHandle | None:
    """取句柄；不存在说明这轮已经结束或从没开始过。"""
    with _lock:
        return _runs.get(run_id)


def cancel(run_id: str, *, owner: str | None = None) -> bool:
    """请求取消，返回「是否真的掐到了这一轮」。

    完全幂等：已经结束、从没开始、或不属于 `owner` 的 run 都只返回 False，不抛错也不改
    别人句柄的状态。让调用方把「没任务」当正常结果处理，前端连点停止就不会报错。
    """
    handle = lookup(run_id)
    if handle is None:
        return False
    if owner is not None and handle.owner != owner:
        # 别人的运行：当成「没有这一轮」，既不动它也不暴露它存在
        return False
    handle.scope.cancel()
    return True
