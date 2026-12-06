"""进行中运行的取消注册表：`run_id` → `anyio.CancelScope`。

通过 `CancelScope` 只取消图执行段，作用域退出后流仍可补发 `error(code="CANCELLED")`
终止帧。注册表驻留单进程内存，不支持跨 worker 取消。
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
