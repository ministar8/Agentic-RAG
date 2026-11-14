"""StateGraph 组装：把节点与边连成图，并给出无状态入口。

```
START → prepare → retrieve → assess ─┬─ 够 ──────────────→ generate → END
                                     ├─ 不足·有文档 ──→ retrieve（扩覆盖 group_docs↑）
                                     ├─ 不足·无文档 ──→ rewrite ─┐
                                     └─ 不足·超限 ────→ generate  │（降级）
                                                      ↑          │
                                                      └──────────┘ 回到 retrieve
```

**两条补救边分工明确，不可互换**：`expand` 走「同一份候选多取几份文档」，
`rewrite` 走「换查询入口」。前者适用于「有文档但缺答案」（cov 口径实测 +24.48pp，
any 口径 +7.00pp），后者适用于「没有文档可用」。判据在 `assess` 里按失败形态二选一，
见 `nodes/assess.py` 与 `data/eval/reports/rewrite_ceiling.md`。

分工：节点实现在 `nodes/`，路由判断在 `edges.py`，出口投影在 `response.py`，
本文件只负责**连线与编译**。放这里的东西应该只有 `add_node` / `add_edge` /
`compile` 与入口函数——一旦出现业务判断，就说明它该去 `edges.py` 或 `nodes/`。

边界是双重的：业务级 `max_attempts`（节点判断）+ 框架级 `recursion_limit`
（LangGraph 兜底）。后者必须**始终松于**前者，见 `recursion_limit_for()`。

拓扑以代码为准：`python -m src.workflow.graph --graph` 打印 Mermaid 源码，
可直接贴进论文——手画的 ASCII 图会漂移，这个不会。
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from functools import lru_cache
from typing import Any, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.infra import settings as C
from src.workflow import nodes
from src.workflow.edges import follow_decision
from src.workflow.response import to_response, turn_trace
from src.workflow.state import GraphState

# 框架级下限。业务级上限调大时由 recursion_limit_for() 自动抬升，不会先于业务崩。
RECURSION_FLOOR = 25


def recursion_limit_for(max_attempts: int) -> int:
    """最坏步数 = 3N + 2（prepare + N×检索/判定 + (N−1)×改写 + generate，再留 1 步余量）。

    框架级兜底必须始终松于业务级上限，否则业务还没到顶就先被 LangChain 掐断，
    报出来的是「递归超限」而不是业务错误，归因会被误导。
    """
    return max(RECURSION_FLOOR, 3 * max_attempts + 2)


def build_graph(
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> CompiledStateGraph:
    """构造并编译图。

    `checkpointer` 决定会话状态存哪（`infra/checkpointer.py` 提供）。
    默认不挂：**评测与 CLI 必须无状态**——挂了之后 state 按 thread_id 累积，
    同一线程跑第二题会带上一题的 pack 与 trace（`trace` 是 `operator.add`），
    指标直接失真。服务层才注入，并为每个会话分配独立 thread_id。
    """
    g = StateGraph(GraphState)
    for name, fn in (
        ("prepare", nodes.prepare),
        ("retrieve", nodes.retrieve),
        ("assess", nodes.assess),
        ("rewrite", nodes.rewrite),
        ("generate", nodes.generate),
    ):
        g.add_node(name, fn)

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "retrieve")
    g.add_edge("retrieve", "assess")
    g.add_conditional_edges(
        "assess",
        follow_decision,
        {"generate": "generate", "rewrite": "rewrite", "expand": "retrieve"},
    )
    g.add_conditional_edges(
        "rewrite", follow_decision, {"retrieve": "retrieve", "generate": "generate"}
    )
    g.add_edge("generate", END)
    return g.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def _stateless() -> CompiledStateGraph:
    """无状态图只编译一次（实测 5.3 ms/次，450 题评测会白花 2.4 秒）。

    编译产物不持有可变状态，多线程 invoke 安全；挂了 checkpointer 的图**不能**
    这样缓存——checkpointer 是有状态的，必须由调用方持有。
    """
    return build_graph()


def _config(
    max_attempts: int,
    recursion_limit: int | None,
    channel_id: str | None = None,
    model: str | None = None,
    assess_mode: str | None = None,
) -> dict:
    """一次调用的运行时配置。业务级旋钮与 thread_id 同处 `configurable`。

    模型选择也放这里而不进 state：checkpointer 不该把某一次的渠道/模型
    固化进会话，下一轮调用可以换模型。`assess_mode` 同理——判据模式是调用级
    实验条件（同一会话里可能要在 heuristic / llm 之间切换做对照）。
    """
    return {
        "configurable": {
            "max_attempts": max_attempts,
            "channel_id": channel_id,
            "model": model,
            # 显式传空串/0 是配置错误，要暴露；不能用 `or` 静默换回默认
            "assess_mode": assess_mode if assess_mode is not None else C.ASSESS_MODE,
        },
        "recursion_limit": (
            recursion_limit if recursion_limit is not None else recursion_limit_for(max_attempts)
        ),
    }


def run(
    question: str,
    *,
    max_attempts: int = 2,
    recursion_limit: int | None = None,
    channel_id: str | None = None,
    model: str | None = None,
    assess_mode: str | None = None,
) -> dict:
    """跑一次问答，返回终态（含 answer / status / trace / errors / meta）。

    无状态：不挂 checkpointer，编译结果复用。需要多轮会话时不要用这个函数，
    自己 `build_graph(checkpointer=...)` 并传 `configurable.thread_id`。
    `channel_id + model` 省略时用默认模型配置；本轮 rewrite / assess / generate 共用。
    `assess_mode` 省略时取 `settings.ASSESS_MODE`。
    """
    return _stateless().invoke(
        {"question": question},
        config=_config(max_attempts, recursion_limit, channel_id, model, assess_mode),
    )


def stream(
    question: str,
    *,
    max_attempts: int = 2,
    recursion_limit: int | None = None,
    graph: CompiledStateGraph | None = None,
    thread_id: str | None = None,
    channel_id: str | None = None,
    model: str | None = None,
    assess_mode: str | None = None,
) -> Iterator[tuple[str, str | dict[str, Any]]]:
    """流式跑一次问答，逐条 yield `(kind, payload)`。

    - `("token", str)`：`generate` 节点的增量文本，收到就往前端推；
    - `("done", dict)`：终态 state，交给 `response.to_response()` 投影。

    **节点过滤收在这里**：走改写路径时 `rewrite` 节点也会吐 token（它调模型），
    直接全量转发会让前端先看到改写后的查询词。调用方不需要知道有哪些节点。

    `graph` / `thread_id` 给服务层用：传入 `build_graph(build_checkpointer())`
    与会话 id 即可流式跑多轮；CLI 与评测不传，走无状态图。
    `channel_id + model` 与 `run()` 相同，只对本次调用生效，不随会话保留。

    **异常会直接冒泡，不产出 `done`**：节点里的配置错误（如 `max_attempts=0`）
    是程序错误，静默收尾只会让问题更晚暴露。服务层要 try/except 并转成错误帧。
    """
    if thread_id and graph is None:
        raise ValueError(
            "传了 thread_id 但没有 graph：无状态图不挂 checkpointer，会话记忆会被静默丢弃。"
            "多轮流式请传 build_graph(build_checkpointer())"
        )
    cfg = _config(max_attempts, recursion_limit, channel_id, model, assess_mode)
    if thread_id:
        cfg["configurable"]["thread_id"] = thread_id

    final: dict = {}
    for mode, data in (graph or _stateless()).stream(
        {"question": question},
        config=cfg,
        stream_mode=["messages", "values"],
    ):
        if mode == "messages":
            chunk, meta = data
            if meta.get("langgraph_node") == "generate" and chunk.content:
                yield "token", chunk.content
        else:
            final = data
    yield "done", final


def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑一遍图并打印答案与执行路径，或只打印 Mermaid 拓扑。"""
    import argparse

    ap = argparse.ArgumentParser(description="跑一遍图（闸门 2：不经服务、不经前端）")
    ap.add_argument("question", nargs="?", help="用户问题；用 --graph 时可省略")
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--channel-id", default=None, help="模型渠道 ID（如 aliyun）；省略用默认配置")
    ap.add_argument("--model", default=None, help="白名单内的 API 模型名，与 --channel-id 同传")
    ap.add_argument(
        "--assess-mode",
        default=None,
        choices=("heuristic", "llm"),
        help="判据模式：heuristic 不调模型；llm 走 ISSUP 式评判（每题多一次调用）",
    )
    ap.add_argument("--stream", action="store_true", help="流式输出（SSE 走同一条链路）")
    ap.add_argument("--graph", action="store_true", help="打印 Mermaid 拓扑后退出")
    args = ap.parse_args(argv)

    if args.graph:
        print(build_graph().get_graph().draw_mermaid())
        return 0
    if not args.question:
        ap.error("需要提供问题，或加 --graph 只看拓扑")

    if args.stream:
        return _stream_cli(
            args.question, args.max_attempts, args.channel_id, args.model, args.assess_mode
        )

    out = run(
        args.question,
        max_attempts=args.max_attempts,
        channel_id=args.channel_id,
        model=args.model,
        assess_mode=args.assess_mode,
    )
    r = to_response(out)
    print(f"状态：{r['status']}   检索 {out.get('attempts')} 次")
    print(f"来源：{'、'.join(r['sources']) or '无'}")
    if r["errors"]:
        detail = "；".join(f"{e['node']}:{e['type']}" for e in r["errors"])
        print(f"错误：{detail}")
    print()
    print(r["answer"] or "（无答案）")
    print()
    print("执行路径：")
    for i, e in enumerate(turn_trace(out), 1):
        print(f"  {i}. {e['node']:<9}{e['action']:<9}{e['elapsed_ms']:>7.1f}ms  {e['reason']}")
    return 0


def _stream_cli(
    question: str,
    max_attempts: int,
    channel_id: str | None,
    model: str | None,
    assess_mode: str | None = None,
) -> int:
    """流式打印：先逐 token 输出答案，收尾再补来源与执行路径。

    和 SSE 用的是同一个 `stream()`——差别只在"推到 stdout"还是"写进 SSE 帧"。
    """
    printed = False
    final: dict[str, Any] = {}
    for kind, payload in stream(
        question,
        max_attempts=max_attempts,
        channel_id=channel_id,
        model=model,
        assess_mode=assess_mode,
    ):
        if kind == "token":
            print(payload, end="", flush=True)
            printed = True
        else:
            final = cast("dict[str, Any]", payload)

    r = to_response(final)
    if not printed:
        # 空查询 / 检索故障 / 生成失败：没有 token 可流，直接给兜底文案
        print(r["answer"] or "（无答案）")
    print()
    print()
    print(f"状态：{r['status']}   检索 {final.get('attempts')} 次")
    print(f"来源：{'、'.join(r['sources']) or '无'}")
    if r["errors"]:
        detail = "；".join(f"{e['node']}:{e['type']}" for e in r["errors"])
        print(f"错误：{detail}")
    print("执行路径：")
    for i, e in enumerate(r["trace"], 1):
        print(f"  {i}. {e['node']:<9}{e['action']:<9}{e['elapsed_ms']:>7.1f}ms  {e['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
