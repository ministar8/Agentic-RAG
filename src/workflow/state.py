"""图的状态与运行时上下文：节点之间**唯一**的数据契约。

设计原则：字段按"谁写、怎么写、谁能读"定义，不按业务概念堆。三条硬规则：

1. **写入者按阶段划分，同一阶段内不重叠**：`prepare` 初始化本轮字段，
   `retrieve`/`assess`/`rewrite` 在循环里推进，`generate` 写终态。跨阶段的
   多写入者是刻意的，共 6 个，见下表——除此之外任何字段被两个节点写，都说明
   职责没划清。

   | 字段 | 写入者 | 为什么可以有多个 |
   |---|---|---|
   | `query` / `tried` | prepare、rewrite | prepare 置首轮，rewrite 每轮替换 |
   | `attempts` | prepare、retrieve | prepare 归零，retrieve 自增 |
   | `decision` | assess、rewrite | "当前做决定的那个节点"写 |
   | `group_docs` | prepare、assess | prepare 置 None（产品默认），assess 扩覆盖时抬升 |
   | `trace` / `errors` | 全部 / 三个 | append reducer，只增不减 |
2. **历史类字段用 append，状态类字段用覆盖**。append 表达"只增不减的记录"
   （`trace` / `errors` / `history` 的窗口），覆盖表达"当前值"（`tried` /
   `attempts` / `pack` 都是本轮的）。判据是**跨轮是否该保留**：`tried` 不该，
   它跨轮保留会误拒有效查询。
3. **派生值不进 state**。`sources` / `evidence` 都是 `pack` 的投影，出口处
   现取；state 里存副本必然与 `pack` 分叉。

不变量（设计约束，靠节点实现保证）。**测试覆盖现状**：第 7 条（history 窗口）由
`test_state.py` 覆盖、第 1/6 条的三出口行为由 `test_generate.py` 与 `test_service.py`
间接覆盖；第 2–5 条**尚未写成断言**，改这些节点时要自行验证：

1. 终态 `answer` 非空——所有路径都经 `generate`，空查询与检索故障走确定性兜底
2. `attempts ≤ configurable.max_attempts`，且等于**本轮**检索次数
3. `len(tried) ≤ attempts`，且 `attempts − len(tried)` 等于**同查询重检**（expand）次数；
   `tried` 本轮内无重复查询。（原不变量为 `len(tried) == attempts`，扩覆盖干预
   引入「不改查询、只扩大证据」的第二次检索后不再成立——两者是不同维度：
   `attempts` 数检索次数，`tried` 数不同查询数。）
4. `pack` 只保留最近一次，两轮证据不混用
5. `errors` 只增不减，成功不清理——"检索失败→改写→成功"是自纠正成功的证据
6. `status` 只在终态写一次；`decision` 终态后不再变
7. `history` 长度 ≤ `HISTORY_TURNS`，只由 `generate` 在轮末追加

**`max_attempts` 刻意不在 state 里**：state 会被 checkpointer 固化进会话，
而旋钮应该每次调用可变，所以走 `RunnableConfig` 的 `configurable`，由节点读 `config`。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

# 多轮上下文保留的轮数。太短不足以消解指代，太长会让 checkpoint 无谓增长。
HISTORY_TURNS = 3


def keep_recent_turns(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """`history` 的 reducer：按轮去重后只保留最近 `HISTORY_TURNS` 轮。

    不能直接用 `operator.add`：它无限追加，挂了 checkpointer 后每个 thread 的
    checkpoint 会随轮数线性增长，而多轮里真正有用的只有最近几轮。

    按 `turn` 去重（同轮重复写入时后写的覆盖），再按 turn 升序取尾部——
    窗口在 reducer 里生效，而不是读取时切片；否则 checkpoint 里存的仍是全量。

    没有整数 `turn` 的条目（旧数据、手工构造的 state）按原顺序追加在有效轮次
    之后，不参与去重。不能用 `h.get("turn", 0)` 兜底：缺键的条目会全挤进同
    一个 key 互相覆盖，`turn=None` 更会让 `sorted()` 直接抛 TypeError。
    """
    merged = list(left or []) + list(right or [])
    by_turn: dict[int, dict[str, Any]] = {}
    untagged: list[dict[str, Any]] = []
    for item in merged:
        turn = item.get("turn")
        if isinstance(turn, int):
            by_turn[turn] = item
        else:
            untagged.append(item)
    return ([by_turn[t] for t in sorted(by_turn)] + untagged)[-HISTORY_TURNS:]


class GraphState(TypedDict, total=False):
    """一次问答的全部状态。数组顺序即执行顺序，不另记 step 号。"""

    # ── 输入 ────────────────────────────────────────────────
    question: str  # 原始问题，全程不改写
    history: Annotated[list[dict], keep_recent_turns]
    # 每轮 {turn, question, answer, sources}，由 generate 轮末追加。
    # 这里的 sources 是**该轮引用的快照**（pack 会被下一轮覆盖，只有快照留得住），
    # 与出口从 pack 取的 sources 不同源、不同生命周期。

    # ── 检索循环 ────────────────────────────────────────────
    query: str  # 当前检索用查询，rewrite 会替换
    tried: list[str]  # **本轮**已试查询，prepare 每轮重置（覆盖语义）
    # 刻意不用 append：跨轮累积会误拒有效查询——检索与上下文无关，第 2 轮需要的
    # 查询可能正是第 1 轮试过的那个，append 语义会把它判成「重复改写」而直接降级。
    # 会话级的审计由 trace 承担（每条 rewrite/retrieve 都记了 query）。
    attempts: int  # 本轮已检索次数，prepare 归零、retrieve 自增
    pack: dict | None  # 最近一次证据包（唯一证据来源，含 evidence/sources/stats）

    # ── 判定 ────────────────────────────────────────────────
    verdict: dict | None  # assess 结论：{sufficient, reason, signals, judge, mode}
    # 所有分支（含 early return）字段集合必须一致：出口 to_response 原样透出，
    # 下游按 mode / judge 归因，少一个键就是 KeyError。
    decision: str  # assess/rewrite 写的路由信号：retrieve|rewrite|expand|generate
    group_docs: int | None
    # 证据展开的文档份数；None = 用检索链产品默认（`pipeline.GROUP_DOC_LIMIT`）。
    # 由 assess 在 decision="expand" 时抬升，retrieve 读取后透传给 rag_search。
    # 放在 state 而非 config：它随「本轮判过几次」演进，同一轮内必须保持，
    # 与 `max_attempts`（每次调用可变的外部旋钮）性质不同。

    # ── 输出 ────────────────────────────────────────────────
    status: str  # 终态：ok|degraded|citation_invalid
    #      |empty_query|retrieval_error|generate_error
    answer: str
    errors: Annotated[list[dict], operator.add]
    # 每条 {turn, node, attempt, type, message}。type 用异常类名——state 要能
    # 被 checkpointer 序列化，异常对象不一定能。

    # ── 观测 ────────────────────────────────────────────────
    trace: Annotated[list[dict], operator.add]
    # 每条 {turn, node, action, reason, elapsed_ms, detail}；顺序即执行顺序。
    turn: int  # 第几轮（prepare 自增），history 与 trace 靠它分轮
    meta: dict  # 本次运行的溯源：{model, retrieval_tier, prompt_sha, started_at}
