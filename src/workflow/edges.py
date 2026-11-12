"""条件边：**只翻译，不判断**。

路由函数读 `state["decision"]` 直接返回，里面没有任何 if。决定由节点做：

| 谁写 decision | 何时 | 值 |
|---|---|---|
| `assess` | 证据足够 | `generate` |
| `assess` | 不够且未超限 | `rewrite` |
| `assess` | 不够且已超限 | `generate`（降级） |
| `assess` | 空查询 / 检索故障 | `generate`（确定性兜底，不调模型） |
| `rewrite` | 改写成功 | `retrieve` |
| `rewrite` | 放弃（空结果 / 重复 / 模型失败） | `generate`（降级） |

这样分工的好处：三个决策点（是否重试 / 如何改写 / 何时放弃）全部落在节点里，
可以脱离图单测——喂一个 state，断言它写了什么 decision；路由函数退化成一行，
不可能与节点判断不一致；450 题跑完可以直接数「改写触发率」。

**空查询与检索故障也走 generate**：它对这两种情况不调模型，只返回兜底文案。
若直接跳 END，`answer` 会是空的，服务层还得再判一次状态才能拼响应。
"""

from __future__ import annotations

from src.workflow.state import GraphState


def follow_decision(state: GraphState) -> str:
    """按节点写下的 `decision` 走。缺省 `generate`——任何异常路径都要能收尾。"""
    return state.get("decision") or "generate"
