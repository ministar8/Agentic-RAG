"""检索能力封装成 LangChain `@tool`：一个函数、一种结构（EvidencePack）。

**调用权归图**：由 `workflow/` 的 retrieve 节点显式 `invoke`，不用 `ToolNode`、
不让模型生成 `tool_calls`——否则检索次数不可控，指标无法复现。

工具内部**不做 retry、不做改写、不裁剪证据**：这些决策属于图。工具一旦自己
重试，图就无法归因「第几次检索有效」；一旦自己裁剪，证据包契约就被绕过了。

用 `@tool` 不是为了现在让模型自主调用，而是为了能力契约统一：将来若要换成
模型调用或 `ToolNode`，工具本身不用改。
"""

from __future__ import annotations

from langchain_core.tools import tool

from src.retrieval.pipeline import retrieve


@tool("rag_search")
def rag_search(query: str) -> dict:
    """在制度知识库中检索证据块，返回 EvidencePack。

    返回包含 evidence / sources / query_status / stats 四部分。
    top_k、分档与降权系数**在检索链内定稿**（`pipeline.retrieve()` 的默认值），
    图不干预、也不暴露给调用方——它们一改就改变 450 题指标，属实验条件而非运行时旋钮。
    图掌握的是**是否调用、何时调用、调用几次**（由 assess 的 decision 决定）。
    """
    return retrieve(query)
