"""模型驱动的 Agent 编排层：外层意图路由 + 内层 `create_agent` 工具循环。

是否检索及检索次数由模型在工具预算内自主决策，复用 `retrieval/` 检索链与 `prompts/`
结构化模板。本包仅依赖 `infra`、`retrieval`、`tools` 与 `prompts`，不反向依赖
`api / services / stores` 接入层。
"""

__all__: list[str] = []
