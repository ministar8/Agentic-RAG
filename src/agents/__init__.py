"""模型驱动的 Agent 编排层：意图路由 + `create_agent` 工具循环。

与已删除的旧五节点编排的根本差别：**要不要检索、检索几次，由模型决定**，不由节点判据决定。
检索链（`retrieval/`）与提示词（`prompts/`）完全复用，被替换的只有编排。

本包只依赖 `infra/llm`、`infra/settings`、`tools/agent_tools`、`prompts`、`retrieval`，
不反向依赖 `services/`。
"""

__all__: list[str] = []
