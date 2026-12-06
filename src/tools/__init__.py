"""工具适配层：将检索能力封装为 LangChain 异步 `StructuredTool` 供编排图调用。

子模块：
- `contracts`: 路由/工具观测契约、调用预算与 `RunnableConfig.configurable` 注入结构；
- `agent_tools`: 检索工具 `rag_search`、跨次调用去重合并与证据渲染。
"""
