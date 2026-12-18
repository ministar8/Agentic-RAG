"""工具适配层：将制度检索与结构化查询能力封装为 LangChain 异步 `StructuredTool` 供编排图调用。

子模块：
- `contracts`: 路由/工具观测契约、调用预算与 `RunnableConfig.configurable` 注入结构；
- `agent_tools`: 混合检索工具 `rag_search`、跨次调用去重合并与证据渲染；
- `policy_tools`: 结构化制度目录、原文精读与版本对比工具（`list_policy_catalog` /
  `get_policy_document` / `compare_policy_versions`）。
"""
