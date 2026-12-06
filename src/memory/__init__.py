"""记忆层：基于 checkpoint 的会话状态只读投影。

本层只定义会话读取视图，底层存储由 `src.infra.checkpointer` 决定；
状态写入由 `src.agents.schemas` 的 `history` / `turns` reducer 与
`src.agents.finalize_node` 负责。
"""
