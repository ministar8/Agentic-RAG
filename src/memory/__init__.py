"""记忆层：会话状态的读投影。

这里只描述「记忆的语义」，存在哪由 `infra/checkpointer.py` 决定，换后端不影响
本层。当前实现只有 `sessions.py` 的只读投影；写入语义在 `agents/schemas.py` 的
`history` reducer 与 `agents/finalize_node.py` 的轮末快照（旧编排的同名实现已删除）。
"""
