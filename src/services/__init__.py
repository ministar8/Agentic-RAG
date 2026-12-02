"""用例层：聊天与会话的业务流程、占用、取消。

这里只谈业务规则（谁能读哪个会话、一轮什么时候算结束），不碰 HTTP 状态码，
也不写 SQL——前者在 `src.api`，后者在 `src.stores`。

**实际依赖面**：`stores`（读写）、`memory`（checkpoint 投影）、`agents`（只取类型与
`astream` / `to_response` 两个纯函数入口）、以及 `health.py` / `models.py` 这两处
「只读投影」摸到的 `infra` 与 `retrieval`。反向依赖（`stores` / `agents` 依赖本包）
由 `scripts/check_deps.py` 的规则 6 拦住。
"""

from __future__ import annotations
