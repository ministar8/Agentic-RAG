"""HTTP 层：路由、请求/响应契约、状态码映射与错误信封。

依赖方向：`api → services → stores`。本包只 import services（外加 FastAPI 等传输框架），
不得直接 import stores / agents / infra；services/stores **不得**反过来 import 本包
（`grep "from src.api"` 应为空）。应用组装在 `src/main.py`（组合根），不在本包。

包内分工：
- `routes.py`   端点与状态码，只做接线
- `deps.py`     归属、UUID、请求体校验、会话占用（响应前执行，能变成 4xx）
- `sse.py`      服务事件 → SSE 帧，含流内错误码判定
- `contracts.py` 请求体与响应形状（业务 DTO 由 services 定义后在此转出）
- `errors.py`   领域异常 → 状态码 + 四键信封，中间件与四个 handler
"""

from __future__ import annotations
