"""HTTP 层：路由、请求/响应契约、状态码映射与错误信封。

依赖方向为 `api → services → stores`：本包只依赖 `src.services` 与 FastAPI，
应用组装在组合根 `src.main` 完成。

模块分工：
- `routes.py`: 端点定义、状态码与服务接线
- `deps.py`: 调用方归属、UUID、请求体校验与响应前会话占用
- `sse.py`: 服务事件到 SSE 帧的映射与流内错误脱敏
- `contracts.py`: HTTP 请求体与响应契约（业务 DTO 从 `src.services.dto` 转出）
- `errors.py`: 领域异常到状态码与四键信封的翻译、中间件与全局 handler
"""

from __future__ import annotations
