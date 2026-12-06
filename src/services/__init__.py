"""用例层：聊天与会话业务编排、访问裁决、取消控制与启动自检。

本层只负责业务规则与用例编排，不依赖 HTTP 状态码（归 `src.api`），不直接写 SQL（归 `src.stores`）。
"""

from __future__ import annotations
