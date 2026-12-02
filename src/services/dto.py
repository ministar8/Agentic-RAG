"""用例层的数据形状：服务层返回、api 层原样序列化。

放在 services 而不是 api/contracts，是因为**它们由服务层构造**：让服务去 import api
只为拿一个 TypedDict，依赖方向就反了。api 侧 re-export 这些类型，前端对照的仍是同一份。

形状细节写在这里，序列化规则（字段顺序、`data` 槽、信封）留在 api/contracts。
"""

from __future__ import annotations

from typing import TypedDict

from src.agents.contracts import HistoryItem
from src.stores.sessions import SessionMetaResponse

__all__ = [
    "ModelChannelRow",
    "ModelsCatalog",
    "SessionDetailResponse",
    "SessionMessagesResponse",
    "SessionMetaResponse",
    "SessionRow",
]


class SessionRow(TypedDict):
    """会话列表中的一行：元数据 + 最后一句问题（侧栏副标题）。

    时间字段与 `SessionDetailResponse` 同口径：**没有就是 `None`，不编空字符串**。
    只有 checkpoint、没有元数据的老会话没有 `created_at`；`updated_at` 取元数据与
    checkpoint 投影的较大值，两侧都为空才 `None`（实际不会——投影一定带 ts）。

    `last_question` 可能为空串：会话从未对话过，或投影被扫描上界截断。
    """

    session_id: str
    title: str
    last_question: str
    created_at: str | None
    updated_at: str | None


class SessionDetailResponse(TypedDict):
    """单会话元数据；**不含消息**，消息走 `/messages` 分页接口。

    `turn_count` 给前端判断「要不要显示加载更早」：它不为 0 而页面条数更少，
    就说明还有更早的轮次。

    时间字段与 `SessionRow` 同一套口径：`created_at` 只在元数据表里有，老会话为 `None`；
    `updated_at` 取元数据与 checkpoint 投影的较大值，两侧都没有才 `None`——避免出现
    「列表里有更新时间、点进详情变 null」。
    """

    session_id: str
    title: str
    turn_count: int
    created_at: str | None
    updated_at: str | None


class SessionMessagesResponse(TypedDict):
    """一轮分页的会话消息；页内按 `turn` 升序，方便前端整页 prepend。

    **游标类型是「轮次编号」（`turn`，从 1 开始），不是偏移量、不是条数、不是 UUID。**
    请求侧 `before` 的约定：

    - 语义是「只取 `turn < before` 的轮次」，**严格小于**，所以相邻两页不重不漏；
    - 取值应原样来自上一页的 `next_cursor`，把它当**不透明游标**用：不要 ±1，
      也不要换算成「已加载多少条」——中途删过轮次时 `turn` 仍单调，偏移量会错位；
    - 首屏不传 `before`（取最新一页）；传一个早于第一轮的值得到空页（`messages=[]`）。

    返回结构：

    - `next_cursor` 是**本页最小 turn**，即下一页的 `before`；`has_more=false` 时为 `None`；
    - `turn_count` 是**全量**轮数，与 `messages` 长度无关——前端用它判断「还有没有更早的」，
      不能拿本页条数当总数；
    - `messages` 每项是 `HistoryItem`（`turn` / `question` / `answer` / `sources`）。
      它的字段是可选的：老 checkpoint 可能没有 `turn`，服务层按列表位置补一个序号，
      保证游标不会变成 `None`。
    """

    messages: list[HistoryItem]
    has_more: bool
    next_cursor: int | None
    turn_count: int


class ModelChannelRow(TypedDict):
    """一个可选的模型渠道：只有对外安全的字段，不含 base_url 与密钥。"""

    channel_id: str
    label: str
    models: list[str]


class ModelsCatalog(TypedDict):
    """可选模型目录 + 当前默认值。

    `is_stub` 单列而不是让前端去猜 `model is None`：stub 是「没接真模型」的显式状态，
    前端要据此提示「当前是演示模型」，这两种情况不该混成一个空值。
    """

    channels: list[ModelChannelRow]
    is_stub: bool
    default_model: str | None
