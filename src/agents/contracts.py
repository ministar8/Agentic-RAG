"""Agent 状态与响应的共享数据契约；运行时仍是普通字典。"""

from typing import Literal, Protocol, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel

from src.retrieval.contracts import TimeMode
from src.tools.contracts import ToolConfigurable


class ChatModelFactory(Protocol):
    """按渠道与模型名构造聊天模型的依赖端口。"""

    def __call__(self, channel_id: str | None, model: str | None) -> BaseChatModel:
        """构造当前请求使用的聊天模型。"""
        ...


class AgentConfigurable(ToolConfigurable, total=False):
    """Agent 运行配置；checkpoint 与工具只消费各自需要的子集。"""

    thread_id: str
    channel_id: str


class ResponseQueryClues(TypedDict, total=False):
    """响应中的查询线索；旧响应可能只包含部分线索。"""

    account_type: str | None
    region: str | None
    time_mode: TimeMode
    date_hint: str | None


class ResponseQuery(TypedDict, total=False):
    """随答案返回的查询与过滤痕迹；空响应允许缺省。"""

    raw: str
    normalized: str
    clues: ResponseQueryClues
    filters_applied: dict[str, str]
    sub_queries: list[str]
    group_docs: int


class AgentMeta(TypedDict, total=False):
    """模型、渠道、路由与提示词溯源；空响应允许缺省。"""

    route: str
    route_source: Literal["rule", "model", "fallback"]
    model: str
    channel_id: str
    retrieval_tier: int
    prompt_sha: str
    started_at: str


class HistoryItem(TypedDict, total=False):
    """侧栏历史快照；旧 checkpoint 可能缺少 turn 等字段。"""

    turn: int
    question: str
    answer: str
    sources: list[str]


class ResponseError(TypedDict):
    """一次问答中的终态错误明细。"""

    turn: int
    node: str
    type: str
