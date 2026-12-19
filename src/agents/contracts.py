"""Agent 状态与对外响应的共享静态数据契约（运行时仍是普通字典）。

涵盖四类契约：
- 模型注入端口：`ChatModelFactory`
- 运行配置：`AgentConfigurable`
- 响应元数据与错误：`ResponseQueryClues` / `ResponseQuery` / `AgentMeta` / `ResponseError`
- 历史与证据读投影：`HistoryItem` / `HistoryEvidenceItem` / `HistoryTurnItem`
"""

# 刻意不启用 from __future__ import annotations：
# TypedDict.__required_keys__ / __optional_keys__ 依赖运行时求值注解。
from typing import Protocol, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel

from src.retrieval.contracts import RetrievalRoute, TimeMode
from src.tools.contracts import RouteAction, RouteSource, ToolConfigurable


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
    route_source: RouteSource
    model: str
    channel_id: str
    retrieval_tier: int
    prompt_sha: str
    started_at: str


class HistoryItem(TypedDict, total=False):
    """侧栏历史快照；旧 checkpoint 可能缺少 turn / route 等字段。"""

    turn: int
    route: RouteAction
    question: str
    answer: str
    sources: list[str]


class HistoryEvidenceItem(TypedDict, total=False):
    """历史消息读投影中的单条证据；允许旧 checkpoint 或测试夹具缺省部分字段。"""

    content: str
    chunk_id: str
    doc_id: str
    doc_title: str
    version: str
    status: str
    section: str
    page_start: int | None
    score: float
    rank: int
    hit_by: list[RetrievalRoute]


class HistoryTurnItem(HistoryItem, total=False):
    """历史消息分页读投影条目：在 `HistoryItem` 基础上按需附带该轮条款证据。"""

    evidence: list[HistoryEvidenceItem]


class ResponseError(TypedDict):
    """一次问答中的终态错误明细。"""

    turn: int
    node: str
    type: str


class StreamStatus(TypedDict, total=False):
    """流式过程进度事件载荷（经 LangGraph custom 流透传至 SSE `status` 帧）。"""

    stage: str
    label: str
    n_docs: int
    n_evidence: int
