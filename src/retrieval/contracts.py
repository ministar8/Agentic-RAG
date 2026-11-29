"""检索链的静态数据契约；运行时仍是普通字典。"""

# NotRequired 的运行时键集依赖真实注解，不能延迟求值。
from typing import Literal, NotRequired, TypedDict

RetrievalRoute = Literal["semantic", "keyword", "grouped"]
RecallRoute = Literal["semantic", "keyword"]
QueryStatus = Literal["ok", "empty_query"]
TimeMode = Literal["current", "historical", "version_conflict"]


class QueryClues(TypedDict):
    """从原始查询中抽取的账户、地域与时间线索。"""

    account_type: str | None
    region: str | None
    time_mode: TimeMode
    date_hint: str | None


class NormalizedQuery(TypedDict):
    """检索策略消费的归一化查询。"""

    raw: str
    normalized: str
    expanded_terms: list[str]
    clues: QueryClues
    filters: dict[str, str]


class ChunkRow(TypedDict):
    """向量库 payload 中检索链实际消费的块字段。"""

    chunk_id: str
    doc_id: str
    doc_title: str
    version: str
    status: str
    section: str
    page_start: int
    text: str
    dup_group: str
    point_id: NotRequired[int]


class ScoredCandidate(TypedDict):
    """参与排序的候选最小字段。"""

    chunk_id: str
    score: float


class DocCandidate(ScoredCandidate):
    """带文档归属的候选。"""

    doc_id: str


class Candidate(DocCandidate):
    """带名次的单路召回候选。"""

    rank: int


class RoutedCandidate(Candidate):
    """单路召回候选。"""

    route: RecallRoute


class FusedCandidate(DocCandidate):
    """多路融合后的候选；名次在阶段快照中重新编号。"""

    hit_by: list[RetrievalRoute]


class EvidenceSeed(ScoredCandidate):
    """文档分组展开时待投影的候选。"""

    hit_by: list[RetrievalRoute]


class BM25Hit(TypedDict):
    """BM25 返回的一条命中。"""

    chunk_id: str
    score: float
    rank: int


class TraceItem(Candidate):
    """检索阶段快照中的一条候选。"""


class RetrievalTrace(TypedDict):
    """各检索阶段的确定性快照。"""

    recall_semantic: list[TraceItem]
    recall_keyword: list[TraceItem]
    fusion: list[TraceItem]
    rerank: list[TraceItem]
    pack: list[str]
    top5: list[str]


class EvidenceItem(TypedDict):
    """对外证据包中的一条编号证据。"""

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


class EvidenceQuery(TypedDict):
    """证据包中随答案返回的查询与过滤痕迹。"""

    raw: str
    normalized: str
    clues: QueryClues
    filters_applied: dict[str, str]
    sub_queries: NotRequired[list[str]]
    group_docs: NotRequired[int]


class EvidenceStats(TypedDict):
    """证据包统计；分组字段仅在文档分组路径出现。"""

    tier: int
    n_candidates: int
    n_evidence: int
    top_score: float | None
    elapsed_ms: float
    grouped_docs: NotRequired[list[str]]
    docs_with_floor: NotRequired[int]
    pack_tokens: NotRequired[int]
    budget_tokens: NotRequired[int]
    per_doc_cap: NotRequired[int]


class EvidencePack(TypedDict):
    """检索链对编排层与评测脚本的唯一出口契约。"""

    query: EvidenceQuery
    query_status: QueryStatus
    evidence: list[EvidenceItem]
    sources: list[str]
    stats: EvidenceStats
    trace: NotRequired[RetrievalTrace]


class WarmupResult(TypedDict):
    """语料预热结果。"""

    n_chunks: int
    elapsed_ms: float
