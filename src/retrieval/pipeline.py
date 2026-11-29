"""检索链门面：实现已按阶段拆到 corpus / recall / fuse / pack / chain。

保留本文件只为两件事：不打断既有 `from src.retrieval.pipeline import ...`
（evals、agents、tests 共 20 余处），以及 `python -m src.retrieval.pipeline`
仍能按原命令做单链验证。新代码请直接 import 对应模块。

默认组合入口由 `bootstrap.DEFAULT_CONTEXT` 持有；服务、CLI 与测试可创建独立
`RetrievalContext` 并传给 `arun_chain()` / `aretrieve()`。
"""

from __future__ import annotations

from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_query
from src.infra.reranker import arerank_scores
from src.retrieval.bootstrap import awarmup, build_retrieval_context, reset_caches
from src.retrieval.chain import (
    PRODUCT_TIER,
    TIER_FEATURES,
    _empty_pack,
    _finish,
    _merge_packs,
    _skeleton,
    _trace,
    aretrieve,
    arun_chain,
    main,
)
from src.retrieval.context import RetrievalContext
from src.retrieval.corpus import det_sort, est_tokens
from src.retrieval.decompose import merge_evidence, split_intents
from src.retrieval.fuse import (
    RERANK_BLEND_ALPHA,
    RERANK_POOL,
    RRF_K,
    _blend,
    _rerank_pool,
    arerank_stage,
    fuse,
)
from src.retrieval.normalize import has_content, normalize
from src.retrieval.pack import (
    DOWNWEIGHT_LAM,
    GROUP_DOC_LIMIT,
    PACK_BUDGET_BASE_DOCS,
    PACK_BUDGET_TOKENS,
    PER_DOC_CAP_TOKENS,
    _budget_for,
    _group_by_docs,
    _ordered_cids_for_doc,
    _select_top_k,
    downweight,
    pack,
)
from src.retrieval.recall import RECALL_K, _semantic_rows, arecall_semantic, recall_keyword

__all__ = [
    "DOWNWEIGHT_LAM",
    "GROUP_DOC_LIMIT",
    "PACK_BUDGET_BASE_DOCS",
    "PACK_BUDGET_TOKENS",
    "PER_DOC_CAP_TOKENS",
    "PRODUCT_TIER",
    "RECALL_K",
    "RetrievalContext",
    "RERANK_BLEND_ALPHA",
    "RERANK_POOL",
    "RRF_K",
    "TIER_FEATURES",
    "_blend",
    "_budget_for",
    "_empty_pack",
    "_finish",
    "_group_by_docs",
    "_merge_packs",
    "_ordered_cids_for_doc",
    "_rerank_pool",
    "_select_top_k",
    "_semantic_rows",
    "_skeleton",
    "_trace",
    "aembed_query",
    "arerank_scores",
    "arerank_stage",
    "arecall_semantic",
    "aretrieve",
    "arun_chain",
    "awarmup",
    "build_retrieval_context",
    "det_sort",
    "downweight",
    "est_tokens",
    "fuse",
    "has_content",
    "main",
    "merge_evidence",
    "normalize",
    "pack",
    "recall_keyword",
    "reset_caches",
    "split_intents",
    "vs",
]

if __name__ == "__main__":
    raise SystemExit(__import__("asyncio").run(main()))
