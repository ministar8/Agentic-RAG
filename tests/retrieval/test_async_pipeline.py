"""检索链的异步契约测试（同步链已删除，这里守住打包口径与并发行为）。

这些断言替代了原来的「同步/异步逐键同构」对比：同步实现不存在了，同构性不再是
可比对象，但**打包口径**仍是 450 题基线的分母，所以要用固定假语料把
档位开关、装包上限、空查询、多意图并发与缓存行为钉死。

全部用假语料 + 打桩 I/O，不连 Qdrant / TEI。
"""

from __future__ import annotations

import asyncio
import unittest
from contextlib import ExitStack
from unittest.mock import AsyncMock, patch

import numpy as np

from src.infra import vectorstore as vs
from src.infra.adapters import HttpEmbedder, HttpReranker, QdrantVectorStore
from src.retrieval import bootstrap as BOOT
from src.retrieval import chain as CH
from src.retrieval import corpus as PC
from src.retrieval import decompose
from src.retrieval.context import RetrievalContext
from src.retrieval.contracts import (
    BM25Hit,
    Candidate,
    EvidenceSeed,
    FusedCandidate,
    RoutedCandidate,
)

ROWS = [
    {
        "chunk_id": f"A{i:02d}#00{j}",
        "doc_id": f"A{i:02d}",
        "doc_title": f"规程{i}",
        "version": "V1.0",
        "status": "现行有效",
        "section": f"{j}、条款",
        "text": f"基本存款账户开立需要营业执照与身份证明（{i}-{j}）。" * 3,
        "page_start": i + j,
        "dup_group": "G1" if i == 1 else "",
        "is_template": False,
        "family": f"F{i}",
    }
    for i in range(1, 4)
    for j in (1, 2)
]

QUERY = "基本存款账户开立需要什么材料"
# 必须用「，另外」这类显式标记：split_intents 只认 [，；,;]+多意图词，
# 用「？」连接会被当成单意图——那样"多意图测试"测的其实是单意图路径。
MULTI_QUERY = "基本存款账户开立需要什么材料，另外专用存款账户的使用范围是什么"


async def _hits(*args, **kwargs):
    """假向量检索：确定性分数，与 ROWS 顺序一致。"""
    return [
        {"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "score": 1.0 - i * 0.05, "rank": i + 1}
        for i, r in enumerate(ROWS)
    ]


def _scores(texts):
    return [0.9 - i * 0.01 for i in range(len(texts))]


async def _aembed(query, **kwargs):
    return np.zeros(4, dtype=np.float32)


async def _arerank(query, texts):
    return _scores(texts)


async def _ahits(*args, **kwargs):
    return await _hits()


class FakeEmbedder:
    async def embed_query(self, text):
        return await _aembed(text)


class FakeVectorStore:
    def build_filter(self, **eq_fields):
        return None

    async def search(self, query_vec, *, exact, top_k, query_filter=None):
        return await _hits()

    async def scan(self):
        return ROWS


class FakeReranker:
    async def rerank(self, query, texts):
        return await _arerank(query, texts)


def _context(rows=ROWS):
    return RetrievalContext(
        store=PC.CorpusStore(rows),
        embedder=FakeEmbedder(),
        vectorstore=FakeVectorStore(),
        reranker=FakeReranker(),
    )


def _corpus(stack: ExitStack) -> None:
    """把默认入口指向独立的假语料上下文。"""
    stack.enter_context(patch.object(CH, "DEFAULT_CONTEXT", _context()))


def _io(stack: ExitStack) -> None:
    """异步 I/O 打桩：编码 / 检索 / 重排三段。"""
    _corpus(stack)


class PackShapeTests(unittest.IsolatedAsyncioTestCase):
    """档位开关与装包口径：这些字段就是 450 题指标的输入。"""

    async def _chain(self, query=QUERY, **kwargs) -> dict:
        with ExitStack() as stack:
            _io(stack)
            return await CH.arun_chain(query, **kwargs)

    async def test_tier1_is_semantic_only(self):
        pack = await self._chain(tier=1, measure=False)
        self.assertEqual(pack["query_status"], "ok")
        self.assertLessEqual(len(pack["evidence"]), 5)
        hits = {r for e in pack["evidence"] for r in e["hit_by"]}
        self.assertEqual(hits, {"semantic"}, "tier1 只开语义路")

    async def test_tier2_adds_keyword_route(self):
        pack = await self._chain(tier=2, measure=False)
        hits = {r for e in pack["evidence"] for r in e["hit_by"]}
        self.assertIn("keyword", hits, "关键词路命中应出现在 tier2 证据里")

    async def test_tier3_rerank_keeps_rank_order(self):
        pack = await self._chain(tier=3, measure=False)
        ranks = [e["rank"] for e in pack["evidence"]]
        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))

    async def test_tier4_downweight_keeps_pack_valid(self):
        pack = await self._chain(tier=4, measure=False, downweight_lam=0.7)
        self.assertTrue(pack["evidence"])
        self.assertLessEqual(len(pack["evidence"]), 5)

    async def test_measure_on_off(self):
        pack = await self._chain(tier=4, measure=True, downweight_lam=0.7)
        self.assertIn("trace", pack)
        self.assertTrue(
            {"recall_semantic", "recall_keyword", "fusion", "rerank", "top5"} <= set(pack["trace"]),
            f"trace 阶段快照缺段：{sorted(pack['trace'])}",
        )
        plain = await self._chain(tier=4, measure=False, downweight_lam=0.7)
        self.assertNotIn("trace", plain)

    async def test_empty_query_short_circuits(self):
        pack = await self._chain("请问一下", tier=4, measure=True)
        self.assertEqual(pack["query_status"], "empty_query")
        self.assertEqual(pack["evidence"], [])

    async def test_product_entry_returns_evidence(self):
        with ExitStack() as stack:
            _io(stack)
            pack = await CH.aretrieve(QUERY)
        self.assertTrue(pack["evidence"])

    async def test_group_docs_zero_is_flat_list(self):
        with ExitStack() as stack:
            _io(stack)
            pack = await CH.aretrieve(QUERY, group_docs=0)
        self.assertTrue(pack["evidence"])
        self.assertNotIn("groups", pack["evidence"][0])

    async def test_multi_intent_carries_sub_queries(self):
        # 守住前提：这个查询必须真的被切成两段，否则本测试退化成单意图
        self.assertEqual(len(decompose.split_intents(MULTI_QUERY)), 2)
        with ExitStack() as stack:
            _io(stack)
            pack = await CH.aretrieve(MULTI_QUERY)
        self.assertIn("sub_queries", pack["query"])


class CacheTests(unittest.IsolatedAsyncioTestCase):
    """缓存契约：共用同一份语料、失败不写半成品、命中后不再发 I/O。"""

    async def test_corpus_cache_not_duplicated(self):
        rows = list(ROWS)
        store = PC.CorpusStore(rows)
        with patch.object(vs, "ascan_points", side_effect=AssertionError("不该重复扫描")):
            await store.warmup()
            metadata = store.metadata()
            index = store.bm25_index()
            await store.warmup()
        self.assertIs(store.metadata(), metadata, "进程里只该有一份语料")
        self.assertIs(store.bm25_index(), index)

    async def test_cold_store_scans_once(self):
        scanner = FakeVectorStore()
        scanner.scan = AsyncMock(return_value=ROWS)
        store = PC.CorpusStore(scanner=scanner)
        await store.warmup()
        await store.warmup()
        self.assertEqual(scanner.scan.await_count, 1)
        self.assertEqual(set(store.metadata()), {r["chunk_id"] for r in ROWS})

    async def test_default_warmup_and_reset_use_default_context(self):
        context = _context()
        with patch.object(BOOT, "DEFAULT_CONTEXT", context):
            result = await BOOT.awarmup()
            self.assertEqual(result["n_chunks"], len(ROWS))
            BOOT.reset_caches()
        with self.assertRaises(RuntimeError):
            context.store.metadata()

    async def test_stores_are_isolated(self):
        left = PC.CorpusStore(ROWS[:1])
        right = PC.CorpusStore(ROWS[1:])
        self.assertEqual(set(left.metadata()), {ROWS[0]["chunk_id"]})
        self.assertEqual(set(right.metadata()), {r["chunk_id"] for r in ROWS[1:]})
        left.reset()
        self.assertTrue(right.metadata())

    async def test_explicit_context_overrides_default(self):
        context = _context()
        with patch.object(CH, "DEFAULT_CONTEXT", _context([])):
            pack = await CH.arun_chain(QUERY, tier=4, context=context)
        self.assertTrue(pack["evidence"])

    async def test_failed_embed_does_not_poison_cache(self):
        cache: dict = {}

        class BoomEmbedder:
            async def embed_query(self, text):
                raise RuntimeError("TEI down")

        base = _context()
        context = RetrievalContext(
            store=base.store,
            embedder=BoomEmbedder(),
            vectorstore=base.vectorstore,
            reranker=base.reranker,
        )
        with patch.object(CH, "DEFAULT_CONTEXT", context):
            with self.assertRaises(RuntimeError):
                await CH.arun_chain(QUERY, tier=4, cache=cache)
        self.assertNotIn("vec", cache, "失败的编码不得写进缓存")

    async def test_cache_hit_skips_io(self):
        cache: dict = {}
        context = _context()
        await CH.arun_chain(QUERY, tier=4, cache=cache, context=context)

        class NeverEmbedder:
            async def embed_query(self, text):
                raise AssertionError("命中缓存后不该再发 I/O")

        class NeverVectorStore(FakeVectorStore):
            async def search(self, *args, **kwargs):
                raise AssertionError("命中缓存后不该再发 I/O")

        class NeverReranker:
            async def rerank(self, query, texts):
                raise AssertionError("命中缓存后不该再发 I/O")

        cached = RetrievalContext(
            store=context.store,
            embedder=NeverEmbedder(),
            vectorstore=NeverVectorStore(),
            reranker=NeverReranker(),
        )
        again = await CH.arun_chain(QUERY, tier=4, cache=cache, context=cached)
        self.assertTrue(again["evidence"])


class RegressionTests(unittest.IsolatedAsyncioTestCase):
    """review 抓到的三个真 bug 的回归测试。"""

    async def test_empty_query_never_scans_corpus(self):
        """B1：空查询不碰 Qdrant——冷缓存也不扫描。"""
        base = _context()
        scan = AsyncMock(side_effect=AssertionError("空查询不该触发语料扫描"))
        base.vectorstore.scan = scan
        context = RetrievalContext(
            store=PC.CorpusStore(scanner=base.vectorstore),
            embedder=base.embedder,
            vectorstore=base.vectorstore,
            reranker=base.reranker,
        )
        with patch.object(CH, "DEFAULT_CONTEXT", context):
            pack = await CH.arun_chain("请问一下", tier=4)
        self.assertEqual(pack["query_status"], "empty_query")
        scan.assert_not_awaited()

    async def test_multi_intent_failure_cancels_siblings(self):
        """B2：一个子查询失败必须取消兄弟任务，不留孤儿打下游。"""
        started = asyncio.Event()
        cancelled: list[bool] = []

        class SlowEmbedder:
            async def embed_query(self, text):
                if "材料" in text:
                    # 等兄弟真正跑起来再失败，确保测的是「取消运行中的任务」
                    await started.wait()
                    raise RuntimeError("TEI down")
                started.set()
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise
                return np.zeros(4, dtype=np.float32)

        base = _context()
        context = RetrievalContext(
            store=base.store,
            embedder=SlowEmbedder(),
            vectorstore=base.vectorstore,
            reranker=base.reranker,
        )
        with patch.object(CH, "DEFAULT_CONTEXT", context):
            with self.assertRaises(RuntimeError):
                await CH.aretrieve(MULTI_QUERY)
        self.assertEqual(cancelled, [True], "兄弟任务必须被取消")
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        self.assertFalse(pending, "失败后不得留下未完成的孤儿任务")

    async def test_concurrent_cold_start_closes_loser_client(self):
        """B3：两个协程同时冷启动，落败的客户端必须被关闭，不泄漏连接。"""
        VS = vs
        closed: list[int] = []
        made: list[object] = []

        class FakeClient:
            def __init__(self, **kwargs):
                self.n = len(made)
                made.append(self)

            async def get_collections(self):
                await asyncio.sleep(0)  # 强制交错，制造竞态
                return []

            async def close(self):
                closed.append(self.n)

        with ExitStack() as stack:
            stack.enter_context(patch.object(VS, "_ASYNC_CLIENT", None))
            stack.enter_context(patch.object(VS, "_ASYNC_CLIENT_LOOP", None))
            stack.enter_context(patch.object(VS, "AsyncQdrantClient", FakeClient))
            a, b = await asyncio.gather(VS.get_async_client(), VS.get_async_client())
        self.assertIs(a, b, "两个协程必须拿到同一个客户端")
        self.assertEqual(len(made), 2)
        self.assertEqual(len(closed), 1, "落败者必须被关闭")


class CompositionTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_context_wires_infrastructure_adapters(self):
        context = BOOT.build_retrieval_context()
        self.assertIsInstance(context.embedder, HttpEmbedder)
        self.assertIsInstance(context.vectorstore, QdrantVectorStore)
        self.assertIsInstance(context.reranker, HttpReranker)
        scan = AsyncMock(return_value=ROWS)
        with patch.object(context.vectorstore, "scan", scan):
            await context.store.warmup()
        scan.assert_awaited_once()


class CandidateContractTests(unittest.TestCase):
    def test_bm25_hit_shape_is_frozen(self):
        self.assertEqual(set(BM25Hit.__required_keys__), {"chunk_id", "score", "rank"})

    def test_candidate_shapes_match_runtime_stages(self):
        base = {"chunk_id", "score", "doc_id", "rank"}
        self.assertEqual(set(Candidate.__required_keys__), base)
        self.assertEqual(set(RoutedCandidate.__required_keys__), base | {"route"})
        self.assertEqual(
            set(FusedCandidate.__required_keys__),
            {"chunk_id", "score", "doc_id", "hit_by"},
        )
        self.assertEqual(set(EvidenceSeed.__required_keys__), {"chunk_id", "score", "hit_by"})


class GuardTests(unittest.IsolatedAsyncioTestCase):
    """入参校验。"""

    async def test_bad_tier_rejected(self):
        with self.assertRaises(ValueError):
            await CH.arun_chain("q", tier=9)

    async def test_bad_top_k_rejected(self):
        with self.assertRaises(ValueError):
            await CH.arun_chain("q", top_k=0)


if __name__ == "__main__":
    unittest.main()
