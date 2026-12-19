"""文档分组证据包契约测试；全离线，用假语料表与假证据包，不碰 Qdrant / TEI。"""

from __future__ import annotations

import unittest

from src.retrieval import pack as P
from src.retrieval.corpus import CorpusStore, est_tokens


def _meta() -> dict:
    out = {}
    spec = {"A01": 3, "A02": 2, "A03": 1, "A04": 2}
    for doc, n in spec.items():
        for i in range(1, n + 1):
            cid = f"{doc}#{i:03d}"
            out[cid] = {
                "chunk_id": cid,
                "doc_id": doc,
                "doc_title": f"{doc} 规程",
                "version": "V1.0",
                "status": "现行有效",
                "section": "一、目的与制度定位" if i == 1 else "四、申请材料",
                "page_start": i,
                "text": f"{doc} 第 {i} 块正文" + "材料" * 20,
            }
    return out


STORE = CorpusStore(list(_meta().values()))


def _group(pack: dict, limit: int, **kwargs) -> dict:
    return P._group_by_docs(pack, limit, store=STORE, **kwargs)


def _pack() -> dict:
    return {
        "query": {
            "raw": "需要什么材料",
            "normalized": "需要什么材料",
            "clues": {},
            "filters_applied": {"status": "现行有效"},
        },
        "query_status": "ok",
        "evidence": [
            {"chunk_id": "A01#001", "doc_id": "A01", "score": 0.9, "rank": 1},
            {"chunk_id": "A02#001", "doc_id": "A02", "score": 0.8, "rank": 2},
        ],
        "sources": ["A01", "A02"],
        "stats": {
            "tier": 4,
            "n_candidates": 20,
            "n_evidence": 2,
            "top_score": 0.9,
            "elapsed_ms": 1.0,
        },
    }


class GroupedEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = _meta()

    def test_disabled_returns_original_object(self):
        pack = _pack()
        out = _group(pack, 0)
        self.assertIs(out, pack)
        self.assertEqual(len(out["evidence"]), 2)
        self.assertNotIn("group_docs", out["query"])

    def test_expands_all_chunks_of_top_docs(self):
        out = _group(_pack(), 2)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#001", "A01#002", "A01#003", "A02#001", "A02#002"])
        self.assertEqual(out["sources"], ["A01", "A02"])
        self.assertEqual(out["query"]["group_docs"], 2)
        self.assertEqual(out["stats"]["grouped_docs"], ["A01", "A02"])
        self.assertEqual(out["stats"]["n_evidence"], 5)

    def test_evidence_fields_and_ranks(self):
        out = _group(_pack(), 2)
        for i, e in enumerate(out["evidence"], start=1):
            self.assertEqual(e["rank"], i)
            self.assertIn("page_start", e)
            self.assertIn("content", e)
            self.assertIn("hit_by", e)
        # 命中块（score>0）必须排在各自文档内的首位
        a01_ids = [e["chunk_id"] for e in out["evidence"] if e["doc_id"] == "A01"]
        a02_ids = [e["chunk_id"] for e in out["evidence"] if e["doc_id"] == "A02"]
        self.assertEqual(a01_ids[0], "A01#001")  # A01#001 是命中块
        self.assertEqual(a02_ids[0], "A02#001")  # A02#001 是命中块
        self.assertEqual(out["evidence"][0]["score"], 0.9)  # A01 命中块分数保留

    def test_budget_keeps_at_least_one_chunk(self):
        """预算够一个块时，至少保留一份文档的命中块。"""
        budget = est_tokens(self.meta["A01#001"]["text"])
        out = _group(_pack(), 2, budget=budget)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#001"])
        self.assertLessEqual(out["stats"]["pack_tokens"], budget)
        self.assertEqual(out["stats"]["budget_tokens"], budget)

    def test_budget_is_hard_even_for_first_chunk(self):
        """任何块都不得越过硬预算，包括每份文档的首块。"""
        out = _group(_pack(), 2, budget=1)
        self.assertEqual(out["evidence"], [])
        self.assertEqual(out["stats"]["pack_tokens"], 0)
        self.assertLessEqual(out["stats"]["pack_tokens"], 1)

    def test_floor_reserves_one_block_per_doc(self):
        """预算刚好两份首块时，贪心会漏第二份；保底策略必须两份都拿到。"""
        budget = 2 * est_tokens(self.meta["A01#001"]["text"])
        out = _group(_pack(), 2, budget=budget)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#001", "A02#001"])
        self.assertEqual(out["stats"]["docs_with_floor"], 2)

    def test_per_doc_cap_limits_one_doc(self):
        """单文档上限只够一个块时，每份文档最多一块。"""
        cap = est_tokens(self.meta["A01#001"]["text"])
        out = _group(_pack(), 2, per_doc_cap=cap)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#001", "A02#001"])
        self.assertEqual(out["stats"]["per_doc_cap"], cap)

    def test_budget_scales_with_doc_limit(self):
        """预算必须随份数放大，否则第 3、4 份文档只剩首块，扩覆盖自我抵消。"""
        self.assertEqual(P._budget_for(P.PACK_BUDGET_BASE_DOCS), P.PACK_BUDGET_TOKENS)
        self.assertEqual(P._budget_for(4), P.PACK_BUDGET_TOKENS * 2)
        self.assertGreaterEqual(P._budget_for(1), P.PACK_BUDGET_TOKENS, "缩小份数不该压预算")

    def test_expanded_limit_packs_more_than_default(self):
        """同一份假语料下，M=4 的证据条数必须多于 M=2——这是扩覆盖生效的直接证据。"""
        pack = _pack()
        pack["evidence"] += [
            {"chunk_id": "A03#001", "doc_id": "A03", "score": 0.7, "rank": 3},
            {"chunk_id": "A04#001", "doc_id": "A04", "score": 0.6, "rank": 4},
        ]
        two = _group(pack, 2)
        four = _group(pack, 4)
        self.assertGreater(len(four["evidence"]), len(two["evidence"]))
        self.assertEqual(four["stats"]["grouped_docs"], ["A01", "A02", "A03", "A04"])

    def test_empty_query_untouched(self):
        pack = _pack()
        pack["query_status"] = "empty_query"
        pack["evidence"] = []
        out = _group(pack, 2)
        self.assertIs(out, pack)

    def test_supplement_notification_inserts_referenced_primary_doc(self):
        meta = self.meta
        meta["A22#001"] = {
            "chunk_id": "A22#001",
            "doc_id": "A22",
            "doc_title": "成都工程款专用账户补充通知",
            "version": "V1.0",
            "status": "现行有效",
            "section": "一、适用范围",
            "page_start": 1,
            "text": "本通知只补充A02，不替代A02。回答时必须合并A02基础要求。",
        }
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["evidence"] = [
            {"chunk_id": "A22#001", "doc_id": "A22", "score": 0.9, "rank": 1},
            {"chunk_id": "A03#001", "doc_id": "A03", "score": 0.8, "rank": 2},
            {"chunk_id": "A04#001", "doc_id": "A04", "score": 0.7, "rank": 3},
        ]
        out = P._group_by_docs(pack, 3, store=store)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(out["stats"]["grouped_docs"], ["A22", "A02", "A03", "A04"])
        self.assertEqual(out["query"]["group_docs"], 3)
        self.assertIn("A02#002", ids)
        self.assertIn("A02", out["sources"])
        self.assertTrue(
            all(e["hit_by"] == ["grouped"] for e in out["evidence"] if e["doc_id"] == "A02")
        )

    def test_supplement_notification_hit_on_non_first_chunk_still_inserts_primary(self):
        """补充通知命中非首块细则时，仍应从首块声明补入关联主规程。"""
        meta = self.meta
        meta["A22#001"] = {
            "chunk_id": "A22#001",
            "doc_id": "A22",
            "doc_title": "成都工程款专用账户补充通知",
            "version": "V1.0",
            "status": "现行有效",
            "section": "一、适用范围",
            "page_start": 1,
            "text": "本通知只补充A02，不替代A02。回答时必须合并A02基础要求。",
        }
        meta["A22#002"] = {
            "chunk_id": "A22#002",
            "doc_id": "A22",
            "doc_title": "成都工程款专用账户补充通知",
            "version": "V1.0",
            "status": "现行有效",
            "section": "二、补充材料",
            "page_start": 2,
            "text": "经办网点须额外核验施工许可证原件与项目备案回执。",
        }
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["evidence"] = [
            {
                "chunk_id": "A22#002",
                "doc_id": "A22",
                "score": 0.9,
                "rank": 1,
                "hit_by": ["semantic"],
            },
            {
                "chunk_id": "A03#001",
                "doc_id": "A03",
                "score": 0.8,
                "rank": 2,
                "hit_by": ["semantic"],
            },
        ]
        out = P._group_by_docs(pack, 2, store=store)
        self.assertEqual(out["stats"]["grouped_docs"], ["A22", "A02", "A03"])
        self.assertIn("A02", out["sources"])

    def test_ordinary_doc_reference_does_not_expand_primary(self):
        meta = self.meta
        meta["A03#001"]["text"] = "办理时应同时核对A02规程。"
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["evidence"] = [
            {"chunk_id": "A03#001", "doc_id": "A03", "score": 0.9, "rank": 1},
            {"chunk_id": "A04#001", "doc_id": "A04", "score": 0.8, "rank": 2},
        ]
        out = P._group_by_docs(pack, 2, store=store)
        self.assertEqual(out["stats"]["grouped_docs"], ["A03", "A04"])
        self.assertNotIn("A02", out["sources"])

    def test_limit_larger_than_candidates_is_safe(self):
        out = _group(_pack(), 9)
        self.assertEqual(out["stats"]["grouped_docs"], ["A01", "A02"])

    def test_family_siblings_respect_status_filter_on_current_query(self):
        """现行有效过滤下，命中版本族仅补现行兄弟，绝不混入已废止旧版本。"""
        meta = self.meta
        for doc_id, status, version in (
            ("A33", "现行有效", "V2.0"),
            ("A34", "现行有效", "V1.2"),
            ("A35", "已废止", "V1.0"),
        ):
            meta[f"{doc_id}#001"] = {
                "chunk_id": f"{doc_id}#001",
                "doc_id": doc_id,
                "doc_title": f"{doc_id} 预售资金监管规程",
                "version": version,
                "status": status,
                "family": "房地产预售资金监管",
                "section": "一、目的与制度定位",
                "page_start": 1,
                "text": f"{doc_id} 正文" + "条款" * 15,
            }
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["query"]["filters_applied"] = {"status": "现行有效"}
        pack["evidence"] = [
            {"chunk_id": "A33#001", "doc_id": "A33", "score": 0.9, "rank": 1},
            {"chunk_id": "A01#001", "doc_id": "A01", "score": 0.8, "rank": 2},
        ]
        out = P._group_by_docs(pack, 2, store=store)
        self.assertEqual(out["stats"]["grouped_docs"], ["A33", "A34", "A01"])
        self.assertIn("A34", out["sources"])
        self.assertNotIn("A35", out["sources"])
        self.assertTrue(
            all(e["hit_by"] == ["grouped"] for e in out["evidence"] if e["doc_id"] == "A34")
        )

    def test_family_siblings_include_obsolete_when_unfiltered_and_can_disable(self):
        """未施加 status 过滤（历史/版本冲突）时补齐同族全部版本；expand_family=False 可关闭。"""
        meta = self.meta
        for doc_id, status, version in (
            ("A33", "现行有效", "V2.0"),
            ("A34", "现行有效", "V1.2"),
            ("A35", "已废止", "V1.0"),
        ):
            meta[f"{doc_id}#001"] = {
                "chunk_id": f"{doc_id}#001",
                "doc_id": doc_id,
                "doc_title": f"{doc_id} 预售资金监管规程",
                "version": version,
                "status": status,
                "family": "房地产预售资金监管",
                "section": "一、目的与制度定位",
                "page_start": 1,
                "text": f"{doc_id} 正文" + "条款" * 15,
            }
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["query"]["filters_applied"] = {}
        pack["evidence"] = [
            {"chunk_id": "A33#001", "doc_id": "A33", "score": 0.9, "rank": 1},
            {"chunk_id": "A01#001", "doc_id": "A01", "score": 0.8, "rank": 2},
        ]
        expanded = P._group_by_docs(pack, 2, store=store)
        self.assertEqual(expanded["stats"]["grouped_docs"], ["A33", "A34", "A35", "A01"])
        self.assertIn("A35", expanded["sources"])

        disabled = P._group_by_docs(pack, 2, expand_family=False, store=store)
        self.assertEqual(disabled["stats"]["grouped_docs"], ["A33", "A01"])
        self.assertNotIn("A34", disabled["sources"])
        self.assertNotIn("A35", disabled["sources"])

    def test_version_meta_notice_appended_on_conflict_and_historical(self):
        """version_conflict / historical 查询在末尾补入现行版本管理通告，忽略已废止通告。"""
        meta = self.meta
        meta["A21#001"] = {
            "chunk_id": "A21#001",
            "doc_id": "A21",
            "doc_title": "全国对公账户版本与补充规则管理通告",
            "version": "V1.0",
            "status": "现行有效",
            "section": "一、通告目的",
            "page_start": 1,
            "text": "本通告是规则管理说明，必须与具体账户操作规程合并阅读。",
        }
        meta["A99#001"] = {
            "chunk_id": "A99#001",
            "doc_id": "A99",
            "doc_title": "旧版对公账户版本管理通告",
            "version": "V0.9",
            "status": "已废止",
            "section": "一、说明",
            "page_start": 1,
            "text": "已废止通告不应补入。",
        }
        store = CorpusStore(list(meta.values()))
        for tm in ("version_conflict", "historical"):
            pack = _pack()
            pack["query"]["clues"] = {"time_mode": tm}
            pack["query"]["filters_applied"] = {}
            out = P._group_by_docs(pack, 2, store=store)
            self.assertEqual(out["stats"]["grouped_docs"], ["A01", "A02", "A21"])
            self.assertIn("A21", out["sources"])
            self.assertNotIn("A99", out["sources"])
            self.assertTrue(
                all(e["hit_by"] == ["grouped"] for e in out["evidence"] if e["doc_id"] == "A21")
            )

        disabled = _pack()
        disabled["query"]["clues"] = {"time_mode": "version_conflict"}
        disabled["query"]["filters_applied"] = {}
        out_off = P._group_by_docs(disabled, 2, expand_version_meta=False, store=store)
        self.assertEqual(out_off["stats"]["grouped_docs"], ["A01", "A02"])
        self.assertNotIn("A21", out_off["sources"])

    def test_version_meta_notice_not_triggered_on_current_query(self):
        """现行查询（time_mode=current）不自动补入全局版本管理通告。"""
        meta = self.meta
        meta["A21#001"] = {
            "chunk_id": "A21#001",
            "doc_id": "A21",
            "doc_title": "全国对公账户版本与补充规则管理通告",
            "version": "V1.0",
            "status": "现行有效",
            "section": "一、通告目的",
            "page_start": 1,
            "text": "本通告是规则管理说明。",
        }
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["query"]["clues"] = {"time_mode": "current"}
        pack["query"]["filters_applied"] = {"status": "现行有效"}
        out = P._group_by_docs(pack, 2, store=store)
        self.assertEqual(out["stats"]["grouped_docs"], ["A01", "A02"])
        self.assertNotIn("A21", out["sources"])

    def test_include_other_chunks_false_keeps_hits_and_adjacent_and_records_other_docs(self):
        """Agent 瘦身模式：仅展开命中块与相邻块，并把未展开的候选文档写入 other_candidate_docs。"""
        meta = dict(self.meta)
        for i in range(1, 6):
            meta[f"A01#00{i}"] = {
                "chunk_id": f"A01#00{i}",
                "doc_id": "A01",
                "doc_title": "规程甲",
                "version": "V1.0",
                "status": "现行有效",
                "section": f"第{i}节",
                "page_start": i,
                "text": f"A01 第{i}节正文",
            }
        store = CorpusStore(list(meta.values()))
        pack = _pack()
        pack["evidence"] = [
            {
                "chunk_id": "A01#003",
                "doc_id": "A01",
                "doc_title": "规程甲",
                "version": "V1.0",
                "status": "现行有效",
                "section": "第3节",
                "page_start": 3,
                "content": "A01 第3节正文",
                "score": 0.9,
                "rank": 1,
                "hit_by": ["semantic"],
            },
            {
                "chunk_id": "A02#001",
                "doc_id": "A02",
                "doc_title": "规程乙",
                "version": "V1.0",
                "status": "现行有效",
                "section": "第1节",
                "page_start": 1,
                "content": "A02 第1节正文",
                "score": 0.8,
                "rank": 2,
                "hit_by": ["semantic"],
            },
        ]
        out = P._group_by_docs(pack, 1, include_other_chunks=False, store=store)
        cids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(set(cids), {"A01#002", "A01#003", "A01#004"})
        self.assertNotIn("A01#001", cids)
        self.assertNotIn("A01#005", cids)
        self.assertEqual(out["stats"]["other_candidate_docs"], ["A02《A02 规程》"])


class OrderedCidsTests(unittest.TestCase):
    """_ordered_cids_for_doc：块内排序规则的单元测试。"""

    def _all(self, doc: str, n: int) -> list[str]:
        return [f"{doc}#{i:03d}" for i in range(1, n + 1)]

    def test_no_hits_returns_original_order(self):
        """无命中块时退化为位置顺序，与改动前行为一致。"""
        all_cids = self._all("A01", 4)
        result = P._ordered_cids_for_doc(all_cids, set())
        self.assertEqual(result, all_cids)

    def test_hit_at_first_chunk_unchanged(self):
        """命中块就是 #001 时，顺序与改动前完全相同。"""
        all_cids = self._all("A01", 3)
        # #001 命中 → #001 先，#002 相邻，#003 其他（但 #002 也相邻 #001）
        result = P._ordered_cids_for_doc(all_cids, {"A01#001"})
        self.assertEqual(result[0], "A01#001")

    def test_hit_at_middle_chunk_comes_first(self):
        """命中块在文档中间时，它必须排到该文档块列表的第一位。"""
        all_cids = self._all("A01", 5)
        # 命中 #003
        result = P._ordered_cids_for_doc(all_cids, {"A01#003"})
        self.assertEqual(result[0], "A01#003")
        # 相邻块 #002 / #004 排在命中块之后
        self.assertIn("A01#002", result[1:3])
        self.assertIn("A01#004", result[1:3])
        # 其余块排最后
        for cid in ["A01#001", "A01#005"]:
            self.assertIn(cid, result[3:])

    def test_multiple_hits_all_come_before_adjacent(self):
        """多个命中块时，它们全部排在相邻块之前。"""
        all_cids = self._all("A02", 6)
        hits = {"A02#002", "A02#005"}
        result = P._ordered_cids_for_doc(all_cids, hits)
        hit_positions = [result.index(f"A02#00{i}") for i in [2, 5]]
        adj_positions = [result.index(f"A02#00{i}") for i in [1, 3, 4, 6]]
        self.assertTrue(all(h < a for h in hit_positions for a in adj_positions))

    def test_budget_respects_new_order(self):
        """预算只够一个块时，保留文档展开后的首个候选块（命中块）。"""
        meta = _meta()
        # 造一个命中块在 #002 的 pack（A01#002 score>0，A01#001 未命中）
        pack = {
            "query": {"raw": "q", "normalized": "q", "clues": {}, "filters_applied": {}},
            "query_status": "ok",
            "evidence": [
                {"chunk_id": "A01#002", "doc_id": "A01", "score": 0.9, "rank": 1},
            ],
            "sources": ["A01"],
            "stats": {
                "tier": 4,
                "n_candidates": 20,
                "n_evidence": 1,
                "top_score": 0.9,
                "elapsed_ms": 1.0,
            },
        }
        budget = est_tokens(meta["A01#002"]["text"])
        out = _group(pack, 1, budget=budget)
        ids = [e["chunk_id"] for e in out["evidence"]]
        # 命中块 #002 应排在第一位，预算只够一个块时只保留它
        self.assertEqual(ids[0], "A01#002", "命中块应排在文档展开的第一位")

    def test_zero_score_stage1_hit_still_comes_first(self):
        """即使 Stage 1 命中块 score==0.0，也不应被误判为未命中而丢失首位优先级。"""
        meta = _meta()
        pack = {
            "query": {"raw": "q", "normalized": "q", "clues": {}, "filters_applied": {}},
            "query_status": "ok",
            "evidence": [
                {
                    "chunk_id": "A01#003",
                    "doc_id": "A01",
                    "score": 0.0,
                    "rank": 1,
                    "hit_by": ["semantic"],
                },
            ],
            "sources": ["A01"],
            "stats": {
                "tier": 4,
                "n_candidates": 1,
                "n_evidence": 1,
                "top_score": 0.0,
                "elapsed_ms": 1.0,
            },
        }
        budget = est_tokens(meta["A01#003"]["text"])
        out = _group(pack, 1, budget=budget)
        ids = [e["chunk_id"] for e in out["evidence"]]
        self.assertEqual(ids, ["A01#003"])


class RouteVisibilityTests(unittest.TestCase):
    """分组展开不得抹掉 Stage 1 的召回路由。

    回归对象：早期实现把全部块的 `hit_by` 统一写成 `["grouped"]`，
    使 `assess._signals` 的 `semantic_hit` 恒为 0 → 产品链路每题都判「术语不匹配」
    并触发改写（触发率从 0% 翻成 100%）。这两个测试在旧实现下都会失败。
    """

    def _pack_with_routes(self) -> dict:
        pack = _pack()
        pack["evidence"][0]["hit_by"] = ["semantic", "keyword"]
        pack["evidence"][1]["hit_by"] = ["semantic"]
        return pack

    def test_stage1_hits_keep_route_expanded_marked(self):
        out = _group(self._pack_with_routes(), 2)
        routes = {e["chunk_id"]: e["hit_by"] for e in out["evidence"]}
        self.assertEqual(routes["A01#001"], ["semantic", "keyword"])
        self.assertEqual(routes["A02#001"], ["semantic"])
        self.assertEqual(routes["A01#002"], ["grouped"])
        self.assertEqual(routes["A02#002"], ["grouped"])

    def test_grouping_preserves_route_marks(self):
        """分组后必须保留 Stage 1 的召回路由标记（判据取信号依赖它）。"""
        out = _group(self._pack_with_routes(), 2)
        marked = [e for e in out["evidence"] if "semantic" in (e.get("hit_by") or [])]
        self.assertEqual(len(marked), 2)


if __name__ == "__main__":
    unittest.main()
