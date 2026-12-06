"""查询归一的回归测试：受保护词、空查询护栏、剥离顺序。

这些用例对应评审发现 C1（受保护标记只在剥离前算一次，导致领域词被剥光）。
纯规则、不联网、不需 Qdrant/TEI。
"""

from __future__ import annotations

import unittest

from src.retrieval.normalize import has_content, normalize


class ProtectedWordsTests(unittest.TestCase):
    """剥掉口语前缀后，文本可能变成受保护词开头，必须重新让位。"""

    def test_head_protected_after_filler_stripped(self):
        # 修复前：请问介绍信怎么开立 → 信怎么开立
        self.assertEqual(normalize("请问介绍信怎么开立")["normalized"], "介绍信怎么开立")

    def test_protected_reduced_to_single_char(self):
        # 修复前：麻烦解释一下解释权 → 权（只剩一个字，护栏还判 ok）
        self.assertEqual(normalize("麻烦解释一下解释权")["normalized"], "解释权")

    def test_filler_then_protected_at_tail(self):
        # 修复前：请问一下介绍信 → 信
        self.assertEqual(normalize("请问一下介绍信")["normalized"], "介绍信")

    def test_protected_without_filler_unchanged(self):
        self.assertEqual(normalize("介绍信怎么开立")["normalized"], "介绍信怎么开立")

    def test_protected_tail_not_stripped(self):
        self.assertEqual(normalize("麻烦介绍一下相关材料")["normalized"], "相关材料")
        self.assertEqual(normalize("请问相关部门的规定")["normalized"], "相关部门的规定")

    def test_protected_middle_word(self):
        self.assertEqual(normalize("解释一下一次性付款")["normalized"], "一次性付款")

    def test_protected_result_still_has_content(self):
        for q in ("请问介绍信怎么开立", "麻烦解释一下解释权", "请问一下介绍信"):
            self.assertTrue(has_content(normalize(q)["normalized"]), q)


class EmptyQueryGuardTests(unittest.TestCase):
    """修 C1 不能把空查询护栏改坏：只剩填充词仍须判无检索价值。"""

    def test_filler_only_is_empty(self):
        # 不含「麻烦你了」：归一后剩「你了」，而「你了」不在 _FILLERS 里，
        # 属另一处既有缺口（填充词表覆盖不全），不在 C1 范围内。
        for q in ("请问一下", "请问", "你好"):
            n = normalize(q)
            self.assertFalse(has_content(n["normalized"]), f"{q} → {n['normalized']!r}")

    def test_punctuation_only_is_empty(self):
        self.assertFalse(has_content(normalize("？？！")["normalized"]))

    def test_real_question_has_content(self):
        self.assertTrue(has_content(normalize("企业开立基本存款账户需要什么材料")["normalized"]))


class StripOrderTests(unittest.TestCase):
    """先剥最长前缀再剥最长后缀，避免「请问一下」被尾部命中剥成「请」。"""

    def test_qingwen_yixia_not_reduced_to_qing(self):
        self.assertEqual(normalize("请问一下")["normalized"], "一下")

    def test_longest_filler_first(self):
        self.assertEqual(normalize("我想知道基本户怎么办")["normalized"], "基本存款账户怎么办")


class EventVerbConsistencyTests(unittest.TestCase):
    """同义问法必须给出同一 time_mode，否则版本过滤会随措辞翻转（H2）。"""

    def _mode(self, q: str) -> str:
        return normalize(q)["clues"]["time_mode"]

    def test_kaihu_and_kaili_agree(self):
        # 修复前：开户 → current，开立 → historical
        a = "2019年3月开户的账户现在需要什么材料"
        b = "2019年3月开立的账户现在需要什么材料"
        self.assertEqual(self._mode(a), "current")
        self.assertEqual(self._mode(a), self._mode(b))

    def test_account_lifecycle_verbs_are_events(self):
        for verb in ("变更", "修改", "销户", "注销", "撤销", "关闭", "开设"):
            q = f"2020年5月{verb}的预留印鉴现在有效吗"
            self.assertEqual(self._mode(q), "current", f"{verb} 未被当作事件动词")

    def test_current_gets_status_filter(self):
        n = normalize("2019年3月开立的账户现在需要什么材料")
        self.assertEqual(n["filters"], {"status": "现行有效"})

    def test_genuine_historical_still_historical(self):
        # 加事件动词不能把真正问历史的题判成现行
        for q in (
            "2019年3月当时的规定是什么",
            "以前开户的账户现在怎么算",
            "2019年开立的基本户当时要什么材料",
        ):
            self.assertEqual(self._mode(q), "historical", q)

    def test_version_conflict_takes_priority(self):
        self.assertEqual(self._mode("2026年1月后变更用途，还能按旧版执行吗"), "version_conflict")

    def test_historical_gets_no_filter(self):
        self.assertEqual(normalize("2019年3月当时的规定是什么")["filters"], {})

    def test_fullwidth_date_detected_after_nfkc(self):
        res = normalize("２０１９年３月的规定是什么")
        self.assertEqual(res["clues"]["date_hint"], "2019年3月")
        self.assertEqual(res["clues"]["time_mode"], "historical")
        self.assertEqual(res["filters"], {})

    def test_region_clue_follows_appearance_order(self):
        res = normalize("成都工程款专户和全国口径有什么区别")
        self.assertEqual(res["clues"]["region"], "成都")


if __name__ == "__main__":
    unittest.main()
