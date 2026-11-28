"""Agent 状态契约的测试：`history` 窗口 reducer。

旧编排的 `test_state.py` 随 workflow 删除后，这一段 reducer 一度没有测试覆盖。
这里补回，并钉住 2026-11-28 修的两处边界：无轮次条目不挤有效轮次、`bool` 不算轮次。
"""

from __future__ import annotations

import unittest

from src.agents.schemas import HISTORY_TURNS, keep_recent_turns


class RecentTurnsTests(unittest.TestCase):
    """按轮去重 + 窗口截断的边界行为。"""

    def test_same_turn_later_write_wins(self):
        out = keep_recent_turns([{"turn": 1, "answer": "旧"}], [{"turn": 1, "answer": "新"}])
        self.assertEqual(out, [{"turn": 1, "answer": "新"}])

    def test_keeps_latest_window(self):
        out = keep_recent_turns([{"turn": i} for i in range(1, 6)], [{"turn": 6}])
        self.assertEqual([h["turn"] for h in out], [4, 5, 6])

    def test_untagged_never_evicts_tagged(self):
        """回归：旧实现把 untagged 拼在尾部统一截断，有效轮次会被整体挤掉。"""
        untagged = [{"question": "无 turn"}] * 5
        tagged = [{"turn": 1}, {"turn": 2}, {"turn": 3}]
        out = keep_recent_turns(untagged + tagged, [])
        self.assertEqual([h.get("turn") for h in out], [1, 2, 3])

    def test_untagged_fills_only_spare_slots(self):
        untagged = [{"question": "旧"}, {"question": "更旧"}]
        out = keep_recent_turns(untagged + [{"turn": 5}], [])
        self.assertEqual(len(out), HISTORY_TURNS)
        self.assertEqual(out[-1]["turn"], 5)
        self.assertEqual(out[0]["question"], "旧")

    def test_bool_is_not_a_turn(self):
        """`bool` 是 `int` 子类：若被当成轮次，两条会挤进同一个 by_turn[1]。"""
        out = keep_recent_turns([], [{"turn": True, "answer": "a"}, {"turn": True, "answer": "b"}])
        self.assertEqual(len(out), 2)

    def test_none_inputs(self):
        self.assertEqual(keep_recent_turns(None, None), [])


if __name__ == "__main__":
    unittest.main()
