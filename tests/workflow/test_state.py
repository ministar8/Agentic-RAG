"""`history` 滑窗 reducer 测试：截断 / 同轮覆盖 / 无 turn 数据 / 空输入。"""

from __future__ import annotations

import unittest

from src.workflow.state import HISTORY_TURNS, keep_recent_turns


def _turns(items: list[dict]) -> list:
    return [h.get("turn") for h in items]


class KeepRecentTurnsTests(unittest.TestCase):
    def test_window_truncates_to_limit(self):
        total = HISTORY_TURNS + 2  # 多喂两轮，验证窗口真的截断
        merged: list[dict] = []
        for t in range(1, total + 1):
            merged = keep_recent_turns(merged, [{"turn": t, "answer": f"a{t}"}])
        self.assertEqual(len(merged), HISTORY_TURNS)
        self.assertEqual(_turns(merged), list(range(total - HISTORY_TURNS + 1, total + 1)))

    def test_same_turn_later_wins(self):
        out = keep_recent_turns([{"turn": 1, "answer": "旧"}], [{"turn": 1, "answer": "新"}])
        self.assertEqual(out, [{"turn": 1, "answer": "新"}])

    def test_missing_turn_not_dropped(self):
        out = keep_recent_turns([{"question": "a"}], [{"question": "b"}])
        self.assertEqual([h["question"] for h in out], ["a", "b"])

    def test_none_turn_does_not_raise(self):
        out = keep_recent_turns([{"turn": None, "question": "a"}], [{"turn": 2, "question": "b"}])
        self.assertEqual(_turns(out), [2, None])
        self.assertEqual([h["question"] for h in out], ["b", "a"])

    def test_empty_and_single_side(self):
        self.assertEqual(keep_recent_turns(None, None), [])
        self.assertEqual(keep_recent_turns([{"turn": 1}], []), [{"turn": 1}])
        self.assertEqual(keep_recent_turns([], [{"turn": 2}]), [{"turn": 2}])


if __name__ == "__main__":
    unittest.main()
