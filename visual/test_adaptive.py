import unittest
from adaptive import RejectedCards, restore
from engine import search
from test_engine import SimulatedPage, frame, panel


class Adaptive(unittest.TestCase):
    def test_keys_and_threshold(self):
        cache = RejectedCards()
        patch = {"heading.x": 1}
        choices = [("move", patch)]
        cache.remember("A", {}, patch, 10)
        for card, state, score, expected in [
                ("A", {}, 9, []), ("A", {}, 11, choices),
                ("B", {}, 9, choices), ("A", {"heading.y": 2}, 9, choices)]:
            self.assertEqual(cache.filter(card, state, choices, score, .02, 1), expected)
        self.assertEqual(len(cache.hits), 1)

    def test_restore_only_losses(self):
        state = {n: {"heading.x": 1} for n in "abc"}
        baseline = dict(end=dict(a=1,b=2,c=3), rules={n:{} for n in state})
        scores = dict(a=2,b=2,c=1)
        trace = {}
        restore(state, scores, baseline, trace)
        self.assertEqual(trace["fallback_cards"], ["a"])
        self.assertEqual(scores, dict(a=1,b=2,c=1))
        self.assertEqual(state, dict(a={},b={"heading.x":1},c={"heading.x":1}))
        self.assertEqual(trace["raw_guided_scores"]["a"], 2)

    def test_replay_blocks_invalid_incumbent(self):
        with self.assertRaisesRegex(ValueError, "replay"):
            search(SimulatedPage(False), {"Lesson":panel()}, frame(4,3), frame(),
                   {"Lesson":[]}, {}, strategy="guided",
                   baseline={"rules":{"Lesson":{}}, "end":{"Lesson":-1}})
