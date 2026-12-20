"""Test diagnostic hypotheses, reusable strategy ordering and cache safety."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from engine import search
from benchmark import compare
from intelligence import FIELDS, Memory, RenderCache, diagnose, schedule
from test_engine import frame, panel, SimulatedPage


class Intelligence(unittest.TestCase):
    def test_alignment_and_multiscale(self):
        m = panel()
        d = diagnose(frame(), frame(5, -3), {"Lesson": m})["Lesson"]["heading"]
        self.assertEqual(d["shift"], [5, -3])
        self.assertGreater(d["shift_gain"], 0)
        self.assertEqual(len(d["mae"]), 3)
        self.assertEqual(d["classification"], "alignment hypothesis")
        same = diagnose(frame(), frame(), {"Lesson": m})["Lesson"]["heading"]
        self.assertEqual(same["mae"], [0, 0, 0])
        self.assertEqual(same["shift"], [0, 0])
        with self.assertRaises(ValueError):
            diagnose(frame(), Image.new("RGB", (10, 10)), {"Lesson": m})

    def test_memory_round_trip_and_schema(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"memory.json"
            mem = Memory.load(p)
            a = dict(stage=1, proposal="heading.x +1", before=4, after=2, result="selected")
            mem.observe([a, dict(a, result="geometry"), dict(a, cached=True)])
            mem.save(p)
            loaded = Memory.load(p)
            self.assertEqual(loaded.records["heading.x"], dict(measured=2, selected=1, gain=2))
            self.assertEqual(loaded.records, mem.records)
            p.write_text(json.dumps({"schema": 1, "strategies": {"heading.x": {"measured":1,"selected":2,"gain":1}}}))
            with self.assertRaises(ValueError):
                Memory.load(p)

    def test_schedule_prioritizes_geometry_without_excluding_strategies(self):
        evidence = {"heading": dict(shift=[4,0], shift_gain=10, fine_residual=1, mae=[10])}
        ranked = schedule(evidence, Memory())
        self.assertEqual(ranked[0], ("heading", "x"))
        self.assertEqual(set(ranked), set(FIELDS))

    def test_cache_exact_and_bounded(self):
        calls = []
        c = RenderCache(lambda css: calls.append(css) or css, capacity=2)
        for v in ("a","a","b","c","a"):
            c(v)
        self.assertEqual(calls, ["a","b","c","a"])
        self.assertEqual((c.hits,c.misses),(1,4))

    def test_guided_replay_and_regression_gate(self):
        for block in (False, True):
            trace = {}
            css, result = search(SimulatedPage(block), {"Lesson": panel()}, frame(5,-3),
                                 frame(), {"Lesson":[]}, trace, strategy="guided")
            self.assertEqual(result.tobytes(), (frame() if block else frame(5,-3)).tobytes())
            self.assertEqual(bool(css.strip()), not block)
            self.assertEqual(trace["strategy"], "guided")
            self.assertGreater(trace["render_counts"]["reused"] + len(trace["component_cache"]["hits"]), 0)
            self.assertTrue(trace["diagnosis"])

    def test_benchmark_never_promotes_card_regression(self):
        base = dict(published=True, gates={"safe":True}, input_sha256="x",
                    reference_sha256="y", browser="z", after={"full":10.},
                    end={"a":10., "b":10.}, render_counts={"actual":10})
        guided = dict(base, after={"full":9.}, end={"a":8., "b":11.},
                      render_counts={"actual":8})
        self.assertFalse(compare(base,guided)["promotion_eligible"])
        self.assertTrue(compare(base,dict(guided,end={"a":8.,"b":10.}))["promotion_eligible"])
        with self.assertRaises(ValueError):
            compare(base, dict(guided, browser="different"))

    def test_comparable_held_out_offsets(self):
        # Different targets from the earlier fixed test. Exact image match,
        # no CSS leaks, and no more actual renders than the legacy loop.
        for dx, dy in [(-4,2),(6,5),(-2,-5)]:
            traces = {}
            for mode in ("legacy","guided"):
                t = {}
                _, out = search(SimulatedPage(False), {"Lesson":panel()}, frame(dx,dy),
                                frame(), {"Lesson":[]}, t, strategy=mode)
                self.assertEqual(out.tobytes(),frame(dx,dy).tobytes())
                traces[mode] = t["render_counts"]["actual"]
            self.assertLessEqual(traces["guided"],traces["legacy"])


if __name__ == "__main__":
    unittest.main()
