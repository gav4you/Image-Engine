"""Small controlled examples for the engine, independent of Chrome and the fixtures."""
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from components import components, intact, offset
from engine import compatible, history_priors, search, styles, within
from optimize import inject, validate
from controls import fix_search
from run import history


def panel():
    return dict(name="Lesson", selector="body:not(.mobile) > section:nth-child(1)",
                box=[8, 8, 72, 72], parts={"heading": [18, 18, 58, 38]},
                controls=1, risk=[0, 0], styles={"heading": dict(size=19, weight=700, spacing=0)})


def frame(dx=0, dy=0):
    image = Image.new("RGB", (80, 80), "white")
    image.paste((30, 40, 50), (22+dx, 22+dy, 52+dx, 35+dy))
    return image


class Geometry(unittest.TestCase):
    def test_known_shift_and_flat_tie(self):
        box = panel()["parts"]["heading"]
        self.assertEqual(offset(frame(), frame(-5, 3), box), (-5, 3))
        blank = Image.new("RGB", (80, 80))
        self.assertEqual(offset(blank, blank, box), (0, 0))

    def test_ambiguous_and_overlapping_panels(self):
        m = panel()
        for other in (m, dict(m, name="Second")):
            with self.assertRaises(ValueError):
                components([m, other], (0, 0, 80, 80))
        self.assertFalse(compatible(m["box"], [60, 60, 75, 75]))

    def test_hit_clipping_and_control_guards(self):
        m = panel()
        self.assertTrue(intact(m, m))
        self.assertFalse(intact(m, dict(m, controls=0)))
        self.assertFalse(intact(m, dict(m, risk=[1, 0])))
        self.assertFalse(intact(m, dict(m, risk=[0, 1])))

    def test_protection_and_rollbacks(self):
        a, b = frame(), frame(1)
        boxes = [panel()["box"]]
        self.assertTrue(within(a, b, boxes))
        noisy = b.copy()
        noisy.putpixel((7, 10), (254, 255, 255))
        self.assertFalse(within(a, noisy, boxes))
        checks = validate(a, b, [a, noisy], [b, noisy], boxes,
                          dict(full=10, cards=20), dict(full=9, cards=21))
        self.assertFalse(checks["originals_identical"])
        self.assertFalse(checks["candidate_repeatable"])
        self.assertFalse(checks["cards_improved"])

    def test_search_fix_limited_to_preview_enter_handler(self):
        for role in ("Student", "Teacher"):
            html = history(role)[-1].read_text(encoding="utf-8")
            fixed = fix_search(html)
            self.assertEqual(len(fixed) - len(html), len("e.preventDefault();"))
            self.assertEqual(fixed.replace("e.preventDefault();show('Search results');",
                                           "show('Search results');"), html)
            with self.assertRaises(ValueError):
                fix_search(fixed)

    def test_preview_only_css(self):
        html = "<head></head><body>unchanged</body>"
        css = styles({"Lesson": panel()}, {"Lesson": {"heading.x": 3, "heading.size": 18}})
        self.assertIn("body:not(.mobile)", css)
        self.assertIn("left: 3px", css)
        self.assertIn("font-size: 18px", css)
        self.assertEqual(inject(html, css).split("</head>")[1], "<body>unchanged</body>")
        with self.assertRaises(ValueError):
            inject(html+html, css)


class Learning(unittest.TestCase):
    def test_best_clean_matching_donor(self):
        m = panel()
        ref = frame(5)
        with TemporaryDirectory() as folder:
            records = []
            for i, (dx, size) in enumerate([(5, 16), (2, 17), (4, 18), (0, 20)]):
                key = f"Test-{i}"
                frame(dx).save(Path(folder) / (key+".png"))
                archive = panel()
                archive["styles"]["heading"]["size"] = size
                records.append(dict(id=key, errors=["JS error"] if i == 0 else [],
                                    bad_images=[], fonts=[], panels=[archive]))
            p = history_priors("Test", records, folder, {"Lesson": m}, ref,
                               {"Lesson": 5.0})["Lesson"]
            self.assertEqual(p[0]["version"], "Test-2")
            self.assertEqual(p[0]["changes"], {"heading.size": 18})
            self.assertNotIn("Test-0", [x["version"] for x in p])


class SimulatedPage:
    """Translate the heading. Optionally break the hit test when it moves."""
    def __init__(self, block):
        self.block = block
        self.dx = self.dy = 0

    def __call__(self, css):
        def value(field):
            match = re.search(field+r": (-?\d+)px", css)
            return int(match[1]) if match else 0

        self.dx, self.dy = value("left"), value("top")
        m = panel()
        if self.block and (self.dx or self.dy):
            m["risk"][0] = 1
        return frame(self.dx, self.dy), {"Lesson": m}


class Feedback(unittest.TestCase):
    def test_learns_offset_and_rejects_broken_hit_target(self):
        for block in (True, False):
            trace = {}
            css, result = search(SimulatedPage(block), {"Lesson": panel()}, frame(5, -3),
                                 frame(), {"Lesson": []}, trace)
            self.assertEqual(trace["stop"], "no improving step")
            self.assertEqual(result.tobytes(), (frame() if block else frame(5, -3)).tobytes())
            if block:
                self.assertFalse(css.strip())
                self.assertTrue(any(t["result"] == "geometry" and t["after"] == 0
                                    for t in trace["attempts"]))
            else:
                self.assertIn("left: 5px", css)
                self.assertIn("top: -3px", css)


    def test_spill_does_not_veto_an_unrelated_card(self):
        # Both cards improve with a smaller heading. Only the second leaks
        # outside its container. Its rule must never reach the output.
        a, b = panel(), panel()
        a["parts"] = b["parts"] = {}
        b.update(name="Second", box=[88, 8, 152, 72], selector="section:nth-child(2)")
        models = {"Lesson": a, "Second": b}
        base = Image.new("RGB", (160, 80), "white")
        ref = base.copy()
        for m in models.values():
            ref.paste((240, 240, 240), m["box"])

        def render(css):
            f = base.copy()
            for name, m in models.items():
                if m["selector"] in css and "font-size: 18px" in css:
                    f.paste((240, 240, 240), m["box"])
                    if name == "Second":
                        f.putpixel((0, 0), (255, 254, 255))
            return f, models

        donors = {name: [dict(version="Demo-01", changes={"heading.size": 18})]
                  for name in models}
        trace = {}
        css, output = search(render, models, ref, base, donors, trace, max_passes=1)
        self.assertIn(a["selector"], css)
        self.assertNotIn(b["selector"], css)
        self.assertTrue(within(base, output, [a["box"]]))
        self.assertTrue(any(t["depth"] and t["result"] == "selected"
                            for t in trace["attempts"]))


if __name__ == "__main__":
    unittest.main()
