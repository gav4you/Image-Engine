"""Does the score notice a mistake? Faults are planted in a page whose answers are known.

    python -m unittest discover -s proof -v

The page itself has to come out without a fault, and every planted fault has to be
found under its own name, in its own place. Needs Chrome, but no text reader and no
network.
"""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "generator")]

import scene  # noqa: E402
import score  # noqa: E402
from emit import font_faces  # noqa: E402

PHOTO = ("data:image/svg+xml," + "<svg xmlns='http://www.w3.org/2000/svg' width='200' height='120'>"
         "<rect width='200' height='120' fill='%2387b5d8'/><circle cx='60' cy='50' r='30' fill='%23f2c14e'/>"
         "<path d='M0 120L70 60L120 100L160 50L200 120Z' fill='%23386641'/></svg>")
PAGE = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{font_faces([400, 700])}
body{{margin:0;width:900px;height:600px;background:#eef1f6;position:relative;overflow:hidden;font:400 18px IESans}}
body *{{position:absolute;margin:0;white-space:pre;box-sizing:border-box}}
.card{{background:#fff;border-radius:14px;box-shadow:0 4px 14px rgba(20,30,60,.12)}}
</style></head><body>
<div id="bar" style="left:0;top:0;width:900px;height:60px;background:#0b1f3a"></div>
<p style="left:30px;top:18px;color:#fff;font-weight:700">Dashboard</p>
<div id="card" class="card" style="left:40px;top:100px;width:380px;height:240px"></div>
<p id="head" style="left:64px;top:120px;font-weight:700;font-size:24px">Weekly Progress</p>
<p id="line" style="left:64px;top:170px;color:#374151">12% more lessons than last week</p>
<div id="button" style="left:64px;top:260px;width:170px;height:44px;background:#2563eb;border-radius:22px"></div>
<p id="label" style="left:98px;top:270px;color:#fff;font-weight:700">Continue</p>
<img id="photo" src="{PHOTO}" style="left:480px;top:100px;width:360px;height:216px">
<svg id="icon" style="left:482px;top:360px" width="32" height="32"><path d="M4 28V14h6v14zM13 28V4h6v24zM22 28V9h6v19z" fill="#2563eb"/></svg>
<p style="left:530px;top:364px">Results</p>
<p id="party" style="left:480px;top:430px">&#x2705; Done</p>
</body></html>"""


def style(name, css):
    """The page with one element's style changed."""
    return PAGE.replace("</style>", f"#{name}{{{css}}}</style>", 1)


def add(html):
    return PAGE.replace("</body>", html + "</body>")


class PlantedFaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from render import Browser
        cls.browser = Browser((900, 600))
        cls.truth = cls.look(PAGE)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()

    @classmethod
    def look(cls, html):
        cls.browser.fresh()
        cls.browser.load(html)
        return scene.read(cls.browser)

    def faults(self, html):
        return score.compare(self.truth, self.look(html))["faults"]

    def only(self, html, group, kind, text=None, seen=True):
        got = self.faults(html)
        self.assertEqual({(f["group"], f["kind"], f["seen"]) for f in got}, {(group, kind, seen)}, got)
        if text is not None:
            self.assertEqual([f["text"] for f in got], [text] if isinstance(text, str) else text)
        return got

    def test_the_answers(self):
        self.assertEqual([w["text"] for w in self.truth["words"]],
                         "Dashboard Weekly Progress 12% more lessons than last week Continue Results Done".split())
        self.assertEqual(len(self.truth["boxes"]), 3)
        self.assertEqual(sorted(p["kind"] for p in self.truth["pictures"]), ["emoji", "icon", "photo"])

    def test_the_page_itself_has_no_fault(self):
        result = score.compare(self.truth, self.look(PAGE))
        self.assertEqual(result["faults"], [])
        self.assertTrue(result["clean"])
        for kind, n in (("words", 12), ("boxes", 3), ("pictures", 3)):
            self.assertEqual(result[kind], dict(right=n, all=n))

    def test_wrong_word(self):
        got = self.faults(PAGE.replace("lessons", "lesions"))
        self.assertIn(("misread", "lessons -> lesions"), [(f["kind"], f["text"]) for f in got])

    def test_gradient_words_and_thin_charts_are_known(self):
        chart = ("<svg style='position:absolute;left:500px;top:480px' width='300' height='100'>"
                 "<path d='M0 99H300' stroke='#999'/><text x='10' y='40' font-size='14'>Axis</text></svg>")
        gradient = ("#head{color:transparent;background:linear-gradient(90deg,#00f,#f00);"
                    "-webkit-background-clip:text}</style>")
        page = add(chart).replace("</style>", gradient, 1)
        got = self.look(page)
        self.assertEqual(sum(w["text"] == "Weekly" for w in got["words"]), 1)
        self.assertIn("drawing", [p["kind"] for p in got["pictures"]])
        self.assertEqual(score.compare(got, got)["faults"], [])

    def test_lost_space(self):
        got = [(f["kind"], f["text"]) for f in self.faults(PAGE.replace("more lessons", "morelessons"))]
        self.assertIn(("misread", "more (space)"), got)
        self.assertIn(("misread", "lessons (space)"), got)

    def test_digit_drawn_like_another(self):
        for wrong in ("15%", "72%", "13%"):
            page = self.look(PAGE.replace("12%", wrong))
            for w in page["words"]:
                if w["text"] == wrong:
                    w["text"] = "12%"              # the code is right, only the drawing isn't
            self.assertIn("digit", [f["kind"] for f in score.compare(self.truth, page)["faults"]], wrong)

    def test_lost_percent_sign(self):
        self.assertIn("misread", [f["kind"] for f in self.faults(PAGE.replace("12% more", "12 more"))])

    def test_joined_words(self):
        got = self.faults(PAGE.replace("Weekly Progress", "WeeklyProgress"))
        self.assertEqual([f["kind"] for f in got], ["misread", "misread"])

    def test_missing_word(self):
        self.only(PAGE.replace(">Continue<", "><"), "words", "missing", "Continue")

    def test_word_ten_pixels_off(self):
        self.only(style("label", "left:108px!important"), "words", "moved", "Continue")

    def test_word_in_another_colour(self):
        self.only(style("label", "color:#facc15!important"), "words", "colour", "Continue")

    def test_garbled_letters(self):
        got = self.faults(add('<i style="left:72px;top:131px;width:16px;height:5px;background:#fff"></i>'))
        self.assertIn(("words", "drawn", "Weekly"), [(f["group"], f["kind"], f["text"]) for f in got])

    def test_word_that_was_never_there(self):
        self.only(add('<p style="left:560px;top:500px">sett</p>'), "words", "extra", "sett")

    def test_icon_read_as_a_word(self):
        self.only(PAGE.replace('<svg id="icon"', '<svg id="gone" hidden').replace("</body>",
                  '<p style="left:482px;top:362px;color:#2563eb;font-size:24px">all</p></body>'),
                  "words", "icon", "all")

    def test_word_left_in_the_picture(self):
        page = self.look(PAGE)
        page["words"] = [w for w in page["words"] if w["text"] != "Results"]
        got = score.compare(self.truth, page)["faults"]
        self.assertEqual([(f["kind"], f["text"], f["seen"]) for f in got], [("picture", "Results", False)])

    def test_missing_card(self):
        self.only(style("card", "display:none"), "boxes", "lost")

    def test_split_button(self):
        got = self.faults(style("button", "display:none").replace("</body>",
                          '<i style="left:64px;top:260px;width:80px;height:44px;background:#2563eb;border-radius:22px 0 0 22px"></i>'
                          '<i style="left:148px;top:260px;width:86px;height:44px;background:#2f6bed;border-radius:0 22px 22px 0"></i>'
                          '<p style="left:98px;top:270px;color:#fff;font-weight:700">Continue</p></body>'))
        self.assertIn(("boxes", "split", True), [(f["group"], f["kind"], f["seen"]) for f in got])

    def test_card_with_an_edge_in_the_wrong_place(self):
        self.only(style("card", "width:320px!important"), "boxes", "edges")

    def test_white_stripe(self):
        got = self.only(add('<i style="left:0;top:60px;width:900px;height:5px;background:#fff"></i>'), "page", "blemish")
        self.assertAlmostEqual(got[0]["box"][3], 65, delta=2)

    def test_wrong_colour_of_the_page(self):
        got = self.faults(PAGE.replace("background:#eef1f6", "background:#dde4f0"))
        self.assertIn("blemish", [f["kind"] for f in got])

    def test_damaged_photo(self):
        self.only(add('<i style="left:560px;top:180px;width:60px;height:30px;background:#8a8a8a;filter:blur(3px)"></i>'),
                  "pictures", "damaged")

    def test_damaged_icon(self):
        self.only(style("icon", "clip-path:inset(0 40% 0 0)"), "pictures", "damaged")

    def test_missing_emoji(self):
        self.only(PAGE.replace("&#x2705; Done", "<span style='visibility:hidden'>&#x2705;</span> Done"
                               .replace("<span style='", "<span style='position:static;")), "pictures", "damaged")

    def test_unknown_answers_are_left_out(self):
        truth = dict(copy.copy(self.truth), boxes=[], boxes_known=False)
        result = score.compare(truth, self.look(PAGE))
        self.assertNotIn("boxes", result)
        self.assertTrue(result["clean"])

    def test_noise_is_not_a_fault(self):
        page = self.look(PAGE)
        noise = np.random.default_rng(0).integers(-3, 4, page["frame"].shape)
        page["frame"] = np.clip(page["frame"] + noise, 0, 255).astype(np.uint8)
        self.assertEqual(score.compare(self.truth, page)["faults"], [])


if __name__ == "__main__":
    unittest.main()
