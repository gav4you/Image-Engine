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
from PIL import Image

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

    def blemishes(self, html):
        return [f for f in self.faults(html) if f["group"] == "page"]

    def test_marks_round_one_box_are_one_blemish(self):
        corners = "".join(f'<i style="left:{x}px;top:{y}px;width:9px;height:9px;background:#e11d48"></i>'
                          for x in (42, 409) for y in (102, 329))
        self.assertEqual(len(self.blemishes(add(corners))), 1)

    def test_a_blot_on_an_outline_is_its_own_blemish(self):
        blots = "".join(f'<i style="left:{x}px;top:326px;width:40px;height:30px;background:#e11d48"></i>' for x in (60, 330))
        self.assertEqual(len(self.blemishes(add(blots))), 2)

    def test_far_marks_in_a_background_photo_count_one_by_one(self):
        behind = PAGE.replace("<body>", f'<body><img src="{PHOTO}" style="left:0;top:0;width:900px;height:600px">')
        spots = "".join(f'<i style="left:{x}px;top:{y}px;width:30px;height:30px;background:#e11d48"></i>'
                        for x, y in ((250, 430), (700, 520), (440, 90), (850, 340)))
        got = score.compare(self.look(behind), self.look(behind.replace("</body>", spots + "</body>")))["faults"]
        self.assertEqual(len(got), 4, got)     # the photo itself, and three more places in it

    def test_a_line_cut_by_words_is_one_blemish(self):
        line = '<i style="left:76px;top:110px;width:6px;height:140px;background:#9ca3af;z-index:-1"></i>'
        behind = PAGE.replace('<p id="head"', line.replace("z-index:-1", "") + '<p id="head"')
        self.assertEqual(len(self.blemishes(behind)), 1)

    def test_a_line_with_gaps_is_one_blemish(self):
        piece = '<i style="left:870px;top:%dpx;width:2px;height:%dpx;background:#9ca3af"></i>'
        self.assertEqual(len(self.blemishes(add(piece % (330, 40) + piece % (380, 30) + piece % (470, 100)))), 1)
        self.assertEqual(len(self.blemishes(add(piece % (330, 40) + piece % (470, 40)))), 2)

    def test_lines_along_two_boxes_in_a_row_are_two_blemishes(self):
        cards = "".join(f'<div class="card" style="left:{x}px;top:380px;width:180px;height:140px"></div>' for x in (40, 240))
        lines = "".join(f'<i style="left:{x}px;top:518px;width:140px;height:2px;background:#9ca3af"></i>' for x in (60, 260))
        got = score.compare(self.look(add(cards)), self.look(add(cards + lines)))["faults"]
        self.assertEqual([f["kind"] for f in got], ["blemish"] * 2, got)

    def test_lines_inside_two_boxes_in_a_row_are_two_blemishes(self):
        cards = "".join(f'<div class="card" style="left:{x}px;top:380px;width:180px;height:140px"></div>' for x in (40, 240))
        lines = "".join(f'<i style="left:{x + 2}px;top:440px;width:176px;height:2px;background:#9ca3af"></i>' for x in (40, 240))
        got = score.compare(self.look(add(cards)), self.look(add(cards + lines)))["faults"]
        self.assertEqual([f["kind"] for f in got], ["blemish"] * 2, got)

    def test_a_pixel_off_is_not_a_fault(self):
        for name, css in (("card", "left:41px!important"), ("bar", "height:61px!important"),
                          ("photo", "left:481px!important"), ("button", "top:261px!important"), ("icon", "top:361px!important")):
            self.assertEqual(self.faults(style(name, css)), [], name)

    def test_faint_lines_doubled_or_a_few_pixels_off_are_seen(self):
        rule = '<i style="left:480px;top:%dpx;width:300px;height:1px;background:#e8e8e8"></i>'
        white = PAGE.replace("background:#eef1f6", "background:#fff")
        lines = lambda *ys: self.look(white.replace("</body>", "".join(rule % y for y in ys) + "</body>"))   # noqa: E731
        for right, wrong in (((500,), (502,)), ((500,), (503,)), ((500,), (504,)), ((500,), (505,)), ((500,), (498, 502)), ((500,), (500, 502)),
                             ((500, 504), (500,))):
            self.assertTrue(score.compare(lines(*right), lines(*wrong))["faults"], (right, wrong))
        self.assertEqual(score.compare(lines(500), lines(501))["faults"], [])

    def test_a_build_keeps_the_name_of_its_reader(self):
        import json, tempfile
        import run
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            run.Image.fromarray(self.truth["frame"]).save(out / "design.png")
            (out / "index.html").write_text(PAGE, encoding="utf-8")
            (out / "report.json").write_text(json.dumps(dict(reader="ppocr", score=dict(mae=0))))
            self.assertEqual(run.one(self.browser, "a", self.truth, out, "tesseract", again=True)["reader"], "ppocr")

    def test_another_design_is_noticed(self):
        import pages
        here, there = self.truth, self.look(PAGE.replace("12%", "13%"))
        self.assertTrue(pages.same_design(pages.outline(here), pages.outline(self.look(PAGE))))
        self.assertFalse(pages.same_design(pages.outline(here), pages.outline(there)))
        self.assertFalse(pages.same_picture(here["frame"], there["frame"]))

    def test_a_result_of_another_run_is_named(self):
        import run
        made = dict(name="a", words=dict(right=8, all=10), faults=[], clean=True, blemishes=0, image_share=0, mae=1, seen_without=0, right_without={})
        now = dict(made, reader="ppocr", score=run.version())
        self.assertNotIn("NOT ONE RUN", run.summary([now], "t", ["a"], "ppocr"))
        unasked = {k: v for k, v in now.items() if k != "right_without"}
        for old in (made, dict(now, reader="tesseract"), dict(now, score="other"), unasked):
            self.assertIn("NOT ONE RUN", run.summary([old], "t", ["a"], "ppocr"))

    def test_letter_drawn_like_another(self):
        for right, wrong in (("Weekly", "Wookly"), ("Progress", "Progross"), ("Continue", "Continuc"),
                             ("lessons", "lossons"), ("last", "lost"), ("than", "thon")):
            page = self.look(PAGE.replace(right, wrong))
            for w in page["words"]:
                if w["text"] == wrong:
                    w["text"] = right
            got = [(f["kind"], f["text"].split(":")[0]) for f in score.compare(self.truth, page)["faults"]]
            self.assertIn(("letter", right), got, wrong)

    def test_letters_in_another_typeface_are_letters_still(self):
        page = self.look(PAGE.replace("</style>", "p{font-family:'Liberation Sans'!important}</style>", 1))
        self.assertEqual([f for f in score.compare(self.truth, page)["faults"] if f["kind"] in ("letter", "digit")], [])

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

    BLOT = '<i style="left:300px;top:200px;width:60px;height:40px;background:#dc2626"></i>'

    def test_a_fault_inside_a_lost_card_still_counts(self):
        alone = len(self.faults(style("card", "display:none")))
        both = self.faults(style("card", "display:none").replace("</body>", self.BLOT + "</body>"))
        self.assertEqual(len(both), alone + 1, both)

    def test_two_damaged_places_in_a_photo_count_twice(self):
        spot = '<i style="left:%dpx;top:%dpx;width:40px;height:30px;background:#7c3aed"></i>'
        one = self.faults(add(spot % (490, 110)))
        two = self.faults(add(spot % (490, 110) + spot % (780, 270)))
        self.assertEqual((len(one), len(two)), (1, 2), two)

    def test_faint_lines(self):
        lines = "".join(f'<i style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:#d9dde1"></i>'
                        for x, y, w, h in ((480, 500, 300, 1), (480, 540, 300, 1), (860, 420, 1, 150)))
        truth = self.look(add(lines))
        got = score.compare(truth, self.look(PAGE))["faults"]
        self.assertEqual([f["kind"] for f in got], ["blemish"] * 3, got)

    def test_tight_heading_is_measured_by_its_own_ink(self):
        tight = add('<p style="left:480px;top:470px;font-size:48px;line-height:30px;font-weight:700">Hgly\nHgly</p>')
        a, b = [w["box"] for w in self.look(tight)["words"] if w["text"] == "Hgly"]
        for p, q in zip(a, b):                 # a pixel may hide under the other line's ink
            self.assertAlmostEqual(q - p, 30 if (p, q) in ((a[1], b[1]), (a[3], b[3])) else 0, delta=1)

    def test_a_crashed_or_missing_page_is_not_left_out(self):
        import run
        good = dict(name="a", words=dict(right=8, all=10), faults=[], clean=True, blemishes=0, image_share=0, mae=1, seen_without=0, right_without={})
        text = run.summary([good, dict(name="b", crashed=True, words=dict(right=0, all=10))], "t", ["a", "b", "c"])
        self.assertIn("| words | 8 | 20 | 40.0% | 0.0% |", text)
        self.assertIn("NOT COMPLETE", text)

    def test_a_card_drawn_by_its_shadow_is_a_box(self):
        near = PAGE.replace("background:#eef1f6", "background:#fdfdfe")
        self.assertEqual([b["box"] for b in self.look(near)["boxes"]], [b["box"] for b in self.truth["boxes"]])

    def test_a_track_under_its_filled_part_is_a_box(self):
        bar = ('<div style="left:480px;top:480px;width:200px;height:10px;border-radius:5px;background:#d5dbe5"></div>'
               '<div style="left:480px;top:480px;width:130px;height:10px;border-radius:5px;background:#2563eb"></div>')
        got = [b["box"] for b in self.look(add(bar))["boxes"]]
        self.assertTrue(any(score.iou(b, (480, 480, 680, 490)) > 0.95 for b in got), got)
        self.assertTrue(any(score.iou(b, (480, 480, 610, 490)) > 0.95 for b in got), got)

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

    def test_a_mistake_covered_with_an_image_still_counts(self):
        from io import BytesIO
        import base64
        x0, y0, x1, y1 = 100, 330, 300, 345    # the lower edge of the card, cut from the design
        cut = BytesIO()
        Image.fromarray(self.truth["frame"][y0:y1, x0:x1]).save(cut, "PNG")
        src = "data:image/png;base64," + base64.b64encode(cut.getvalue()).decode()
        wrong = '<i style="left:120px;top:336px;width:160px;height:4px;background:#dc2626"></i>'
        self.only(add(wrong), "page", "blemish")
        got = self.only(add(wrong + f'<img src="{src}" style="left:{x0}px;top:{y0}px">'), "pictures", "patch", seen=False)
        self.assertEqual(len(got), 1)

    def test_a_page_is_also_judged_without_its_touch_ups(self):
        import json, tempfile
        import run
        cover = ('<i style="left:500px;top:500px;width:200px;height:8px;background:#dc2626"></i>'
                 '<img src="data:image/svg+xml,<svg xmlns=\'http://www.w3.org/2000/svg\' width=\'220\' height=\'20\'>'
                 '<rect width=\'220\' height=\'20\' fill=\'%23eef1f6\'/></svg>" style="left:490px;top:494px;width:220px;height:20px">')
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            run.Image.fromarray(self.truth["frame"]).save(out / "design.png")
            (out / "index.html").write_text(add(cover), encoding="utf-8")
            (out / "report.json").write_text(json.dumps(dict(score=dict(mae=0), touch_up_boxes=[[490, 494, 710, 514]])))
            got = run.one(self.browser, "a", self.truth, out, "ppocr", again=True)
        self.assertEqual((sum(f["seen"] for f in got["faults"]), got["seen_without"], got["touch_ups"]), (0, 1, 1))
        said = run.summary([got], "t", ["a"])
        self.assertIn("Without the 1 touch-ups 1 faults", said)
        self.assertIn("Right without them: 12 of 12 words, 3 of 3 boxes, 3 of 3 pictures.", said)

    def test_a_dot_may_be_a_pixel_off_but_not_gone(self):
        dot = '<span style="position:absolute;left:%spx;top:560px;font:11px sans-serif;color:#71717a">·</span>'
        right = self.look(add(dot % 500))
        for where in (500, 501):
            self.assertEqual(score.compare(right, self.look(add(dot % where)))["faults"], [], where)
        got = score.compare(right, self.look(PAGE))["faults"]
        self.assertEqual([(f["kind"], f["seen"]) for f in got], [("missing", True)])

    def test_a_dot_of_two_pixels_is_a_word(self):
        dot = '<span style="position:absolute;left:%spx;top:560px;font:11px sans-serif;color:%s">·</span>'
        dots = [w["box"] for w in self.look(add(dot % (500.4, "#b8b8bf") + dot % (520, "#71717a")))["words"] if w["text"] == "·"]
        self.assertEqual(len(dots), 2, dots)

    def test_labels_and_pages_write_dashes_alike(self):
        import json, tempfile
        import run
        with tempfile.TemporaryDirectory() as folder:
            run.Image.new("RGB", (40, 20)).save(Path(folder) / "a.png")
            words = [dict(text="free—“now”", box=[0, 0, 9, 9], colour=[0, 0, 0])]
            (Path(folder) / "a.json").write_text(json.dumps(dict(picture="a.png", size=[40, 20], words=words)), encoding="utf-8")
            self.assertEqual(run.labelled("a", Path(folder))["words"][0]["text"], 'free-"now"')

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
