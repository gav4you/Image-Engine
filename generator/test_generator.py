"""Tests for the image-to-website generator.

The unit tests use synthetic images and need only numpy, OpenCV and SciPy.
The round-trip test renders a small known page in headless Chrome, feeds the
screenshot to the generator and checks the rebuilt page; it is skipped when no
browser or Tesseract is available.

    python -m unittest discover -s generator -v
"""
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import emit  # noqa: E402
import evaluate  # noqa: E402
import ocr  # noqa: E402
import segment  # noqa: E402
import textfit  # noqa: E402


def canvas(color=(238, 241, 246), size=(864, 1536)):
    return np.full(size + (3,), color, np.uint8)


def paint_round_rect(img, box, radius, color):
    x0, y0, x1, y1 = box
    mask = segment.round_rect_mask(y1 - y0, x1 - x0, (radius,) * 4)
    img[y0:y1, x0:x1][mask] = color


class ShapeTests(unittest.TestCase):
    def test_round_rect_mask_corners(self):
        m = segment.round_rect_mask(40, 60, (10, 0, 10, 0))
        self.assertFalse(m[0, 0])            # rounded top-left
        self.assertTrue(m[0, 59])            # square top-right
        self.assertFalse(m[39, 59])          # rounded bottom-right
        self.assertTrue(m[20, 30])

    def test_shape_fit_recovers_circle(self):
        yy, xx = np.mgrid[0:72, 0:72] + 0.5
        disc = (xx - 36) ** 2 + (yy - 36) ** 2 <= 36 ** 2
        radius, iou = segment.shape_fit(disc)
        self.assertGreaterEqual(iou, 0.94)
        for r in radius:
            self.assertAlmostEqual(r, 36, delta=3)

    def test_shape_fit_rejects_leaky_mask(self):
        mask = np.zeros((80, 120), bool)
        mask[:, :60] = True
        mask[:20, 60:] = True                # an L-shaped leak
        _, iou = segment.shape_fit(mask)
        self.assertLess(iou, 0.94)


class FillTests(unittest.TestCase):
    def test_solid_fill(self):
        img = canvas((10, 20, 30))
        ys, xs = np.mgrid[100:200, 100:300]
        fill, resid = segment.fit_fill(img, ys.ravel(), xs.ravel(), (100, 100, 300, 200))
        self.assertEqual(fill.kind, "solid")
        self.assertLess(resid, 1)
        self.assertEqual(fill.css(), "#0a141e")

    def test_horizontal_gradient_angle(self):
        img = canvas()
        ramp = np.linspace(20, 120, 400)
        img[100:200, 100:500] = np.stack([ramp, ramp, ramp], axis=1)[None].astype(np.uint8)
        ys, xs = np.mgrid[100:200, 100:500]
        fill, _ = segment.fit_fill(img, ys.ravel(), xs.ravel(), (100, 100, 500, 200))
        self.assertEqual(fill.kind, "linear")
        self.assertAlmostEqual(fill.angle, 90, delta=2)

    def test_profile_fill_follows_a_glow(self):
        img = canvas()
        x = np.arange(1200)
        glow = 20 + 30 * np.exp(-((x - 800) / 120.0) ** 2)
        img[0:70, 0:1200] = np.stack([glow, glow + 10, glow + 30], axis=1)[None].astype(np.uint8)
        ys, xs = np.mgrid[0:70, 0:1200]
        box = (0, 0, 1200, 70)
        linear, resid = segment.fit_fill(img, ys.ravel(), xs.ravel(), box)
        prof, err = segment.profile_fill(img, ys.ravel(), xs.ravel(), box, [90.0, 180.0])
        self.assertLess(err, 3)
        self.assertLess(err, resid)
        self.assertIn("%", prof.css())
        peak = prof.colour_at(800, 35, box)
        self.assertAlmostEqual(peak[0], 50, delta=4)


class ContainerTests(unittest.TestCase):
    def test_card_and_pill_found(self):
        img = canvas()
        paint_round_rect(img, (100, 120, 520, 400), 16, (255, 255, 255))
        paint_round_rect(img, (640, 120, 940, 176), 28, (37, 99, 235))
        roots, page, _ = segment.analyze_plate(img)
        found = list(emit.walk(roots))
        self.assertEqual(page.css(), "#eef1f6")
        card = min(found, key=lambda c: sum(abs(a - b) for a, b in zip(c.box, (100, 120, 520, 400))))
        pill = min(found, key=lambda c: sum(abs(a - b) for a, b in zip(c.box, (640, 120, 940, 176))))
        for got, want in zip(card.box, (100, 120, 520, 400)):
            self.assertLessEqual(abs(got - want), 2)
        for got, want in zip(pill.box, (640, 120, 940, 176)):
            self.assertLessEqual(abs(got - want), 2)
        self.assertAlmostEqual(np.median(card.radius), 16, delta=3)
        self.assertAlmostEqual(np.median(pill.radius), 28, delta=4)
        self.assertEqual(card.fill.css(), "#ffffff")

    def test_header_strip_grows_past_icons(self):
        img = canvas()
        img[0:70, :] = (11, 31, 58)
        for x in range(1300, 1500, 60):         # icons sitting in the header
            img[20:50, x:x + 30] = (240, 240, 240)
            img[30:40, x + 5:x + 25] = (90, 20, 20)
        roots, _, _ = segment.analyze_plate(img)
        header = min((c for c in emit.walk(roots) if c.box[1] <= 1),
                     key=lambda c: sum(c.fill.color))
        self.assertEqual(header.box[0], 0)
        self.assertEqual(header.box[2], 1536)
        self.assertLessEqual(abs(header.box[3] - 70), 2)


class RasterBoxTests(unittest.TestCase):
    def test_merge_skips_distant_strip(self):
        photo = (250, 70, 1536, 400)
        icon = (1440, 10, 1490, 66)
        merged = segment.merge_boxes([photo, icon], gap=6)
        self.assertEqual(len(merged), 2)

    def test_merge_joins_neighbours(self):
        merged = segment.merge_boxes([(0, 0, 50, 50), (52, 0, 100, 50)], gap=3)
        self.assertEqual(merged, [(0, 0, 100, 50)])

    def test_reach_edges_closes_band_gap(self):
        header = segment.Container((0, 0, 1536, 70), segment.Fill("solid", (0, 0, 0)))
        out = segment.reach_edges([(250, 75, 1530, 400)], [header], (864, 1536))
        self.assertEqual(out, [(250, 70, 1536, 400)])


class TextTests(unittest.TestCase):
    class Word:
        def __init__(self, text, ink):
            self.text, self.ink = text, ink

    class Metrics:
        """Every glyph run is 50 units wide per char, ascent 70, descent 20."""

        def get(self, pairs):
            return [self(t) for t, _ in pairs]

        def __call__(self, text, weight=400):
            return [0.0, 50.0 * len(text), 70.0, 20.0, 50.0 * len(text), 90.0, 25.0]

    def test_solve_ignores_tall_icon_word(self):
        words = [self.Word("Q", (100, 10, 124, 40)),          # icon: 30 px tall
                 self.Word("Search", (130, 16, 190, 34)),     # text: 18 px tall
                 self.Word("courses", (196, 16, 266, 34))]
        m = self.Metrics()
        fit = textfit.solve(m("Q Search courses"), words, (100, 10, 266, 40), m, 400)
        self.assertAlmostEqual(fit["size"], 20.0, delta=0.5)
        self.assertAlmostEqual(fit["baseline"], 16 + 0.7 * 20, delta=0.5)

    @staticmethod
    def bars(centres, width, w=200, h=24):
        """Anti-aliased vertical strokes covering [c - width/2, c + width/2)."""
        x = np.arange(w)[None, :] + 0.0
        a = np.zeros((h, w))
        for c in centres:
            a += np.clip(np.minimum(x + 1, c + width / 2) - np.maximum(x, c - width / 2), 0, 1)
        a[:4] = a[-4:] = 0
        return np.clip(a, 0, 1)

    def test_smoothed_error_sees_weight_when_strokes_drift(self):
        # The design has 4px strokes. The candidate strokes drift 1px left
        # and right, as letters of a different font do. Raw error scores the
        # right width and a too-thin one the same, so the choice between them
        # is arbitrary; after smoothing the right width is clearly closer.
        plate = np.full((24, 200, 3), 255, np.uint8)
        ink = (20, 30, 60)
        centres = np.arange(12, 190, 16.0)
        drift = np.where(np.arange(len(centres)) % 2, 1.0, -1.0)
        a = self.bars(centres, 4.0)[..., None]
        source = (plate * (1 - a) + np.array(ink) * a).round().astype(np.uint8)
        box = (0, 0, 200, 24)
        right, thin = self.bars(centres + drift, 4.0), self.bars(centres + drift, 2.4)
        raw = [textfit.composite_error(c, source, plate, box, [ink]) for c in (right, thin)]
        smooth = [textfit.composite_error(c, source, plate, box, [ink], blur=textfit.BLUR)
                  for c in (right, thin)]
        self.assertAlmostEqual(raw[0], raw[1], delta=0.1)
        self.assertLess(smooth[0], smooth[1] - 2)

    def test_words_stay_on_their_boxes_at_any_size(self):
        # Each word is centred on its design box whatever size refinement
        # settles on; letter spacing moves at most WORD_LETTER from the
        # line's, and a word never comes nearer its neighbour than WORD_GAP.
        m = self.Metrics()                     # 10px of ink per letter at 20px
        words = [self.Word("Hello", (100, 10, 150, 30)), self.Word("world", (158, 10, 212, 30)),
                 self.Word("ok", (214, 10, 232, 30))]
        spans = textfit.word_spans(words, dict(x=100.0, size=20.0), 400, m)
        for size in (20.0, 21.0):
            t = emit.Text(runs=[("Hello world", (0, 0, 0)), ("ok", (200, 0, 0))], x=103.0,
                          baseline=30, weight=400, size=size, ascent=14, box=(100, 10, 232, 30),
                          words=words, spans=spans)
            ink = []
            for (dx, letter), w in zip(emit.word_places(t), words):
                self.assertLessEqual(abs(letter - t.letter), emit.WORD_LETTER * size + 1e-9)
                left = t.x + dx                # the test metric has no overhang
                ink.append((left, left + size * len(w.text) / 2 + letter * (len(w.text) - 1)))
            self.assertAlmostEqual(sum(ink[0]) / 2, 125 + 3, delta=1e-6)   # follows the line's x
            self.assertAlmostEqual(sum(ink[1]) / 2, 185 + 3, delta=1e-6)
            self.assertAlmostEqual(ink[2][0] - ink[1][1], emit.WORD_GAP * size, delta=1e-6)
        html = emit.document("#eef1f6", [], [], [t], title="T", weights=[400])
        body = html.split("<body", 1)[1]
        self.assertEqual(body.count('class="w"'), 3)
        self.assertIn("Hello world ok", re.sub(r"<[^>]+>", "", body))

    def test_wordlike(self):
        self.assertTrue(textfit.wordlike("Assignments"))
        self.assertTrue(textfit.wordlike("12:30"))
        self.assertFalse(textfit.wordlike("eg"))

    def test_document_keeps_text_live(self):
        card = segment.Container((10, 10, 210, 110), segment.Fill("solid", (255, 255, 255)),
                                 (8.0,) * 4)
        text = emit.Text(runs=[("Hello", (0, 0, 0)), ("world", (200, 0, 0))], x=20, baseline=40,
                         weight=700, size=18, ascent=16, box=(20, 26, 100, 44))
        html = emit.document("#eef1f6", [card], [], [text], title="T", weights=[700])
        self.assertIn(">Hello", html)
        self.assertIn("world", html)
        self.assertIn("font-family:'IESans'", html.replace('"', "'"))
        self.assertNotIn("http://", html.split("<body", 1)[1])
        self.assertNotIn("https://", html.split("<body", 1)[1])


def chars_of(text, x=10.0, width=10.0, top=10.0, bottom=40.0):
    """Reader characters for `text`: one line-height box per non-space char."""
    out = []
    for ch in text:
        if not ch.isspace():
            out.append((ch, 0.99, (x, top, x + width, bottom)))
        x += width
    return out


class ReaderTests(unittest.TestCase):
    def test_split_line_drops_separators(self):
        # PP-OCRv6 reads "Torah • Guidance • Community" as "Torah·Guidance· Community".
        text = "Torah·Guidance· Community"
        words, separators = ocr.split_line(text, chars_of(text))
        self.assertEqual([w for w, _, _ in words], ["Torah", "Guidance", "Community"])
        self.assertEqual(len(separators), 2)
        self.assertEqual(words[0][2], (10.0, 10.0, 60.0, 40.0))       # T..h
        self.assertEqual(words[1][2][0], 70.0)                         # G, after the dot
        self.assertEqual(separators[0], (60.0, 10.0, 70.0, 40.0))

    def test_split_line_survives_misaligned_characters(self):
        words, separators = ocr.split_line("View All →", chars_of("ViewAll"))
        self.assertEqual([w for w, _, _ in words], ["View", "All"])
        self.assertEqual(separators, [])

    def test_snap_skips_button_rim_icon_and_separator(self):
        # White glyphs on a blue pill on a navy page, a house icon to the
        # left and a dot separator to the right. The reader's box is line
        # height and 2px off, so a wider search region crosses the pill's rim.
        img = np.full((90, 220, 3), (2, 33, 80), np.uint8)
        img[20:63, 5:215] = (24, 86, 178)
        white = (250, 250, 250)
        img[30:52, 14:36] = white                               # icon
        for x0, x1 in ((58, 60), (63, 72), (75, 84), (87, 94)):  # "l" then three letters
            img[34:49, x0:x1] = white
        img[40:44, 101:105] = white                             # separator dot
        img[34:49, 112:140] = white                             # next word
        box, dot, nxt = (62.0, 27.0, 96.0, 56.0), (98.0, 27.0, 108.0, 56.0), (110.0, 27.0, 142.0, 56.0)
        reach = ocr.REACH * (box[2] - box[0]) / 4
        self.assertEqual(ocr.snap(img, box, [dot, nxt], reach), (58, 34, 94, 49))
        bare = np.full((90, 220, 3), (2, 33, 80), np.uint8)
        bare[20:63, 5:215] = (24, 86, 178)
        bare[34:49, 63:72] = (40, 100, 190)                     # too faint to be text
        self.assertIsNone(ocr.snap(bare, box, [dot, nxt], reach))  # the rim is not ink

    @unittest.skipUnless(ocr.pp_available(), "needs rapidocr and onnxruntime")
    def test_pp_reader_splits_glued_separators(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (480, 120), (15, 23, 60))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((20, 30, 460, 90), radius=12, fill=(24, 86, 178))
        draw.text((40, 42), "Alpha · Beta · Gamma", font=ImageFont.load_default(size=28),
                  fill=(255, 255, 255))
        words = sorted(ocr.read_pp(np.asarray(img)), key=lambda w: w.box[0])
        self.assertEqual([w.text for w in words], ["Alpha", "Beta", "Gamma"])
        for w in words:                      # on the glyphs, not the pill
            self.assertGreater(w.box[1], 40)
            self.assertLess(w.box[3], 80)


def measured(text, box, color=(0, 0, 0)):
    word = ocr.Word(text, 90.0, box, "test")
    word.ink, word.color = box, color
    return word


class EvaluateTests(unittest.TestCase):
    def test_ciede2000_matches_published_pairs(self):
        # Sharma, Wu and Dalal (2005) test data, including the hue wrap-around.
        for a, b, want in [((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
                           ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0009), 7.1792),
                           ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0011), 7.2195),
                           ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
                           ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]:
            self.assertAlmostEqual(float(evaluate.ciede2000(a, b)), want, places=4)
        np.testing.assert_allclose(evaluate.lab([255, 255, 255]), [100, 0, 0], atol=1e-3)

    def test_text_match_pairs_repeats_by_place(self):
        ref = [measured("View", (100, 100, 140, 112)), measured("View", (200, 100, 240, 112)),
               measured("Total", (100, 300, 150, 312))]
        found = [measured("View", (202, 101, 242, 113), (40, 40, 40)),
                 measured("View", (101, 100, 141, 112)), measured("8", (100, 300, 110, 312))]
        got = evaluate.text_match(ref, found)
        self.assertEqual(got["text_pairs"], 2)                  # "8" is not "Total"
        self.assertAlmostEqual(got["text_offset_px"], 1.5)      # offsets 1 and 2, not 99 and 102
        self.assertAlmostEqual(got["text_matched_area"], 1920 / 2640, places=4)
        self.assertEqual(got["text_dice"], 1.0)
        grey = float(evaluate.ciede2000(evaluate.lab((0, 0, 0)), evaluate.lab((40, 40, 40))))
        self.assertAlmostEqual(got["text_color_de"], grey / 2, places=3)
        self.assertEqual(evaluate.text_match(ref, [])["text_pairs"], 0)


def _browser_ready():
    if shutil.which("tesseract") is None:
        return False
    try:
        from render import Browser
        Browser().close()
        return True
    except Exception:
        return False


@unittest.skipUnless(_browser_ready(), "needs headless Chrome and Tesseract")
class RoundTripTest(unittest.TestCase):
    """Render a known page, rebuild it from its screenshot, compare."""

    PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>{fonts}
    body{{margin:0;width:1536px;height:864px;background:#eef1f6;position:relative;overflow:hidden}}
    div,p{{position:absolute;margin:0}} p{{font-family:IESans;white-space:pre}}
    </style></head><body>
    <div style="left:0;top:0;width:1536px;height:72px;background:#0b1f3a"></div>
    <p style="left:40px;top:18px;font-weight:700;font-size:26px;color:#ffffff">Dashboard</p>
    <div style="left:60px;top:120px;width:520px;height:300px;background:#fff;border-radius:16px"></div>
    <p style="left:96px;top:150px;font-weight:700;font-size:32px;color:#111827">Weekly Progress</p>
    <p style="left:96px;top:212px;font-weight:400;font-size:20px;color:#374151">Lessons completed this week</p>
    <div style="left:640px;top:120px;width:300px;height:56px;background:#2563eb;border-radius:28px"></div>
    <p style="left:690px;top:134px;font-weight:700;font-size:22px;color:#ffffff">Continue learning</p>
    </body></html>"""

    def test_round_trip(self):
        from PIL import Image

        from build import build
        from render import Browser

        with tempfile.TemporaryDirectory() as tmp, Browser() as browser:
            design = Path(tmp) / "design.png"
            browser.load(self.PAGE.format(fonts=emit.font_faces([400, 700])))
            Image.fromarray(browser.capture()).save(design)
            html, report = build(design, None, "Round trip", holdout=True, browser=browser,
                                 log=lambda *_: None)
        self.assertLess(report["score"]["mae"], 4.0)
        self.assertLess(report["score"]["raster_coverage"], 0.05)
        for word in ("Dashboard", "Weekly", "Progress", "Lessons", "Continue", "learning"):
            self.assertIn(word, html)
        self.assertIn("engine test artifact", html)
        self.assertIn('name="robots" content="noindex"', html)


if __name__ == "__main__":
    unittest.main()
