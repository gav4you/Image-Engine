"""Tests for the image-to-website generator.

The unit tests use synthetic images and need numpy, OpenCV, SciPy, Pillow and
fontTools.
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
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import emit  # noqa: E402
import evaluate  # noqa: E402
import ocr  # noqa: E402
import segment  # noqa: E402
import textfit  # noqa: E402
import typeface  # noqa: E402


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

    def test_reach_edges_stays_on_an_edge_and_inside_its_card(self):
        # A thumbnail ending 3px above its card's bottom reaches it, and a
        # second call (with a patch edge 7px further down) leaves it there:
        # past the card it would be painted under the card's fill.
        card = segment.Container((273, 363, 723, 600), segment.Fill("solid", (252, 253, 254)))
        patch = segment.Container((250, 607, 1536, 700), segment.Fill("solid", (240, 240, 240)))
        once = segment.reach_edges([(285, 550, 418, 597)], [card, patch], (864, 1536))
        self.assertEqual(once, [(285, 550, 418, 600)])
        self.assertEqual(segment.reach_edges(once, [card, patch], (864, 1536)), once)

    def test_reach_edges_ignores_boxes_beside_the_raster(self):
        # A sliver 300px to the right whose top is 3px below the photo must not
        # stop it short of its own card, 6px below.
        card = segment.Container((285, 739, 430, 823), segment.Fill("solid", (251, 252, 254)))
        sliver = segment.Container((744, 736, 752, 813), segment.Fill("solid", (245, 247, 250)))
        out = segment.reach_edges([(282, 666, 435, 733)], [card, sliver], (864, 1536))
        self.assertEqual(out, [(282, 666, 435, 739)])

    def test_reach_edges_passes_cards_lying_on_the_photo(self):
        # White cards sit on the header photo and end at its 412th row; the
        # photo still runs on to the box below it, 5px further down.
        cards = [segment.Container((x, 292, x + 168, 412), segment.Fill("solid", (250, 250, 252)))
                 for x in (280, 457, 635)]
        body = segment.Container((250, 417, 1536, 864), segment.Fill("solid", (247, 248, 250)))
        out = segment.reach_edges([(250, 72, 1536, 412)], cards + [body], (864, 1536))
        self.assertEqual(out, [(250, 72, 1536, 417)])


class BoxTests(unittest.TestCase):
    """Boxes that used to be split, merged, missed or painted twice."""

    PAGE = (248, 249, 252)

    def analyze(self, img, glyphs=None):
        roots, page, _ = segment.analyze_plate(img, glyphs)
        return list(emit.walk(roots)), page

    def near(self, found, box, tol=2):
        return [c for c in found if max(abs(a - b) for a, b in zip(c.box, box)) <= tol]

    def assertBox(self, found, box, tol=2):
        hits = self.near(found, box, tol)
        self.assertEqual(len(hits), 1, f"{box} among {[c.box for c in found]}")
        return hits[0]

    def gradient(self, img, box, radius, left, right):
        x0, y0, x1, y1 = box
        t = np.linspace(0, 1, x1 - x0)[None, :, None]
        fill = np.broadcast_to((1 - t) * np.array(left) + t * np.array(right), (y1 - y0, x1 - x0, 3))
        mask = segment.round_rect_mask(y1 - y0, x1 - x0, (radius,) * 4)
        img[y0:y1, x0:x1][mask] = fill.round().astype(np.uint8)[mask]

    def test_a_gradient_button_stays_one_box(self):
        img = canvas((7, 26, 56))
        box = (20, 100, 228, 148)
        self.gradient(img, box, 12, (20, 60, 190), (70, 150, 255))
        found, _ = self.analyze(img)
        button = self.assertBox(found, box)
        self.assertEqual(button.fill.kind, "linear")
        inside = [c for c in found if c is not button and segment.overlap(c.box, box) > 0.1]
        self.assertEqual(inside, [])

    def test_the_result_does_not_depend_on_a_random_seed(self):
        rng = np.random.default_rng(3)
        img = canvas()
        self.gradient(img, (100, 100, 700, 400), 16, (255, 255, 255), (205, 220, 250))
        self.gradient(img, (800, 100, 1400, 400), 16, (40, 60, 120), (120, 90, 200))
        img = np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
        seen = []
        for seed in (0, 1, 7):
            cv2.setRNGSeed(seed)
            seen.append([(c.box, c.fill.css()) for c in self.analyze(img)[0]])
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], seen[2])
        self.assertBox(self.analyze(img)[0], (100, 100, 700, 400))

    def test_white_fields_on_white_show_by_their_border(self):
        img = canvas((255, 255, 255))
        fields = [(100, y, 500, y + 40) for y in (100, 160, 220)]
        for x0, y0, x1, y1 in fields:
            paint_round_rect(img, (x0, y0, x1, y1), 5, (206, 212, 218))
            paint_round_rect(img, (x0 + 1, y0 + 1, x1 - 1, y1 - 1), 4, (255, 255, 255))
        found, _ = self.analyze(img)
        for f in fields:
            self.assertEqual(self.assertBox(found, f, 1).border, (1, (206.0, 212.0, 218.0)))

    def test_an_outlined_button_keeps_its_dark_line(self):
        img = canvas((255, 255, 255))
        paint_round_rect(img, (200, 200, 324, 238), 6, (33, 37, 41))
        paint_round_rect(img, (201, 201, 323, 237), 5, (255, 255, 255))
        found, _ = self.analyze(img)
        self.assertEqual(self.assertBox(found, (200, 200, 324, 238), 1).border, (1, (33.0, 37.0, 41.0)))

    def test_a_card_cut_off_by_the_picture_is_found(self):
        img = canvas()
        paint_round_rect(img, (100, 700, 500, 900 - 36), 0, (223, 226, 230))
        img[701:864, 101:499] = (255, 255, 255)
        found, _ = self.analyze(img)
        self.assertBox(found, (100, 700, 500, 864))

    def test_a_card_cut_off_by_the_picture_has_no_border_there(self):
        img = canvas()
        img[700:864, 100:500] = (203, 206, 210)
        img[701:864, 101:499] = (255, 255, 255)
        found, _ = self.analyze(img)
        card = self.assertBox(found, (100, 700, 500, 864))
        self.assertEqual(card.border, (1, (203.0, 206.0, 210.0)))
        self.assertEqual(card.sides, {"bottom": (0, card.border[1])})

    def test_corners_are_as_round_as_drawn(self):
        for size, radius in ((48, 8), (48, 12), (30, 15), (120, 6)):
            with self.subTest(size=size, radius=radius):
                img = canvas((255, 255, 255))
                box = (300, 300, 300 + size, 300 + size)
                big = np.zeros((size * 8, size * 8), np.uint8)
                big[segment.round_rect_mask(size * 8, size * 8, (radius * 8,) * 4)] = 255
                share = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)[..., None] / 255
                img[300:300 + size, 300:300 + size] = (255 + share * (np.array((37, 99, 235)) - 255)).round()
                found, _ = self.analyze(img)
                for r in self.assertBox(found, box, 1).radius:
                    self.assertAlmostEqual(r, radius, delta=1)

    def test_a_line_between_two_strips_does_not_show_the_page(self):
        img = canvas((245, 247, 251))
        img[:, :252] = (26, 32, 44)
        img[56, :252] = (39, 45, 57)
        found, page = self.analyze(img)
        from render import Browser
        with Browser() as b:
            out = b.render(emit.document(page.css(), [c for c in found if c.parent is None], [], [], weights=[400]))
        self.assertLess(np.abs(out[50:62, 4:248].astype(int) - img[50:62, 4:248]).max(), 16)

    def test_a_table_keeps_the_thick_line_under_its_header(self):
        line = (222, 226, 230)
        img = canvas((255, 255, 255))
        rows, cols = (200, 252, 303, 353, 403), (200, 400, 560, 800)
        img[200:404, 200:801] = line
        for y0, y1 in zip(rows, rows[1:]):
            for x0, x1 in zip(cols, cols[1:]):
                img[y0 + (3 if y0 == 252 else 1):y1, x0 + 1:x1] = (255, 255, 255)
        roots, page, _ = segment.analyze_plate(img)
        from render import Browser
        with Browser() as b:
            out = b.render(emit.document(page.css(), roots, [], [], weights=[400]))
        self.assertLessEqual(np.abs(out.astype(int) - img).max(), 2)

    def test_a_dash_read_on_an_outline_does_not_open_it(self):
        # The reader took part of a search box's top line for a long dash.
        img = canvas((8, 28, 62))
        paint_round_rect(img, (300, 20, 900, 64), 12, (42, 61, 92))
        glyphs = np.zeros(img.shape[:2], bool)
        glyphs[18:22, 500:570] = True
        found, _ = self.analyze(img, glyphs)
        self.assertBox(found, (300, 20, 900, 64))

    def test_header_and_sidebar_survive_a_dark_photo_beside_them(self):
        # The sidebar's colour runs on into the photo, so all of it is one
        # surface that no single fill explains; the page must stay light.
        img = canvas((246, 249, 253))
        img[70:420, 250:] = np.linspace((9, 30, 62), (150, 110, 120), 1286)[None]
        img[70:420, 250:] = (img[70:420, 250:] * np.linspace(1, 1.6, 350)[:, None, None]).clip(0, 255)
        img[:70] = img[:, :250] = (9, 30, 62)
        for x in range(280, 1500, 310):
            for y in (400, 640):
                paint_round_rect(img, (x, y, x + 290, y + 210), 14, (255, 255, 255))
        found, page = self.analyze(img, np.zeros(img.shape[:2], bool))
        self.assertGreater(min(page.color), 230)
        self.assertBox(found, (0, 0, 250, 864), 3)

    def test_tags_in_a_row_stay_apart(self):
        img = canvas((255, 255, 255))
        tags = [(100, 100, 152, 124), (156, 100, 222, 124), (226, 100, 266, 124)]
        for t, colour in zip(tags, ((235, 235, 235), (235, 235, 235), (255, 56, 96))):
            paint_round_rect(img, t, 4, colour)
        found, _ = self.analyze(img)
        for t in tags:
            self.assertBox(found, t)
        self.assertEqual(self.near(found, (100, 100, 266, 124)), [])

    def test_a_progress_bar_is_one_track_with_its_filled_part(self):
        img = canvas((255, 255, 255))
        paint_round_rect(img, (100, 100, 400, 110), 5, (228, 232, 240))
        paint_round_rect(img, (100, 100, 220, 110), 5, (37, 99, 235))
        found, _ = self.analyze(img)
        self.assertBox(found, (100, 100, 400, 110))
        self.assertBox(found, (100, 100, 220, 110), 3)

    def test_a_small_badge_is_found(self):
        img = canvas((255, 255, 255))
        paint_round_rect(img, (300, 300, 336, 318), 9, (220, 252, 231))
        found, _ = self.analyze(img)
        self.assertBox(found, (300, 300, 336, 318))

    def test_faint_traces_of_text_do_not_cut_a_button(self):
        # Where text was painted over, the fill is a little off.
        img = canvas((255, 255, 255))
        paint_round_rect(img, (100, 100, 300, 140), 8, (37, 99, 235))
        glyphs = np.zeros(img.shape[:2], bool)
        glyphs[108:132, 130:270] = True
        rng = np.random.default_rng(5)
        traces = cv2.GaussianBlur(rng.normal(0, 60, (24, 140)).astype(np.float32), (0, 0), 2.5)
        img[108:132, 130:270] = np.clip(img[108:132, 130:270] + traces[..., None], 0, 255)
        img[104:136, 196:204] = (60, 118, 240)
        glyphs[104:136, 194:206] = True
        found, _ = self.analyze(img, glyphs)
        self.assertBox(found, (100, 100, 300, 140))

    def test_header_and_sidebar_meet(self):
        # They touch in one colour, as an L, and the page fills the corner.
        img = canvas()
        img[:70] = img[:, :250] = (9, 30, 62)
        roots, page, _ = segment.analyze_plate(img)
        from render import Browser
        with Browser() as b:
            out = b.render(emit.document(page.css(), roots, [], [], weights=[400]))
        self.assertLess(np.abs(out.astype(int) - img).max(axis=2)[:, :].mean(), 0.5)

    def test_a_button_with_an_icon_half_is_the_button_and_the_half(self):
        img = canvas((255, 255, 255))
        box = (200, 200, 420, 238)
        paint_round_rect(img, box, 5, (28, 200, 138))
        img[200:238, 205:240] = (23, 166, 115)
        img[205:233, 200:205] = (23, 166, 115)
        found, _ = self.analyze(img)
        button = self.assertBox(found, box)
        self.assertEqual(button.fill.css(), "#1cc88a")
        self.assertBox(found, (200, 200, 240, 238))
        self.assertEqual(self.near(found, (240, 200, 420, 238)), [])

    def test_a_card_keeps_the_border_around_its_header(self):
        img = canvas(self.PAGE)
        line = (227, 230, 240)
        paint_round_rect(img, (300, 200, 900, 500), 6, line)
        paint_round_rect(img, (301, 201, 899, 499), 5, (255, 255, 255))
        img[205:250, 301:899] = (240, 242, 248)
        img[201:205, 305:895] = (240, 242, 248)
        img[250, 301:899] = line
        found, _ = self.analyze(img)
        self.assertIsNotNone(self.assertBox(found, (300, 200, 900, 500), 1).border)
        header = [c for c in found if c.kind == "box" and abs(c.box[1] - 201) <= 1 and abs(c.box[3] - 250) <= 2]
        self.assertEqual(len(header), 1)
        self.assertIsNone(header[0].border)

    def test_one_coloured_side_is_a_border_of_that_side(self):
        img = canvas(self.PAGE)
        img[200:300, 300:600] = (255, 255, 255)
        img[200:300, 300:304] = (78, 115, 223)
        found, _ = self.analyze(img)
        card = self.assertBox(found, (300, 200, 600, 300))
        self.assertIsNone(card.border)
        self.assertEqual(card.sides, {"left": (4, (78.0, 115.0, 223.0))})
        self.assertIn("border-left:4px solid #4e73df", emit.document("#fff", [card], [], [], weights=[400]))

    def shadow(self, img, box, blur, alpha, y=0):
        x0, y0, x1, y1 = box
        dark = np.zeros(img.shape[:2], np.float32)
        dark[y0 + y:y1 + y, x0:x1] = alpha
        dark = cv2.GaussianBlur(dark, (0, 0), blur / 2)[..., None]
        img[:] = (img * (1 - dark)).round().astype(np.uint8)
        img[y0:y1, x0:x1] = (255, 255, 255)

    def test_shadows_that_run_together_keep_their_strength(self):
        # Cards 24px apart: the page never shows its own colour between them.
        img = canvas(self.PAGE)
        for x in range(200, 1300, 324):
            self.shadow(img, (x, 300, x + 300, 420), 28, 0.12)
        found, page = self.analyze(img)
        self.assertEqual(page.css(), "#f8f9fc")
        card = self.assertBox(found, (524, 300, 824, 420))
        self.assertIsNotNone(card.shadow)
        self.assertGreater(card.shadow.alpha, 0.07)
        self.assertGreater(card.shadow.blur, 14)

    def test_a_sharp_line_is_not_a_shadow(self):
        img = canvas((255, 255, 255))
        for x in range(200, 800, 110):
            img[400:440, x:x + 108] = (250, 250, 252)
        img[400:440, 199:860:110] = (60, 70, 90)
        found, _ = self.analyze(img)
        self.assertEqual([c.box for c in found if c.shadow and c.shadow.alpha > 0.4], [])

    def test_the_page_colour_is_not_taken_from_a_photo(self):
        rng = np.random.default_rng(2)
        img = canvas()
        img[0:420] = cv2.GaussianBlur(rng.uniform(0, 90, (420, 1536, 3)).astype(np.float32), (0, 0), 30)
        for x in range(60, 1500, 300):
            paint_round_rect(img, (x, 440, x + 270, 850), 14, (255, 255, 255))
        _, page = self.analyze(img)
        self.assertGreater(min(page.color), 230)

    def test_a_photo_does_not_show_the_button_on_it(self):
        yy, xx = np.mgrid[0:864, 0:1536]
        img = np.stack([60 + xx // 20, 90 + yy // 12, 120 + xx // 30], axis=2).astype(np.uint8)
        photo = img.copy()
        box = (600, 300, 760, 350)
        paint_round_rect(img, box, 8, (238, 9, 121))
        button = segment.Container(box, segment.Fill("solid", (238, 9, 121)), (8.0,) * 4)
        cut = segment.cut_out(img, (0, 0, 1536, 864), [button])
        self.assertLess(np.abs(cut.astype(int) - photo).max(), 12)
        card = segment.Container((500, 200, 900, 500), segment.Fill("solid", (0, 0, 0)))
        inside = segment.cut_out(img, (600, 300, 760, 350), [card])
        self.assertTrue(np.array_equal(inside, img[300:350, 600:760]))      # its holder is no hole

    def test_an_icon_does_not_grow_to_fill_its_button(self):
        button = segment.Container((100, 100, 140, 122), segment.Fill("solid", (30, 30, 30)))
        wrong = np.zeros((864, 1536), bool)
        wrong[106:116, 106:134] = True
        icon = (106, 106, 134, 116)
        self.assertEqual(segment.reach_edges([icon], [button], (864, 1536), wrong=wrong), [icon])
        wrong[100:122, 100:140] = True
        self.assertEqual(segment.reach_edges([icon], [button], (864, 1536), wrong=wrong), [button.box])

    def test_a_small_box_on_a_card_over_a_photo_stays(self):
        fill = segment.Fill("solid", (255, 255, 255))
        card = segment.Container((300, 300, 700, 500), fill, traced=True)
        bar = segment.Container((320, 440, 520, 448), fill, traced=True, parent=card)
        patch = segment.Container((900, 100, 930, 130), fill)
        card.children = [bar]
        kept = segment.drop_inside_rasters([card, patch], [(0, 0, 1536, 600)])
        self.assertEqual([c.box for c in emit.walk(kept)], [card.box, bar.box])

    def shadowed(self, page, box, dy, blur, alpha, radius=8):
        """A white card with a soft shadow, as a browser draws `0 {dy}px {blur}px rgba(0,0,0,{alpha})`."""
        img = canvas(page)
        x0, y0, x1, y1 = box
        dark = np.zeros(img.shape[:2], np.float32)
        dark[y0 + dy:y1 + dy, x0:x1] = alpha
        dark = cv2.GaussianBlur(dark, (0, 0), blur / 2)[..., None]
        img[:] = (img * (1 - dark)).round().astype(np.uint8)
        paint_round_rect(img, box, radius, (255, 255, 255))
        return img

    def test_a_soft_shadow_is_not_the_edge_of_its_card(self):
        box = (500, 300, 900, 540)
        for page in ((255, 255, 255), (240, 242, 245)):
            for dy, blur, alpha in ((2, 8, 0.1), (1, 6, 0.25), (4, 16, 0.15)):
                with self.subTest(page=page, blur=blur):
                    found, _ = self.analyze(self.shadowed(page, box, dy, blur, alpha))
                    card = self.assertBox(found, box, 1)
                    self.assertIsNone(card.border)
                    self.assertIsNotNone(card.shadow)
                    self.assertEqual([c.box for c in found if c is not card and c.area < 400000], [])

    def test_a_shadow_is_not_a_second_box_around_its_card(self):
        c, flat = segment.Container, segment.Fill
        card, rim = (500, 300, 900, 540), (494, 292, 906, 548)
        img = self.shadowed((240, 242, 245), card, 4, 16, 0.15)
        kept = segment.add_outlined(img, [c(rim, flat("solid", (230, 232, 235)), (0,) * 4)],
                                    [c(card, flat("solid", (255, 255, 255)), (8,) * 4)])
        self.assertEqual([k.box for k in kept], [card])
        # A ring of one colour is a box of its own.
        img = canvas((240, 242, 245))
        paint_round_rect(img, rim, 12, (232, 234, 238))
        paint_round_rect(img, card, 8, (255, 255, 255))
        self.assertFalse(segment.halo(img, rim, card))

    def test_a_header_and_sidebar_close_to_the_page_colour_stay(self):
        for page, bar in (((255, 255, 255), (232, 234, 238)), ((18, 22, 34), (10, 12, 20)),
                          ((248, 249, 252), (234, 236, 240))):
            with self.subTest(page=page):
                img = canvas(page)
                img[:60] = bar
                img[:, :220] = bar
                paint_round_rect(img, (400, 200, 800, 400), 8, (120, 130, 250))
                found, _ = self.analyze(img)
                painted = sorted(found, key=lambda c: -c.area)
                for (x, y), colour in (((800, 30), bar), ((100, 500), bar), ((1000, 600), page)):
                    top = [c for c in painted if c.box[0] <= x < c.box[2] and c.box[1] <= y < c.box[3]][-1]
                    self.assertLessEqual(np.abs(np.array(top.fill.color) - colour).max(), 2, (x, y))

    def test_a_page_without_one_colour_is_no_error(self):
        img = np.random.default_rng(1).integers(0, 256, (864, 1536, 3), dtype=np.uint8)
        img[396:414, 396:464] = 255
        paint_round_rect(img, (400, 400, 460, 408), 4, (228, 232, 240))
        paint_round_rect(img, (400, 400, 430, 408), 4, (37, 99, 235))
        _, background = self.analyze(img)
        self.assertIsNone(background)

    def test_a_leak_through_a_neck_is_cut_only_along_an_edge(self):
        sub = np.ones((60, 200), bool)
        sub[:28, 99:101] = sub[31:, 99:101] = False      # two areas and a hole of three pixels between them
        flat = np.full((60, 200, 3), 100, np.uint8)
        two = flat.copy()
        two[:, 100:] = 140
        pieces = segment.split_component(two, sub)
        self.assertNotEqual(pieces[30, 20], pieces[30, 180])
        self.assertIsNone(segment.split_component(flat, sub))

    def test_many_cells_do_not_take_minutes(self):
        """Comparing every shape with every other took half a minute on a sheet of small cells."""
        calls = []
        real = segment.overlap
        img = canvas((255, 255, 255))
        img[::20] = img[:, ::20] = (200, 205, 210)
        with mock.patch.object(segment, "overlap", side_effect=lambda a, b: calls.append(1) or real(a, b)):
            shapes = segment.box_shapes(img)
        self.assertGreater(len(shapes), 1000)
        self.assertLess(len(calls), 20 * len(shapes))

    def test_a_picture_one_pixel_out_of_its_card_is_kept_whole(self):
        img = canvas((255, 255, 255))
        box = (150, 99, 250, 105)
        img[99:105, 150:250] = np.random.default_rng(0).integers(0, 255, (6, 100, 3))
        card = segment.Container((100, 100, 300, 200), segment.Fill("solid", (250, 250, 250)), (0,) * 4)
        np.testing.assert_array_equal(segment.cut_out(img, box, [card]), img[99:105, 150:250])

    def test_a_line_around_the_whole_page_is_kept(self):
        """What the frame holds is no single surface: photos and cards lie in it."""
        img = canvas((0, 0, 0))
        frame = (10, 12, 1526, 852)
        paint_round_rect(img, frame, 40, (209, 160, 46))
        paint_round_rect(img, (12, 14, 1524, 850), 38, (0, 0, 0))
        img[116:118, 12:1524] = (209, 160, 46)
        photo = np.random.default_rng(0).integers(60, 255, (600, 500, 3))
        img[180:780, 60:560] = photo
        found, _ = self.analyze(img)
        box = self.assertBox(found, frame)
        self.assertEqual(box.border[0], 2)
        self.assertLess(np.abs(np.array(box.border[1]) - (209, 160, 46)).max(), 3)
        self.assertFalse(segment.cover([box], img.shape).any())
        self.assertTrue(segment.cover([segment.Container((0, 0, 9, 9), box.fill, (0,) * 4)], img.shape)[4, 4])

    def test_a_soft_sky_belongs_to_the_photo(self):
        """Clouds have no texture and no fill comes close to them. Left out, they turned into one flat colour."""
        page = (249, 234, 214)
        img = canvas(page)
        x = np.arange(1536)[None, :]
        y = np.arange(300)[:, None]
        wave = 45 + 25 * np.sin(x / 90) * np.cos(y / 45)
        img[:300] = (np.array(page) - wave[..., None]).round().astype(np.uint8)
        band = np.zeros(img.shape[:2], bool)
        render = canvas(page)
        self.assertEqual(segment.raster_regions(img, render, band=band, covered=band), [(0, 0, 1536, 301)])
        # A flat area of another colour is a box, not a picture.
        img[:300] = (200, 190, 170)
        self.assertFalse(segment.cloudy(img, np.s_[0:300, 0:1536], np.ones((300, 1536), bool)))

    def test_a_child_is_placed_inside_the_thicker_side_of_a_border(self):
        def box(b, **kw):
            return segment.Container(b, segment.Fill("solid", (255, 255, 255)), (0,) * 4, **kw)
        parent = box((300, 200, 700, 500), border=(1, (0, 0, 0)), sides={"top": (3, (0, 0, 0)), "left": (0, (0, 0, 0))})
        self.assertEqual(emit.origin(parent), (300, 203))
        self.assertEqual(emit.origin(box((300, 200, 700, 500), sides={"left": (4, (0, 0, 0))})), (304, 200))


class GrowRastersTests(unittest.TestCase):
    """A photo (0, 0, 400, 100) on a 400x300 page, with a fade below it."""

    PAGE, FADE, CARD = (248, 249, 251), (205, 208, 220), (252, 253, 254)
    PHOTO = (0, 0, 400, 100)

    def scene(self, fade, cards, size=(300, 400)):
        """The plate (page, fade, cards) and the render, which lacks the fade."""
        render = canvas(self.PAGE, size)
        plate = render.copy()
        x0, y0, x1, y1 = fade
        plate[y0:y1, x0:x1] = self.FADE
        for x0, y0, x1, y1 in cards:
            plate[y0:y1, x0:x1] = render[y0:y1, x0:x1] = self.CARD
        return plate, render, [segment.Container(c, segment.Fill("solid", self.CARD)) for c in cards]

    def grow(self, box, plate, render, containers, glyphs=None):
        return segment.grow_rasters([box], containers, plate, render, glyphs)[0]

    def test_fade_under_a_row_of_cards_joins_the_photo(self):
        # The cards already lie on the photo, so its fade shows only between
        # them. The photo takes the fade over and stops where the fade ends.
        cards = [(x, 80, x + 90, 180) for x in (20, 150, 280)]
        plate, render, containers = self.scene((0, 100, 400, 140), cards)
        self.assertEqual(self.grow(self.PHOTO, plate, render, containers), (0, 0, 400, 140))

    def test_crosses_rows_that_cards_almost_cover(self):
        # Between y=100 and 130 only 40 of 400 pixels are free: too few to
        # judge by, so the photo looks past the cards and finds more fade.
        cards = [(0, 80, 180, 130), (220, 80, 400, 130)]
        plate, render, containers = self.scene((0, 130, 400, 150), cards)
        self.assertEqual(self.grow(self.PHOTO, plate, render, containers), (0, 0, 400, 150))

    def test_pictures_on_cards_do_not_count(self):
        # The fade ends at y=120. The cards run on, and hold pictures that the
        # containers do not explain either; those belong to the cards.
        cards = [(x, 80, x + 100, 180) for x in (20, 150, 280)]
        plate, render, containers = self.scene((0, 100, 400, 120), cards)
        for x0, y0, x1, y1 in cards:
            plate[y0 + 10:y1 - 10, x0 + 5:x1 - 5] = (90, 120, 60)
        self.assertEqual(self.grow(self.PHOTO, plate, render, containers), (0, 0, 400, 120))

    def test_stops_after_its_reach(self):
        plate, render, containers = self.scene((0, 100, 400, 300), [])
        self.assertEqual(self.grow(self.PHOTO, plate, render, containers), (0, 0, 400, 164))

    def test_removed_text_on_a_card_does_not_pull_a_picture(self):
        # An icon above a label on a card. Inpainting leaves a smudge where
        # the letters were; growing over it would cover the live text.
        card, icon, label = (0, 0, 200, 200), (60, 30, 140, 90), (60, 90, 140, 110)
        plate, render, containers = self.scene((0, 0, 0, 0), [card])
        x0, y0, x1, y1 = label
        plate[y0:y1, x0:x1] = self.FADE
        glyphs = np.zeros(plate.shape[:2], bool)
        glyphs[y0:y1, x0:x1] = True
        self.assertEqual(self.grow(icon, plate, render, containers, glyphs), icon)
        # The same smudge counts when it is not known to be text.
        self.assertEqual(self.grow(icon, plate, render, containers), (60, 30, 140, 110))

    def test_solid_cards_ahead_stop_it_once_they_span_half(self):
        # The fade runs on between the cards below, which start at y=120.
        fade = (0, 100, 400, 150)
        wide = self.scene(fade, [(0, 120, 110, 220), (200, 120, 310, 220)])
        self.assertEqual(self.grow(self.PHOTO, *wide), (0, 0, 400, 120))
        narrow = self.scene(fade, [(0, 120, 80, 220), (200, 120, 280, 220)])
        self.assertEqual(self.grow(self.PHOTO, *narrow), (0, 0, 400, 150))

    def test_stays_inside_the_card_that_holds_it(self):
        plate, render, containers = self.scene((0, 0, 0, 0), [(40, 40, 240, 180)])
        plate[60:, :] = self.FADE
        self.assertEqual(self.grow((40, 60, 240, 150), plate, render, containers),
                         (40, 60, 240, 180))

    def test_stays_inside_the_smallest_card_that_holds_it(self):
        plate, render, containers = self.scene((0, 0, 0, 0), [(20, 20, 300, 280), (40, 40, 240, 180)])
        plate[60:, :] = self.FADE
        self.assertEqual(self.grow((40, 60, 240, 150), plate, render, containers),
                         (40, 60, 240, 180))

    def test_follows_a_faint_fade_but_not_noise(self):
        for step, bottom in ((16, 140), (8, 100)):
            with self.subTest(step=step):
                plate, render, containers = self.scene((0, 0, 0, 0), [])
                plate[100:140] = render[100:140] - step
                self.assertEqual(self.grow(self.PHOTO, plate, render, containers), (0, 0, 400, bottom))

    def test_needs_most_of_a_line(self):
        for width, bottom in ((240, 140), (160, 100)):
            with self.subTest(width=width):
                scene = self.scene((0, 100, width, 140), [])
                self.assertEqual(self.grow(self.PHOTO, *scene), (0, 0, 400, bottom))

    def test_the_rim_of_removed_text_does_not_count(self):
        # Inpainting smudges a little past the letters themselves.
        plate, render, containers = self.scene((60, 90, 140, 110), [])
        glyphs = np.zeros(plate.shape[:2], bool)
        glyphs[92:108, 62:138] = True
        icon = (60, 30, 140, 90)
        self.assertEqual(self.grow(icon, plate, render, containers, glyphs), icon)

    def test_every_side_grows_and_stops_alike(self):
        # The same fade and blocking cards, turned so that each side faces them.
        size = 400
        fade, cards = (100, 200, 300, 260), [(100, 230, 180, 330), (200, 230, 280, 330)]

        def turn(box, times):
            for _ in range(times):          # a quarter turn anticlockwise, as np.rot90
                x0, y0, x1, y1 = box
                box = (y0, size - x1, y1, size - x0)
            return box

        for side, times in (("bottom", 0), ("right", 1), ("top", 2), ("left", 3)):
            with self.subTest(side=side):
                scene = self.scene(turn(fade, times), [turn(c, times) for c in cards], (size, size))
                self.assertEqual(self.grow(turn((100, 100, 300, 200), times), *scene),
                                 turn((100, 100, 300, 230), times))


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
            for (dx, letter, drawn_size, dy), w in zip(emit.word_places(t), words):
                self.assertEqual((drawn_size, dy), (size, 0))   # no nudges yet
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

    def test_nudge_scales_a_word_about_its_centre_and_keeps_the_baseline(self):
        m = self.Metrics()
        words = [self.Word("Hello", (100, 10, 150, 30)), self.Word("world", (158, 10, 212, 30))]
        spans = textfit.word_spans(words, dict(x=100.0, size=20.0), 400, m)
        t = emit.Text(runs=[("Hello world", (0, 0, 0))], x=100.0, baseline=30, weight=400,
                      size=20.0, ascent=18, box=(100, 10, 212, 30), words=words, spans=spans,
                      em_ascent=0.9)
        plain = emit.word_places(t)
        t.nudges = [(0.5, -1, 1.0), (0.0, 0, 1.05)]
        moved = emit.word_places(t)
        self.assertAlmostEqual(moved[0][0], plain[0][0] + 0.5)
        self.assertEqual(moved[0][3], -1)

        def centre(pen, letter, size):         # the test metric: 2.5 em of ink, no overhang
            return pen + (size * 2.5 + letter * 4) / 2
        self.assertAlmostEqual(centre(*moved[1][:3]), centre(*plain[1][:3]), delta=1e-9)
        self.assertAlmostEqual(moved[1][2], 21.0)
        self.assertAlmostEqual(moved[1][1], plain[1][1] * 1.05)
        html = emit.document("#ffffff", [], [], [t], title="T", weights=[400])
        styles = re.findall(r'<span class="w" style="([^"]*)"', html)
        self.assertIn("top:-1px", styles[0])
        self.assertNotIn("font-size", styles[0])
        self.assertIn("font-size:21px", styles[1])
        self.assertIn("top:-1px", styles[1])   # baseline kept: 18 - round(0.9 * 21)

    def test_best_nudge_finds_a_subpixel_move(self):
        # Our glyphs sit 0.5px left of the design's and a pixel low.
        centres = np.arange(12, 190, 16.0)
        design = self.bars(centres, 3.0)
        ours = np.roll(self.bars(centres - 0.5, 3.0), 1, axis=0).astype(np.float32)
        under = np.full(design.shape + (3,), 255, np.float32)
        ink = np.array((20, 30, 60), np.float32)
        target = under * (1 - design[..., None]) + ink * design[..., None]
        now, (dx, dy, scale), err = textfit.best_nudge(ours, under, ink, target, 100.0, 18.0)
        self.assertAlmostEqual(dx, 0.5, delta=0.13)
        self.assertEqual((dy, scale), (-1, 1.0))
        self.assertLess(err, now / 4)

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


class NudgeWordsTests(unittest.TestCase):
    """nudge_words with a browser that draws each word as a soft blob."""

    WORDS = ((40, 30), (110, 30))         # blob centres; the design has them 1px further right

    class Browser:
        def __init__(self, outer, obeys):
            self.outer, self.obeys = outer, obeys

        def render(self, html):
            hidden = {textfit.HIDE_TEXT: (0, 1), textfit.HIDE_EVEN: (1,), textfit.HIDE_ODD: (0,)}
            gone = [i for css, words in hidden.items() if css in html for i in words]
            moves = [float(v) for v in re.search(r"moves=(\S+)", html).group(1).split(",")]
            return self.outer.frame([move * way for move, way in zip(moves, self.obeys)], gone)

    def frame(self, moves, gone=()):
        yy, xx = np.mgrid[0:60, 0:160].astype(np.float32)
        ink = np.zeros((60, 160), np.float32)
        for i, ((cx, cy), dx) in enumerate(zip(self.WORDS, moves)):
            if i not in gone:
                ink += np.clip(7 - np.hypot(xx - cx - dx, yy - cy), 0, 1)
        return (255 * (1 - ink[..., None].repeat(3, axis=2))).round().astype(np.uint8)

    def nudge(self, obeys, rounds=2):
        class Word:
            def __init__(self, ink):
                self.ink = ink
        text = emit.Text([("one two", (0, 0, 0))], 30.0, 36.0, 400, 14.0,
                         words=[Word((cx - 8, cy - 8, cx + 9, cy + 9)) for cx, cy in self.WORDS])

        def html(texts):
            return "moves=%s </head>" % ",".join(str(n[0]) for n in texts[0].nudges)
        _, history, kept = textfit.nudge_words(self.Browser(self, obeys), html,
                                               self.frame((1, 1)), [text], rounds)
        return text.nudges, history, kept

    def test_words_move_onto_the_design(self):
        nudges, history, kept = self.nudge((1, 1))
        for dx, dy, scale in nudges:
            self.assertAlmostEqual(dx, 1.0, delta=0.13)
            self.assertEqual(dy, 0)
        self.assertLess(history[-1], 0.2 * history[0])
        self.assertEqual(kept, 2)

    def test_a_word_moved_in_two_rounds_counts_once(self):
        # The page moves words only half as far as asked, so a second round follows.
        nudges, _, kept = self.nudge((0.5, 0.5))
        self.assertGreater(nudges[0][0], 1.3)
        self.assertEqual(kept, 2)

    def test_a_move_the_real_page_does_not_confirm_is_taken_back(self):
        # The page moves the second word the wrong way.
        nudges, history, kept = self.nudge((1, -1), rounds=1)
        self.assertAlmostEqual(nudges[0][0], 1.0, delta=0.13)
        self.assertEqual(nudges[1], (0.0, 0, 1.0))
        self.assertEqual(kept, 1)
        self.assertLess(history[-1], history[0])


class GlyphMaskTests(unittest.TestCase):
    def test_glyph_mask_takes_whole_glyphs_the_box_holds(self):
        img = canvas((255, 255, 255), (40, 80))
        img[10:20, 10:30] = (30, 30, 30)       # the word, its OCR box ending at the baseline
        img[20:23, 28:30] = (30, 30, 30)       # a comma tail reaching 3px below the box
        img[24, :] = (30, 30, 30)              # a rule running under the whole line
        img[17:20, 31:34] = (30, 30, 30)       # a period the reader left out of the word
        word = ocr.Word("Torah,", 90.0, (10, 10, 30, 20), "test")
        full = ocr.measure(word, img)
        self.assertTrue(full[22, 28])
        self.assertFalse(full[24, 20])
        self.assertFalse(full[18, 31:34].any())   # left whole in the plate, not cut as a sliver
        self.assertTrue((ocr.glyph_mask([word], img.shape) == full).all())


class ReaderTests(unittest.TestCase):
    def test_ampersand_counts_only_between_words_of_its_line(self):
        torah = ocr.Word("Torah", 93, (420, 487, 462, 501), "gray")
        character = ocr.Word("Character", 93, (484, 487, 562, 502), "gray")
        amp = ocr.Word("&", 93, (468, 487, 479, 501), "gray")
        self.assertTrue(ocr.between_words(amp, [torah, character]))
        self.assertFalse(ocr.between_words(amp, [torah]))                # nothing on its right
        icon = ocr.Word("&", 92, (440, 470, 484, 511), "gray")           # a 41px icon
        self.assertFalse(ocr.between_words(icon, [torah, character]))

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
        self.assertEqual(got["text_similarity"], 1.0)
        grey = float(evaluate.ciede2000(evaluate.lab((0, 0, 0)), evaluate.lab((40, 40, 40))))
        self.assertAlmostEqual(got["text_color_de"], grey / 2, places=3)
        self.assertEqual(evaluate.text_match(ref, [])["text_pairs"], 0)

    def test_text_match_leaves_a_word_unpaired_rather_than_shifting_others(self):
        # "Report" has only one allowed partner, which is another word's true
        # one. Forced to pair every word, the assignment shifted a chain of
        # words onto far partners; with the unpaired option it does not.
        ref = [measured("Report", (10, 100, 70, 112)),
               measured("Export", (150, 100, 210, 112))]
        found = [measured("Export", (151, 100, 211, 112)),
                 measured("Exports", (290, 100, 360, 112))]
        got = evaluate.text_match(ref, found)
        self.assertEqual(got["text_pairs"], 1)
        self.assertAlmostEqual(got["text_offset_px"], 1.0)

    def test_text_similarity_keeps_letter_order(self):
        # Sharing letters in another order is not likeness: these two once
        # paired 137px apart and moved the mean offset by 0.75px.
        self.assertLess(evaluate.text_similarity("Progress", "3of5courses"), 0.5)
        self.assertGreater(evaluate.text_similarity("Torah", "Torah,"), 0.9)
        self.assertEqual(evaluate.text_similarity("", ""), 1.0)


class TypefaceTests(unittest.TestCase):
    @staticmethod
    def template(coverage, origin=(0.0, 0.0)):
        support = np.ones(coverage.shape, np.float32)
        return typeface.Template("o", 400, coverage.astype(np.float32), support, origin, 3, 3.0)

    def test_trace_winds_outlines_for_truetype(self):
        # A ring: one clockwise outer contour and one anticlockwise hole (y up).
        yy, xx = np.mgrid[0:60, 0:60]
        r = np.hypot(yy - 29.5, xx - 29.5)
        ring = ((r <= 20) & (r >= 10)).astype(np.float32)
        contours = typeface.trace(self.template(ring), ring)
        self.assertEqual(len(contours), 2)
        areas = sorted(0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
                       for p in contours)
        self.assertLess(areas[0], 0)          # outer: clockwise
        self.assertGreater(areas[1], 0)       # hole: anticlockwise
        self.assertLess(abs(areas[0]) * 0.2, areas[1])

    def test_trace_drops_ink_lying_beside_the_glyph(self):
        # The average holds the glyph and, apart from it, a neighbour's stroke.
        cov = np.zeros((60, 100), np.float32)
        cov[10:50, 10:30] = 1.0               # the letter
        cov[10:50, 80:90] = 1.0               # a neighbour's stem, 50 cells away
        region = np.zeros_like(cov)
        region[12:48, 12:28] = 1.0            # where IESans draws the letter
        contours = typeface.trace(self.template(cov), region)
        self.assertEqual(len(contours), 1)
        self.assertLess(max(p[:, 0].max() for p in contours), 40 * typeface.CELL)

    def test_glyph_mask_drops_slivers_and_specks_beside_the_glyph(self):
        # A stem, a sliver of the next letter cut off by the claim window and
        # a speck at the stem's foot: only the stem is the glyph.
        cov = np.zeros((60, 60), np.float32)
        cov[10:50, 20:30] = 1.0               # the letter
        cov[10:50, 33:35] = 1.0               # a neighbour's sliver, beside it
        cov[52, 26] = 1.0                     # a speck touching the letter's box
        region = np.zeros_like(cov)
        region[10:50, 20:31] = 1.0
        region[52:54, 25:28] = 1.0
        mask, reg = typeface.glyph_mask(self.template(cov), region)
        n = cv2.connectedComponents(mask.astype(np.uint8))[0] - 1
        self.assertEqual(n, 1)
        self.assertFalse(mask[:, 33 * 2:35 * 2].any())

    def test_aligned_lays_the_stock_glyph_on_the_ink(self):
        # The picture drew the letter 5 cells right and 2 down of where IESans would.
        region = np.zeros((60, 60), np.float32)
        region[15:45, 15:25] = 1.0
        ink = np.roll(np.roll(region, 5, axis=1), 2, axis=0)
        moved, down = typeface.aligned(region, ink, 10)
        self.assertEqual(down, 2)
        self.assertTrue(np.array_equal(moved > 0.5, ink > 0.5))

    def test_sound_rejects_another_character_or_a_split_one(self):
        reg = np.zeros((80, 80), bool)
        reg[10:70, 30:42] = True              # an "l"
        same = reg.copy()
        same[10:70, 42:44] = True             # bolder, same letter
        self.assertTrue(typeface.sound(same, reg))
        other = np.zeros_like(reg)
        other[30:42, 10:70] = True            # a bar across it: another shape
        self.assertFalse(typeface.sound(other, reg))
        split = reg.copy()
        split[38:42] = False                  # a stroke fell under half coverage
        self.assertFalse(typeface.sound(split, reg))

    def test_register_recovers_subpixel_offsets(self):
        # Three copies of a blob drawn 0.0, +0.5 and -0.25px from their pens.
        img = np.zeros((40, 200), np.float32)
        yy, xx = np.mgrid[0:40, 0:200]
        pens = [20.0, 80.0, 140.0]
        offsets = [0.0, 0.5, -0.25]
        for pen, off in zip(pens, offsets):
            img = np.maximum(img, np.clip(3.5 - np.hypot(xx + 0.5 - (pen + 6 + off), yy + 0.5 - 20), 0, 1))
        maps = {(0, 0, 0): (img, np.full(img.shape, 200.0, np.float32))}
        samples = [typeface.Sample("o", 400, 20.0, pen, 26.0, (0, 0, 0), pen - 4, pen + 16)
                   for pen in pens]
        uu, vv, _ = typeface.grid((0, 0, 1200, 1200), 32)
        kept = typeface.register(samples, maps, uu, vv, 2000)
        self.assertEqual(len(kept), 3)
        got = [s.shift[0] for s in samples]
        for (a, b), (c, d) in zip(zip(got, got[1:]), zip(offsets, offsets[1:])):
            self.assertAlmostEqual(b - a, d - c, delta=0.13)

    def test_build_font_replaces_an_outline_and_keeps_metrics(self):
        import io

        from fontTools.ttLib import TTFont
        face = typeface.Face(400)
        square = [np.array([[100.0, 0.0], [100.0, 900.0], [900.0, 900.0], [900.0, 0.0]])]
        data = typeface.build_font(face, {"o": square})
        font = TTFont(io.BytesIO(data))
        name = face.cmap[ord("o")]
        glyph = font["glyf"][name]
        self.assertEqual((glyph.xMin, glyph.yMin, glyph.xMax, glyph.yMax), (100, 0, 900, 900))
        self.assertEqual(font["hmtx"][name][0], face.font["hmtx"][name][0])
        self.assertEqual(font["hmtx"][name][1], 100)
        self.assertNotIn("fpgm", font)
        self.assertIn("IEPage", font["name"].getDebugName(1))


class RebuildTests(unittest.TestCase):
    """typeface.rebuild on letters drawn into a white picture, without a browser."""

    SIZE, BASE, STEP = 40, 60, 60         # px: text size, baseline, distance between letters

    def rebuild(self, letters):
        """`letters`: (character the page has, function that draws the design's ink)."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        face = typeface.Face(400)
        font = ImageFont.truetype(io.BytesIO(face.ttf), self.SIZE)
        picture = Image.new("L", (self.STEP * (len(letters) + 1), 90), 0)
        nodes = []
        for i, (char, paint) in enumerate(letters):
            pen = self.STEP * i + 30
            paint(ImageDraw.Draw(picture), pen, font)
            nodes.append(dict(size=self.SIZE, weight=400, color=[0, 0, 0], baseline=self.BASE,
                              chars=[[char, pen, pen + font.getlength(char)]]))
        ink = np.asarray(picture)[..., None].repeat(3, axis=2)

        class Browser:
            def fresh(self): pass                       # noqa: E704
            def load(self, html): pass                  # noqa: E704
            def evaluate(self, js): return nodes        # noqa: E704
        fonts, report = typeface.rebuild(Browser(), "", 255 - ink, np.full_like(ink, 255))
        return "".join(report["replaced"].get("400", "")), report["rejected"], fonts

    def letter(self, char, up=0):
        return lambda d, pen, font: d.text((pen, self.BASE - up), char, font=font, fill=255, anchor="ls")

    def stem(self, wide=1.0, gap=0):
        """An "l", its stem `wide` times as wide about its centre, with a gap across it."""
        def paint(d, pen, font):
            x0, y0, x1, y1 = typeface.Face(400).box("l")
            k = self.SIZE / 2000
            c, half = pen + (x0 + x1) / 2 * k, (x1 - x0) / 2 * k * wide
            # Drawn at 8 times the size, for edges between pixels.
            from PIL import Image
            w, h = d.im.size
            big = np.zeros((h * 8, 40 * 8), np.uint8)
            left = int(c) - 20
            big[round((self.BASE - y1 * k) * 8):round((self.BASE - y0 * k) * 8),
                round((c - half - left) * 8):round((c + half - left) * 8)] = 255
            middle = self.BASE * 8 - round((y0 + y1) / 2 * k * 8)
            big[middle - gap * 4:middle + gap * 4] = 0
            small = Image.fromarray(cv2.resize(big, (40, h), interpolation=cv2.INTER_AREA))
            d.bitmap((left, 0), small, fill=255)
        return paint

    def test_letters_of_the_design_replace_the_stock_ones(self):
        replaced, rejected, fonts = self.rebuild([(c, self.letter(c)) for c in "aln,"])
        self.assertEqual((replaced, rejected), (",aln", []))
        self.assertEqual(list(fonts), [400])

    def test_a_character_off_its_baseline_keeps_the_stock_glyph(self):
        # Ink that fits a comma but floats 5px up is part of another letter.
        self.assertEqual(self.rebuild([(",", self.letter(",", up=1))])[:2], (",", []))
        self.assertEqual(self.rebuild([(",", self.letter(",", up=5))])[:2], ("", [",400"]))

    def test_a_broken_letter_keeps_the_stock_glyph(self):
        self.assertEqual(self.rebuild([("l", self.stem())])[:2], ("l", []))
        self.assertEqual(self.rebuild([("l", self.stem(gap=3))])[:2], ("", ["l400"]))

    def test_a_letter_under_half_as_heavy_keeps_the_stock_glyph(self):
        self.assertEqual(self.rebuild([("l", self.stem(0.6))])[:2], ("l", []))
        self.assertEqual(self.rebuild([("l", self.stem(0.47))])[:2], ("", ["l400"]))

    def test_two_samples_that_disagree_keep_the_stock_glyph(self):
        same = [("l", self.stem(1.8)), ("l", self.stem(1.8))]
        self.assertEqual(self.rebuild(same)[:2], ("l", []))
        self.assertEqual(self.rebuild([("l", self.stem(0.7)), same[0]])[:2], ("", ["l400"]))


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

    def test_pictures_settle_after_they_grow(self):
        """A wide photo fades out behind a row of cards (as on the Student page).

        Growing over the fade, it runs into a small picture lying there and
        covers the flat pieces of fade between the cards. They must end up as
        one picture with nothing left of the pieces.
        """

        from PIL import Image

        from build import build
        from render import Browser

        rng = np.random.default_rng(0)

        def noise(box, cell):
            x0, y0, x1, y1 = box
            small = rng.uniform(20, 200, ((y1 - y0) // cell, (x1 - x0) // cell, 3)).astype(np.float32)
            return cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST).astype(np.uint8)

        photo, small, other = (0, 500, 1536, 640), (0, 655, 60, 685), (700, 260, 1000, 400)
        # Stands in for a flat strip that patch_containers found below `other`,
        # 5px away: the picture must reach it, or the page shows in between.
        patch = segment.Container((700, 405, 1000, 480), segment.Fill("solid", (238, 241, 246)),
                                  kind="patch")
        with tempfile.TemporaryDirectory() as tmp, Browser() as browser:
            browser.load(self.PAGE.format(fonts=emit.font_faces([400, 700])))
            design = browser.capture().copy()
            for y in range(640, 690):
                t = (y - 640) / 50
                design[y] = (1 - t) * np.array([150, 165, 190]) + t * np.array([205, 212, 226])
            for box, cell in ((photo, 10), (small, 1), (other, 10)):
                x0, y0, x1, y1 = box
                design[y0:y1, x0:x1] = noise(box, cell)
            for x in range(60, 1500, 240):
                paint_round_rect(design, (x, 610, x + 190, 800), 14, (255, 255, 255))
            path = Path(tmp) / "design.png"
            Image.fromarray(design).save(path)
            with mock.patch.object(segment, "patch_containers", return_value=[patch]):
                _, report = build(path, None, browser=browser, log=lambda *_: None)

        low = [b for b in report["raster_boxes"] if b[3] > 500]
        self.assertEqual(len(low), 1, low)
        x0, y0, x1, y1 = low[0]
        self.assertEqual((x0, x1), (0, 1536))
        self.assertLess(abs(y0 - 500), 3)
        self.assertLess(abs(y1 - 690), 5)

        def walk(nodes):
            for n in nodes:
                yield n["box"]
                yield from walk(n["children"])
        boxes = list(walk(report["container_tree"]))
        self.assertGreaterEqual(sum(b[1] > 600 and b[3] > 790 for b in boxes), 6)   # the cards stay
        pieces = [b for b in boxes if b[1] >= y0 and b[3] <= y1 and b[2] - b[0] < 60]
        self.assertEqual(pieces, [])
        self.assertEqual([b[3] for b in report["raster_boxes"] if 690 < b[0] < 710 and b[3] > 390], [405])


if __name__ == "__main__":
    unittest.main()
