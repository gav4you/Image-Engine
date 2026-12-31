"""Tests for the image-to-website generator.

The unit tests use synthetic images and need numpy, OpenCV, SciPy, Pillow and
fontTools.
The round-trip test renders a small known page in headless Chrome, feeds the
screenshot to the generator and checks the rebuilt page; it is skipped when no
browser, Tesseract or text-reader is available.

    python -m unittest discover -s generator -v
"""
import re
import shutil
import sys
import tempfile
import time
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import again  # noqa: E402
import emit  # noqa: E402
import evaluate  # noqa: E402
import ocr  # noqa: E402
import rules  # noqa: E402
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

    def cast(self, img, box, radius, down=4, blur=12, dark=0.25):
        """A box in the colour of the page, with a soft shadow."""
        x0, y0, x1, y1 = box
        shade = np.zeros(img.shape[:2], np.float32)
        shade[y0 + down:y1 + down, x0:x1][segment.round_rect_mask(y1 - y0, x1 - x0, (radius,) * 4)] = dark
        shade = cv2.GaussianBlur(shade, (0, 0), blur / 2)[..., None]
        colour = tuple(int(v) for v in img[y0, x0])
        img[:] = (img * (1 - shade)).round().astype(np.uint8)
        paint_round_rect(img, box, radius, colour)

    def photo(self, h, w, seed=3, grain=3):
        """Neighbouring pixels all differ a little, and the picture has light and dark parts."""
        rng = np.random.default_rng(seed)
        coarse = cv2.resize(rng.integers(40, 200, (6, 9, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(coarse + rng.integers(-grain, grain + 1, (h, w, 3)), 0, 255).astype(np.uint8)

    def test_a_white_box_on_white_shows_by_its_shadow(self):
        for box, radius in (((200, 150, 700, 400), 12), ((900, 200, 1200, 260), 6), ((900, 500, 932, 516), 8)):
            img = canvas((255, 255, 255))
            self.cast(img, box, radius)
            found, _ = self.analyze(img)
            card = self.assertBox(found, box)
            self.assertLess(max(abs(r - radius) for r in card.radius), 4)
            self.assertIsNotNone(card.shadow)

    def test_a_card_that_a_line_divides_is_one_card(self):
        img = canvas(self.PAGE)
        img[:, :252] = (26, 35, 50)
        img[57:58, :252] = img[700:701, :252] = (39, 47, 62)
        found, _ = self.analyze(img)
        card = self.assertBox(found, (0, 0, 252, 864))
        parts = [c for c in card.children if c.clear]
        self.assertGreaterEqual(len(parts), 2, [c.box for c in found])
        emit.attach([card], [], [])
        self.assertIn("background:none", emit.container_html(parts[0], 1))

    def test_a_part_of_a_box_in_another_colour_is_painted(self):
        """It may have come under another box since it was found."""
        part = segment.Container((0, 0, 50, 20), segment.Fill("solid", (255, 255, 255)), clear=True)
        emit.attach([part], [], [])
        self.assertIn("background:#ffffff", emit.container_html(part, 0))
        part.parent = segment.Container((0, 0, 50, 90), segment.Fill("solid", (0, 0, 0)))
        self.assertIn("background:#ffffff", emit.container_html(part, 0))

    def test_tiles_with_a_narrow_gap_stay_apart(self):
        for gap in (2, 4, 6):
            img = canvas(self.PAGE)
            tiles = [(200, 100, 447, 220), (447 + gap, 100, 694 + gap, 220)]
            tiles += [(200, 300, 700, 400), (200, 400 + gap, 700, 500 + gap)]
            for x0, y0, x1, y1 in tiles:
                img[y0:y1, x0:x1] = (51, 65, 85)
            found, _ = self.analyze(img)
            for t in tiles:
                self.assertBox(found, t, 1)
            self.assertFalse(any(c.clear for c in found), gap)

    def disc(self, img, middle, radius, colour):
        """A circle with soft edges, as a browser draws it."""
        x, y = middle
        ys, xs = (np.mgrid[0:img.shape[0] * 8, 0:8 * 2 * radius] + 0.5) / 8
        share = ((xs - radius) ** 2 + (ys - y) ** 2 <= radius ** 2).astype(np.float32)
        share = cv2.resize(share, (2 * radius, img.shape[0]), interpolation=cv2.INTER_AREA)[..., None]
        part = img[:, x - radius:x + radius]
        part[:] = (part * (1 - share) + share * np.array(colour)).round().astype(np.uint8)

    def test_a_small_circle_on_a_line_is_a_box(self):
        img = canvas((255, 255, 255), size=(300, 1000))
        img[166:168, 250:950] = (239, 240, 243)
        for x in (426, 776):
            self.disc(img, (x, 167), 12, (230, 231, 235))
            self.disc(img, (x, 167), 10, (255, 255, 255))
        found, _ = self.analyze(img)
        for x in (426, 776):
            c = self.assertBox(found, (x - 12, 155, x + 12, 179), 1)
            self.assertGreaterEqual(min(c.radius), 11.5)             # round, not a square with round corners
            self.assertEqual(c.border[0], 2)

    def test_a_circle_does_not_shrink_when_its_sides_are_measured(self):
        img = canvas((255, 255, 255), size=(200, 200))
        self.disc(img, (100, 100), 40, (52, 73, 94))
        c = segment.Container((60, 60, 140, 140), segment.Fill("solid", (52, 73, 94)), (40.0,) * 4, traced=True)
        segment.settle_box(img, c)
        self.assertEqual(c.box, (60, 60, 140, 140))

    def pieces(self, img, boxes):
        roots, page, _ = segment.analyze_plate(img)
        return segment.photos(img, roots, boxes)

    def test_a_photo_found_in_pieces_is_one_photo(self):
        img = canvas((236, 239, 244))
        img[:480] = self.photo(480, 1536)
        img[100:380, 200:600] = img[100:380, 200:600] // 8 * 8                 # smoother there
        for x in (80, 560, 1040):                                              # cards over its lower edge
            paint_round_rect(img, (x, 400, x + 400, 700), 10, (255, 255, 255))
        (box, radius), = self.pieces(img, [(0, 0, 700, 300)])
        self.assertLessEqual(max(abs(a - b) for a, b in zip(box, (0, 0, 1536, 480))), 1)
        self.assertEqual(self.pieces(img, [(0, 0, 60, 60)]), [])               # hardly any of it looks like a picture
        self.assertEqual(self.pieces(img, [(0, 0, 1536, 478)]), [])            # it was found already

    def test_photos_side_by_side_are_not_one_photo(self):
        for gap in (4, 30):
            img = canvas((255, 255, 255))
            for i in range(3):
                x = 100 + i * (300 + gap)
                img[100:400, x:x + 300] = self.photo(300, 300, i)
            wide = 900 + 2 * gap
            for box, _ in self.pieces(img, [(100, 100, 300, 300), (500, 100, 700, 300)]):
                self.assertLess(box[2] - box[0], 0.7 * wide, (gap, box))

    def test_a_noisy_picture_says_nothing_about_photos(self):
        img = canvas((250, 250, 250))
        img[100:500, 200:900] = self.photo(400, 700)
        img = np.clip(img + np.random.default_rng(1).integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
        self.assertEqual(self.pieces(img, [(200, 100, 500, 500)]), [])

    def test_a_photo_takes_the_place_of_its_pieces(self):
        solid = segment.Fill("solid", (0, 0, 0))
        photo, button = (0, 0, 800, 400), segment.Container((100, 100, 250, 140), solid, traced=True)
        smooth = segment.Container((300, 0, 500, 200), solid)
        below = segment.Container((0, 420, 800, 600), solid)
        roots, boxes = segment.make_whole(segment.nest([smooth, button, below]), [(0, 0, 290, 401), (20, 500, 60, 540)],
                                          [(photo, (0.0,) * 4)])
        self.assertEqual({c.box for c in roots}, {button.box, below.box})
        self.assertEqual(sorted(boxes), sorted([photo, (20, 500, 60, 540)]))

    def test_the_page_below_a_large_photo_gives_the_page_its_colour(self):
        rest = segment.Container((0, 498, 1000, 800), segment.Fill("solid", (255, 255, 255)))
        rest.children = [segment.Container((50, 600, 200, 700), segment.Fill("solid", (9, 9, 9)), parent=rest)]
        grey, photo = segment.Fill("solid", (118, 118, 122)), [((0, 0, 1000, 500), (0.0,) * 4)]
        roots, page = segment.under_photo([rest], grey, photo, (1000, 800))
        self.assertEqual(([c.box for c in roots], roots[0].parent, page.color), ([(50, 600, 200, 700)], None, (255, 255, 255)))
        rest.box = (0, 498, 700, 800)
        self.assertEqual(segment.under_photo([rest], grey, photo, (1000, 800)), ([rest], grey))

    def test_a_photo_across_two_surfaces_stays_in_pieces(self):
        """As one picture it would lie behind both of them, and could not be seen."""
        img = canvas((255, 255, 255))
        img[:400] = (30, 41, 59)
        img[200:640, 240:1040] = self.photo(440, 800)
        pieces = [(240, 200, 1040, 400), (240, 400, 1040, 640)]
        self.assertEqual(self.pieces(img, pieces), [])
        img[:640] = img[-1]
        img[200:640, 240:1040] = self.photo(440, 800)
        self.assertEqual(len(self.pieces(img, [(240, 200, 700, 400)])), 1)     # the page alone is no edge under it

    def test_a_photo_is_round_only_where_all_its_corners_are(self):
        img = canvas((255, 255, 255))
        box = (240, 200, 1040, 640)
        img[200:640, 240:1040] = self.photo(440, 800)
        mask = np.ones((440, 800), bool)
        for found, kept in (((4.0, 7.0, 7.0, 262.0), 0.0), ((20.0, 21.0, 20.0, 19.0), 20.0), ((3.0,) * 4, 0.0)):
            with mock.patch.object(segment, "box_shapes", lambda plate: [(box, mask, found)]):
                (_, radius), = segment.photos(img, [], [(240, 200, 700, 600)])
            self.assertAlmostEqual(radius[0], kept)
            self.assertLess(max(radius), 25)

    def test_a_gap_between_two_photos_parts_them(self):
        img = canvas((255, 255, 255), size=(300, 604))
        under = np.zeros((300, 604), bool)
        img[:] = self.photo(300, 604)
        self.assertFalse(segment.parted(img, (0, 0, 604, 300), under))
        img[:, 300:304] = 255
        self.assertTrue(segment.parted(img, (0, 0, 604, 300), under))
        self.assertTrue(segment.parted(img.transpose(1, 0, 2), (0, 0, 300, 604), under.T))
        under[:, 290:314] = True                                               # a card lies there
        self.assertFalse(segment.parted(img, (0, 0, 604, 300), under))

    def test_a_photo_has_a_clear_edge_on_every_side(self):
        img, box, under = canvas((255, 255, 255), size=(400, 600)), (100, 100, 500, 300), np.zeros((400, 600), bool)
        img[100:300, 100:500] = self.photo(200, 400)
        self.assertTrue(segment.edges_show(img, box, under))
        self.assertFalse(segment.edges_show(img, (100, 100, 400, 300), under))
        self.assertFalse(segment.edges_show(img, (100, 140, 500, 300), under))
        self.assertTrue(segment.edges_show(img[100:], (100, 0, 500, 200), under[100:]))     # the picture's own edge

    def test_a_very_low_picture_has_no_photos(self):
        for size in ((2, 400), (400, 2), (5, 5)):
            self.assertEqual(segment.photos(self.photo(*size), [], []), [])

    def test_a_card_on_a_photo_keeps_its_own_pictures(self):
        card = segment.Container((100, 100, 400, 380), segment.Fill("solid", (255, 255, 255)), traced=True)
        photo, own, piece = (0, 0, 800, 400), (110, 110, 390, 250), (500, 50, 700, 300)
        _, boxes = segment.make_whole([card], [own, piece], [(photo, (0.0,) * 4)])
        self.assertEqual(sorted(boxes), sorted([photo, own]))

    def test_a_picture_that_held_a_photo_keeps_only_what_lies_beside_it(self):
        photo, wrong = (100, 100, 500, 300), np.zeros((400, 600), bool)
        wrong[100:300, 100:500] = wrong[320:330, 200:260] = True
        _, boxes = segment.make_whole([], [(80, 80, 520, 340)], [(photo, (0.0,) * 4)], wrong)
        self.assertEqual(sorted(boxes), sorted([photo, (200, 320, 260, 330)]))

    def test_what_lies_in_a_small_card_is_not_taken_for_the_card(self):
        """The card's shadow falls downwards, so its top hardly shows, and the tile in it does."""
        for ground in ((255, 255, 255), (241, 245, 249)):
            img = canvas(ground)
            card, tile = (200, 150, 434, 240), (216, 166, 418, 224)
            self.cast(img, card, 12, down=10, blur=15, dark=0.1)
            paint_round_rect(img, card, 12, (255, 255, 255))
            paint_round_rect(img, tile, 8, (37, 99, 235))
            found, _ = self.analyze(img)
            self.assertBox(found, tile, 1)
            for c in found:
                self.assertTrue(c.fill.color[2] - c.fill.color[0] < 60 or c.box == tile, (c.box, c.fill.color))

    def test_a_card_on_its_own_colour_begins_above_its_content(self):
        """Its shadow shows the sides and the bottom. The top can't be seen, but its content is as far from it as from the side."""
        img = canvas((255, 255, 255))
        card = (200, 150, 560, 450)
        self.cast(img, card, 12, down=10, blur=15, dark=0.1)
        paint_round_rect(img, (212, 162, 548, 230), 6, (190, 205, 235))
        found, _ = self.analyze(img)
        self.assertIsNotNone(self.assertBox(found, card).shadow)
        self.assertBox(found, (212, 162, 548, 230), 1)

    def test_a_round_card_with_lines_in_the_colour_of_the_page_is_one_card(self):
        img = canvas((229, 231, 235))
        card = (300, 100, 580, 440)
        paint_round_rect(img, card, 12, (255, 255, 255))
        for y in (177, 257, 337):
            img[y:y + 3, 300:580] = (229, 231, 235)
        found, _ = self.analyze(img)
        self.assertBox(found, card)
        for x in (700, 700 + 143):                          # and two tiles, each with its own corners
            paint_round_rect(img, (x, 100, x + 140, 300), 12, (255, 255, 255))
        found, _ = self.analyze(img)
        self.assertEqual(len(self.near(found, (700, 100, 983, 300), 3)), 0)
        self.assertBox(found, (700, 100, 840, 300))

    def test_a_shadow_does_not_move_a_side_off_its_step(self):
        img = canvas((250, 250, 250), size=(200, 400))
        img[50:104, 60:300] = (225, 225, 225)               # a hard line in the shadow, below the button
        img[50:100, 60:300] = (25, 118, 210)
        button = segment.Container((60, 50, 300, 100), segment.Fill("solid", (25, 118, 210)), (4.0,) * 4)
        found = segment.add_shadowed(img, [button], [((60, 50, 300, 104), 4)])
        self.assertEqual([c.box for c in found], [(60, 50, 300, 100)])
        button.box, button.settled = (60, 50, 300, 103), False
        found = segment.add_shadowed(img, [button], [((60, 50, 300, 100), 4)])
        self.assertEqual([c.box for c in found], [(60, 50, 300, 100)])

    def test_a_shadow_is_soft(self):
        row = np.full((4, 40), 250, np.float32)
        row[:, 20:] = 210
        self.assertFalse(segment.darkening(row).any())      # a plain step
        row[:, 14:20] = (249, 248, 246, 244, 242, 240)
        row[:, 20:] = 255
        self.assertEqual(set(np.flatnonzero(segment.darkening(row).any(axis=0))), {20})

    def test_strips_join_only_where_no_surface_shows_between_them(self):
        def gaps(behind, between):
            img = canvas(behind, size=(400, 600))
            img[100:204, 100:500] = between
            img[100:150, 100:500] = img[154:204, 100:500] = (40, 60, 90)
            strips = [segment.Container((100, y, 500, y + 50), segment.Fill("solid", (40, 60, 90))) for y in (100, 154)]
            segment.close_gaps(img, strips)
            return strips[1].box[1] - strips[0].box[3]
        self.assertEqual(gaps((250, 250, 250), (44, 64, 94)), 0)               # a line in the card itself
        self.assertEqual(gaps((46, 66, 96), (46, 66, 96)), 4)                  # the page

    def held(self, img, containers, boxes, **more):
        roots, cards = segment.hold_photos(img, segment.nest(containers), boxes, [], **more)
        return roots, [c.box for c in cards]

    def test_a_photo_with_something_on_it_is_a_box(self):
        img, solid = self.photo(864, 1536), segment.Fill("solid", (255, 255, 255))
        photo, button = (100, 100, 700, 500), segment.Container((200, 200, 320, 240), solid)
        roots, cards = self.held(img, [button], [photo])
        self.assertEqual((cards, [c.box for c in roots], roots[0].children), ([photo], [photo], [button]))
        self.assertEqual(self.held(img, [], [photo])[1], [])                                # a plain picture
        words = np.zeros(img.shape[:2], bool)
        words[300:320, 200:400] = True
        self.assertEqual(self.held(img, [], [photo], glyphs=words)[1], [photo])
        self.assertEqual(self.held(img, [button], [photo], whole=[False])[1], [])           # an icon's see-through pixels
        half = segment.Container((50, 50, 760, 300), solid)
        self.assertEqual(self.held(img, [half, button], [photo])[1], [photo])               # a smaller box lies half on it
        half = segment.Container((50, 50, 900, 450), solid)
        self.assertEqual(self.held(img, [half, button], [photo])[1], [])                    # it would hide a larger one
        self.assertEqual(self.held(img, [button], [photo, (650, 450, 800, 550)])[1], [])    # and another picture

    def built(self, img, size=(1200, 700)):
        """The page built from a picture without words, as pixels, and its html."""
        from PIL import Image
        from render import Browser
        import build
        browser = Browser(size)
        try:
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(ocr, "measured_words", lambda *a, **k: []):
                Image.fromarray(img).save(Path(folder) / "photo.png")
                html, _ = build.build(Path(folder) / "photo.png", browser=browser, log=lambda line: None, rebuild_fonts=False)
            return browser.render(html).astype(np.int16), html
        finally:
            browser.close()

    def test_a_page_with_a_photo_across_two_bands(self):
        img = canvas((255, 255, 255), size=(700, 1200))
        img[:320] = (30, 41, 59)
        img[160:520, 200:1000] = self.photo(360, 800, grain=6)                 # so that it is found in pieces
        page, _ = self.built(img)
        self.assertLess(np.abs(page - img).mean(), 1)

    def test_a_page_with_a_card_with_its_own_photo_on_a_photo(self):
        img = canvas((255, 255, 255), size=(700, 1200))
        img[:480] = self.photo(480, 1200)
        paint_round_rect(img, (100, 80, 420, 400), 12, (255, 255, 255))
        img[100:260, 120:400] = self.photo(160, 280, 5)
        paint_round_rect(img, (120, 340, 240, 376), 6, (37, 99, 235))
        page, html = self.built(img)
        self.assertLess(np.abs(page - img).mean(), 1)
        self.assertEqual(html.count("0 0/100% 100% no-repeat"), 1)             # the large photo is one box, with the card in it

    def test_the_photo_is_the_background_of_its_box(self):
        c = segment.Container((0, 0, 50, 20), segment.Fill("solid", (1, 2, 3)), image="data:x")
        emit.attach([c], [], [])
        self.assertIn("background:#010203 url(data:x) 0 0/100% 100% no-repeat", emit.container_html(c, 0))

    def test_a_surface_inside_a_page_frame_takes_no_colour_from_outside_it(self):
        # A black page in a thin gold frame. Its left arm, beside a photo,
        # brightens a little towards the photo. Outside the frame is a margin
        # of 8 px, that climbs a little towards the gold.
        img = canvas((1, 1, 1), size=(940, 1672))
        img[:, :8] = np.outer(np.arange(8), (0.8, 0.6, 0)).round()[None]
        for box, color in (((8, 6, 1664, 934), (220, 164, 54)), ((10, 8, 1662, 932), (1, 1, 1))):
            paint_round_rect(img, box, 40, color)
        t = np.linspace(0, 1, 250)[None, :, None]
        down = np.clip((np.arange(120, 720) - 120) / 300, 0, 1)[:, None, None]
        img[120:720, 14:264] = (1 + t * down * np.array((21, 18, 15))).round().astype(np.uint8)
        img[118:120, 10:1662] = img[834:836, 10:1662] = (220, 164, 54)
        paint_round_rect(img, (711, 126, 1637, 831), 25, (220, 164, 54))
        paint_round_rect(img, (713, 128, 1635, 829), 23, (1, 1, 1))
        noise = np.random.default_rng(3).integers(0, 256, (700, 700, 3), np.uint8)
        img[200:834, 264:530] = noise[:634, :266]
        img[696:834, 10:710] = noise[:138]
        found, _ = self.analyze(img)
        for x, y in ((20, 600), (130, 600), (258, 600)):
            for c in found:
                if c.box[0] <= x < c.box[2] and c.box[1] <= y < c.box[3]:
                    off = np.abs(c.fill.colour_at(x, y, c.box) - img[y, x]).max()
                    self.assertLess(off, 25, f"{c.box} {c.fill.css()} at {x},{y}")

    def test_strips_inside_a_page_frame_stop_at_its_line(self):
        img = canvas((248, 250, 252))
        paint_round_rect(img, (40, 40, 1496, 824), 12, (30, 41, 59))
        paint_round_rect(img, (41, 41, 1495, 823), 11, (248, 250, 252))
        img[52:108, 41:1495] = (228, 231, 236)
        img[108:812, 41:241] = (228, 231, 236)
        found, page = self.analyze(img)
        strips = [c.box for c in found if c.kind == "region"]
        self.assertEqual(len(strips), 2, [c.box for c in found])
        for x0, y0, x1, y1 in strips:
            self.assertGreaterEqual(min(x0 - 41, y0 - 41, 1495 - x1, 823 - y1), 0, (x0, y0, x1, y1))

    def test_a_gradient_does_not_run_on_past_its_pixels(self):
        # Only the first 8 of 260 columns are known, and they climb steeply.
        img = canvas((0, 0, 0), size=(100, 300))
        img[:, :8] = np.arange(0, 40, 5)[None, :, None]
        ys, xs = np.nonzero(np.ones((100, 8), bool))
        box = (0, 0, 260, 100)
        fill, _ = segment.fit_fill(img, ys, xs, box)
        self.assertLess(np.abs(fill.colour_at(4, 50, box) - 20).max(), 6)
        self.assertLess(fill.colour_at(250, 50, box).max(), 50)

    def test_each_side_of_a_line_between_pixels_keeps_its_strength(self):
        # A gold line that does not lie on whole pixels is drawn over two or
        # three rows, and differently on every side.
        img = canvas((0, 0, 0))
        gold = np.array((220, 164, 54)) / 220
        box = (100, 100, 900, 500)
        for rows, share in ((slice(100, 102), (160, 111)), (slice(497, 500), (33, 159, 57))):
            img[rows, 100:900] = (np.array(share)[:, None, None] * gold).astype(np.uint8)
        for cols, share in ((slice(100, 102), (209, 28)), (slice(898, 900), (42, 222))):
            img[102:497, cols] = (np.array(share)[None, :, None] * gold).astype(np.uint8)
        found, _ = self.analyze(img)
        card = self.assertBox(found, box)
        sides = {s: card.sides.get(s, card.border) for s in ("left", "top", "right", "bottom")}
        self.assertEqual({s: w for s, (w, _) in sides.items()}, dict(left=1, top=2, right=1, bottom=1))
        for side, want in dict(left=209, top=135, right=222, bottom=159).items():
            self.assertLess(abs(sides[side][1][0] - want), 6, side)
        self.assertEqual(card.box, (100, 100, 900, 499))

    def test_a_small_round_field_between_pixels_keeps_its_faint_lines(self):
        # Half a pixel lower, the lines above and below are two rows at half
        # strength. The field is too round to measure each side on its own.
        dark, light, inside = (17, 24, 39), (229, 231, 235), (31, 41, 55)
        big = np.zeros((40 * 8, 200 * 8, 3), np.uint8)
        big[:] = dark
        for inset, colour in ((0, light), (1, inside)):
            y0, y1, x0, x1 = (int(8 * v) for v in (4.5 + inset, 36.5 - inset, 10 + inset, 190 - inset))
            mask = segment.round_rect_mask(y1 - y0, x1 - x0, (8 * (10 - inset),) * 4)
            big[y0:y1, x0:x1][mask] = colour
        img = canvas(dark)
        img[300:340, 500:700] = cv2.resize(big, (200, 40), interpolation=cv2.INTER_AREA)
        found, _ = self.analyze(img)
        field = self.assertBox(found, (510, 304, 690, 337))
        for side in ("top", "bottom"):
            width, colour = field.sides.get(side, field.border)
            self.assertEqual(width, 2, side)
            self.assertLess(abs(colour[0] - (17 + 229) / 2), 20, side)

    def test_a_ring_between_pixels_keeps_its_full_strength(self):
        # No side of a circle is straight, so its line crosses each row of
        # pixels beside it and a row's usual colour is far too pale.
        big = np.full((64 * 8, 64 * 8, 3), 255, np.uint8)
        for inset, colour in ((0, (37, 99, 235)), (1.5, (239, 246, 255))):
            low, high = int(8 * (2.5 + inset)), int(8 * (62.5 - inset))
            mask = segment.round_rect_mask(high - low, high - low, ((high - low) / 2,) * 4)
            big[low:high, low:high][mask] = colour
        img = canvas((255, 255, 255))
        img[300:364, 500:564] = cv2.resize(big, (64, 64), interpolation=cv2.INTER_AREA)
        found, _ = self.analyze(img)
        ring = next(c for c in found if segment.overlap(c.box, (502, 302, 563, 363)) > 0.8)
        self.assertEqual(ring.sides, {})
        width, colour = ring.border
        self.assertLess(abs(width * (247 - colour[0]) - 1.5 * (247 - 37)), 50)

    def test_a_ring_on_whole_pixels_keeps_its_colour(self):
        big = np.full((60 * 8, 60 * 8, 3), 255, np.uint8)
        for inset, colour in ((0, (37, 99, 235)), (2, (189, 208, 249))):
            low, high = 8 * (6 + inset), 8 * (54 - inset)
            mask = segment.round_rect_mask(high - low, high - low, ((high - low) / 2,) * 4)
            big[low:high, low:high][mask] = colour
        img = canvas((255, 255, 255), (60, 60))
        img[:] = cv2.resize(big, (60, 60), interpolation=cv2.INTER_AREA)
        for border in (None, (2, (37, 99, 235))):
            ring = segment.Container((6, 6, 54, 54), segment.Fill("solid", (189, 208, 249)), (24.0,) * 4, border=border)
            width, colour, out = segment.round_line(img, ring)
            self.assertEqual((width, out), (2, 0))
            self.assertLess(np.abs(np.array(colour) - (37, 99, 235)).max(), 10)

    def test_a_card_ends_above_its_shadow(self):
        # The shadow is over 13px below the card, where the page is lighter
        # again by a step that closes a second outline around the card.
        img = canvas((249, 250, 252))
        for y in range(196, 414):
            shade = np.array((206, 212, 224)) + (y - 400) * np.array((3, 2.5, 1.7)) if y >= 400 else (243, 244, 247)
            paint_round_rect(img[y:y + 1], (195, 0, 606, 1), 0, tuple(int(v) for v in shade))
        for x0 in (195, 598):                              # its corners are round too
            for y0, up in ((196, 1), (398, 0)):
                corner = img[y0:y0 + 16, x0:x0 + 8]
                yy, xx = np.mgrid[0:16, 0:8] + 0.5
                far = ((xx - (8 if x0 == 195 else 0)) / 8) ** 2 + ((yy - (16 if up else 0)) / 16) ** 2 > 1
                corner[far] = (249, 250, 252)
        paint_round_rect(img, (200, 200, 600, 400), 14, (254, 254, 255))
        found, _ = self.analyze(img)
        self.assertBox(found, (200, 200, 600, 400))
        self.assertFalse([c.box for c in found if c.box[1] < 200 and 404 < c.box[3] < 864])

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

    def test_a_bar_whose_last_pixels_waver_keeps_its_length(self):
        img = canvas((250, 252, 254))
        img[797:810, 460:537] = (212, 216, 231)
        for x, colour in ((536, (209, 211, 224)), (537, (213, 216, 229)), (538, (226, 229, 237)), (539, (246, 249, 254))):
            img[797:810, x] = colour
        bar = segment.Container((460, 797, 538, 810), segment.Fill("solid", (212, 216, 231)), traced=True)
        segment.settle_box(img, bar)
        self.assertEqual(bar.box, (460, 797, 539, 810))

    def test_a_faint_line_beside_a_field_is_not_its_side(self):
        img = canvas((0, 22, 54))
        img[10:58, 332:984] = (38, 62, 96)
        shapes = [((x, 10, 984, 58), None, (0,) * 4) for x in (332, 312)]
        self.assertFalse(segment.reaches_past(img, shapes[0][0], shapes))
        self.assertTrue(segment.reaches_past(img, shapes[1][0], shapes))
        shapes = [((332, 10, b, 58), None, (0,) * 4) for b in (984, 1010)]
        self.assertTrue(segment.reaches_past(img, shapes[1][0], shapes))
        img[10:58, 332:400] = (200, 90, 20)              # a bar that is partly filled
        img[10:58, 984:1010] = (80, 100, 140)
        self.assertFalse(segment.reaches_past(img, shapes[1][0], shapes))

    def test_a_card_whose_head_has_the_page_colour_stays_whole(self):
        page, line = (241, 245, 249), (203, 213, 225)
        img = canvas(page)
        img[60:360, 60:420] = line
        img[61:359, 61:419] = 255
        img[61:106, 61:419] = page
        img[106, 61:419] = line
        found = list(emit.walk(segment.analyze_plate(img)[0]))
        self.assertBox(found, (60, 60, 420, 360))
        strip = [((60, y, 420, 360), None, (0,) * 4) for y in (60, 106)]
        self.assertFalse(segment.reaches_past(img, strip[0][0], strip))
        img[60:106] = page
        img[60, 60:420] = img[60:106, 60] = img[60:106, 419] = (237, 241, 245)     # a faint line is one too
        self.assertFalse(segment.reaches_past(img, strip[0][0], strip))
        img[60:106] = page                               # without the lines around it, it is the page
        self.assertTrue(segment.reaches_past(img, strip[0][0], strip))

    def test_a_box_at_the_edge_of_the_picture_has_nothing_past_it(self):
        img = canvas((250, 250, 250))
        img[600:864, 300:600] = (30, 60, 90)
        shapes = [((300, 600, 600, y), None, (0,) * 4) for y in (800, 864)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertFalse(segment.reaches_past(img, shapes[1][0], shapes))

    def test_a_card_in_a_card_of_its_colour_is_found(self):
        img = canvas((236, 240, 248))
        paint_round_rect(img, (268, 610, 759, 842), 16, (252, 252, 254))
        inner = segment.Container((285, 739, 430, 823), segment.Fill("solid", (252, 252, 254)))
        outer = segment.Container((268, 610, 759, 842), segment.Fill("solid", (252, 252, 254)), traced=True)
        self.assertEqual(segment.add_outlined(img, [inner], [outer]), [outer])
        img[736:826, 282:433] = 242
        img[739:823, 285:430] = (252, 252, 254)
        self.assertEqual(segment.add_outlined(img, [inner], [outer]), [inner, outer])
        row = segment.Container((270, 739, 757, 823), segment.Fill("solid", (252, 252, 254)))
        img[[737, 824], 268:759] = 200                   # between two lines, from side to side
        self.assertEqual(segment.add_outlined(img, [row], [outer]), [outer])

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

    def correct(self, img, *boxes, rasters=(), page=(250, 250, 250), hides=()):
        def render():
            shown = canvas(page)
            for c in boxes:
                x0, y0, x1, y1 = c.box
                left, up, right, down = ((c.sides.get(s) or c.border or (0,))[0] for s in segment.SIDES)
                colour = {s: (c.sides.get(s) or c.border or (0, 0))[1] for s in segment.SIDES}
                shown[y0:y1, x0:x1] = c.fill.color
                shown[y0:y0 + up, x0:x1], shown[y1 - down:y1, x0:x1] = colour["top"], colour["bottom"]
                shown[y0:y1, x0:x0 + left], shown[y0:y1, x1 - right:x1] = colour["left"], colour["right"]
                if "bottom" in c.inset:
                    shown[y1 - down - 1, x0:x1] = c.inset["bottom"]
            for x0, y0, x1, y1 in hides:                # something the engine doesn't expect
                shown[y0:y1, x0:x1] = page
            return shown
        roots = [c for c in boxes if c.parent is None]
        shown, rasters = segment.correct_edges(img, roots, list(rasters), render)
        self.assertTrue(np.array_equal(shown, render()))
        return rasters

    def test_a_soft_edge_is_a_line_of_its_own_colour(self):
        img = canvas((250, 250, 250))
        img[200:260, 300:500] = 20                      # a button whose edges are softer than a box's
        img[200, 300:500] = 120
        img[260, 300:500], img[259, 300:500] = 150, 60
        button = segment.Container((300, 200, 500, 260), segment.Fill("solid", (20, 20, 20)))
        self.correct(img, button)
        self.assertEqual(button.box, (300, 200, 500, 261))
        self.assertEqual(button.sides, {"top": (1, (120.0,) * 3), "bottom": (1, (150.0,) * 3)})
        self.assertEqual(button.inset, {"bottom": (60.0,) * 3})
        self.assertIn("box-shadow:inset 0 -1px #3c3c3c",
                      emit.document("#fafafa", [button], [], [], weights=[400], size=(1536, 864)))

    def test_a_side_that_is_off_by_a_pixel_moves(self):
        for start in (248, 250):                        # beside the sidebar, a picture that is right
            img = canvas((250, 250, 250))
            img[:, :250] = 20
            img[100:150, start:] = 90
            side = segment.Container((0, 0, 248, 864), segment.Fill("solid", (20, 20, 20)), kind="region")
            self.correct(img, side, rasters=[(start, 100, 1536, 150)])
            self.assertEqual((side.box, side.sides, side.inset), ((0, 0, 250, 864), {}, {}))
        img[:, 246:250], img[100:500, 246:] = 250, 90   # too wide, on a picture
        side.box = (0, 0, 248, 864)
        self.correct(img, side, rasters=[(200, 100, 1536, 500)])
        self.assertEqual((side.box, side.sides, side.inset), ((0, 0, 246, 864), {}, {}))

    def test_a_picture_stays_in_its_box_when_a_side_moves_in(self):
        img = canvas((250, 250, 250))
        img[200:500, 302:700] = 90
        img[200:300, 302:500] = 20                      # a photo from the side on
        card = segment.Container((300, 200, 700, 500), segment.Fill("solid", (90, 90, 90)))
        rasters = self.correct(img, card, rasters=[(300, 200, 500, 300), (800, 200, 900, 300)])
        self.assertEqual(card.box, (302, 200, 700, 500))
        self.assertEqual(rasters, [(302, 200, 500, 300), (800, 200, 900, 300)])

    def test_a_shadow_does_not_make_its_box_wider(self):
        img = canvas((250, 250, 250))
        for d in range(8, 0, -1):
            img[200 - d:260 + d, 300 - d:500 + d] = 160 + 11 * d
        img[200:260, 300:500] = 255
        card = segment.Container((300, 200, 500, 260), segment.Fill("solid", (255, 255, 255)),
                                 shadow=segment.Shadow(0, 0, 4, (0, 0, 0), 0.1))
        self.correct(img, card)
        self.assertEqual(card.box, (300, 200, 500, 260))

    def test_an_edge_that_is_right_or_uneven_stays(self):
        img = canvas((250, 250, 250))
        img[200:260, 300:500] = 20
        img[200, 300:380] = 120                         # less than half of the side
        img[259, 300:440] = 120                         # and a line that most of the side has
        button = segment.Container((300, 200, 500, 260), segment.Fill("solid", (20, 20, 20)))
        self.correct(img, button)
        self.assertEqual((button.box, button.sides), ((300, 200, 500, 260), {}))

    def test_a_border_takes_the_colour_of_each_side(self):
        img = canvas((250, 250, 250))
        img[200:260, 300:500] = 200
        img[201:259, 301:499] = 250
        img[200, 300:500] = 160
        field = segment.Container((300, 200, 500, 260), segment.Fill("solid", (250, 250, 250)), border=(1, (200, 200, 200)))
        self.correct(img, field)
        self.assertEqual((field.box, field.sides), ((300, 200, 500, 260), {"top": (1, (160.0,) * 3)}))

    def test_a_correction_that_does_not_help_is_undone(self):
        img = canvas((250, 250, 250))
        img[200:262, 300:502] = 20
        button = segment.Container((300, 200, 500, 260), segment.Fill("solid", (20, 20, 20)))
        self.correct(img, button, hides=[(500, 0, 510, 864)])
        self.assertEqual((button.box, button.sides), ((300, 200, 500, 262), {}))

    def test_a_card_takes_in_the_photo_at_its_top(self):
        for round_top in (True, False):
            img = canvas((246, 248, 251))
            paint_round_rect(img, (445, 664, 590, 825), 12, (255, 255, 255))
            photo = np.random.default_rng(0).integers(0, 200, (75, 145, 3), np.uint8)
            img[664:739, :440] = img[664:739, 595:] = 90
            top = segment.round_rect_mask(75, 145, (12, 12, 0, 0) if round_top else (0,) * 4)
            img[664:739, 445:590][top] = photo[top]
            section = segment.Container((268, 610, 759, 842), segment.Fill("solid", (246, 248, 251)))
            card = segment.Container((445, 739, 590, 825), segment.Fill("solid", (255, 255, 255)), (0, 0, 12, 12), parent=section)
            other = segment.Container((620, 739, 700, 825), segment.Fill("solid", (255, 255, 255)), (12,) * 4, parent=section)
            section.children = [card, other]
            rasters = segment.take_in_photos(img, [section], [(440, 662, 593, 739), (610, 600, 720, 700)])
            self.assertEqual(rasters, [(445, 664, 590, 739), (610, 600, 720, 700)])
            self.assertEqual((card.box, card.radius), ((445, 664, 590, 825), (12 * round_top, 12 * round_top, 12, 12)))
            self.assertEqual(other.box, (620, 739, 700, 825))
            wide = segment.Container((0, 739, 1536, 825), segment.Fill("solid", (255, 255, 255)))    # a footer
            segment.take_in_photos(img, [wide], [(0, 664, 1536, 739)])
            self.assertEqual(wide.box, (0, 739, 1536, 825))
            card.box, card.radius = (445, 739, 590, 825), (10, 8, 12, 12)    # a trace of the photo's own round corner
            segment.take_in_photos(img, [section], [(440, 662, 593, 739)])
            self.assertEqual(card.box, (445, 664, 590, 825))
            img[739:825, 445:590] = (246, 248, 251)
            paint_round_rect(img, (445, 739, 590, 825), 12, (255, 255, 255))
            card.box, card.radius = (445, 739, 590, 825), (12,) * 4    # its own top is there: no part of a card
            segment.take_in_photos(img, [section], [(440, 662, 593, 739)])
            self.assertEqual(card.box, (445, 739, 590, 825))

    def test_a_card_with_a_photo_keeps_its_borders_and_measures_its_shadow_again(self):
        img = canvas((250, 250, 250), size=(1024, 1536))
        far = np.ones(img.shape[:2], np.float32)
        far[300:600, 400:700] = 0                        # the whole card, photo included
        far = cv2.distanceTransform(far.astype(np.uint8), cv2.DIST_L2, 5)
        img = np.repeat(np.where(far > 0, 250 - 40 * np.exp(-far / 6), 255)[..., None], 3, axis=2).astype(np.uint8)
        img[300:450, 400:700] = np.random.default_rng(0).integers(0, 120, (150, 300, 3))
        img[450:600, [400, 699]] = 200
        wrong = segment.Shadow(0, 0, 40, (200, 0, 0), 0.8)
        card = segment.Container((400, 450, 700, 600), segment.Fill("solid", (255, 255, 255)), shadow=wrong,
                                 sides={"left": (1, (200,) * 3), "right": (1, (200,) * 3), "top": (1, (9,) * 3)})
        self.assertEqual(segment.take_in_photos(img, [card], [(398, 298, 702, 450)]), [(401, 300, 699, 450)])
        self.assertEqual((card.box, set(card.sides)), ((400, 300, 700, 600), {"left", "right"}))
        self.assertIsNotNone(card.shadow)
        self.assertLess(max(card.shadow.blur / 100, card.shadow.alpha), 0.35)

    def test_a_photo_apart_from_a_card_is_not_taken_in(self):
        img = canvas((250, 250, 250))
        img[300:600, 400:700] = 90
        img[446:450, 400:700] = 250
        card = segment.Container((400, 450, 700, 600), segment.Fill("solid", (90, 90, 90)))
        segment.take_in_photos(img, [card], [(400, 300, 700, 446)])
        self.assertEqual(card.box, (400, 450, 700, 600))

    def test_a_round_card_below_a_photo_is_not_taken_in(self):
        for page, radius in (((248, 250, 252), 4), ((252, 252, 253), 12), ((255, 255, 255), 12)):
            img = canvas(page)
            img[30:140, 30:155] = np.random.default_rng(0).integers(0, 255, (110, 125, 3))
            paint_round_rect(img, (30, 148, 155, 258), radius, (255, 255, 255))
            card = segment.Container((30, 148, 155, 258), segment.Fill("solid", (255, 255, 255)), radius=(radius,) * 4)
            with self.subTest(page=page, radius=radius):
                segment.take_in_photos(img, [card], [(30, 30, 155, 148)])
                self.assertEqual(card.box, (30, 148, 155, 258))

    def test_a_picture_of_one_row_has_no_sides(self):
        for shape in ((1, 9), (9, 1), (1, 1)):
            self.assertFalse(segment.sides_beside(np.zeros(shape + (3,), np.uint8), np.ones(shape, bool)).any())

    def test_a_photo_with_a_margin_is_not_lifted(self):
        img = canvas((255, 255, 255))
        photo = np.random.default_rng(0).integers(60, 230, (20, 30, 3)).astype(np.uint8)
        img[130:250, 120:260] = cv2.resize(photo, (140, 120), interpolation=cv2.INTER_CUBIC)
        self.assertEqual(segment.lift(img, (100, 110, 280, 270), [], canvas((255, 255, 255)), largest=10**6).shape[2], 3)

    def test_pictures_that_overlap_are_not_mixed(self):
        img = canvas((250, 250, 250))
        cv2.circle(img, (130, 130), 9, (20, 20, 20), 3)
        boxes = [(112, 112, 148, 148), (130, 112, 166, 148), (112, 200, 148, 236)]
        img[212:224, 124:136] = 20
        shown = img * 0 + 250.0
        for (x0, y0, x1, y1), p in zip(boxes, segment.lift_all(img, boxes, [], canvas((250, 250, 250)))):
            alpha = p[..., 3:] / 255 if p.shape[2] == 4 else 1.0
            shown[y0:y1, x0:x1] = p[..., :3] * alpha + shown[y0:y1, x0:x1] * (1 - alpha)
        self.assertLess(np.abs(shown - img).max(), 5)
        self.assertEqual([p.shape[2] for p in segment.lift_all(img, boxes, [], canvas((250, 250, 250)))], [4, 3, 4])

    def test_a_part_of_a_photo_is_not_lifted(self):
        img = canvas((40, 40, 40))
        img[100:300, 100:260] = 42                       # dark, almost the page's colour
        img[180:220, 150:200] = 200
        self.assertTrue(np.array_equal(segment.lift(img, (100, 100, 260, 300), [], canvas((40, 40, 40))),
                                       img[100:300, 100:260]))

    def test_small_tiles_badges_and_rings_are_boxes(self):
        big = canvas((255, 255, 255), size=(3456, 6144))
        def disc(x, y, r, colour):
            cv2.circle(big, (4 * x, 4 * y), 4 * r, colour, -1)
        paint_round_rect(big, (400, 400, 484, 484), 16, (120, 40, 210))        # a tile with an icon, 21 px wide
        paint_round_rect(big, (424, 424, 456, 460), 2, (255, 255, 255))
        big[432:436, 428:450] = big[444:448, 428:444] = (120, 40, 210)
        disc(312, 112, 15, (232, 248, 245))                                    # a ring in the colour of the page
        disc(312, 112, 12, (24, 188, 156))
        disc(312, 112, 10, (255, 255, 255))
        img = cv2.resize(big, (1536, 864), interpolation=cv2.INTER_AREA)
        found, _ = self.analyze(img)
        self.assertBox(found, (100, 100, 121, 121), tol=1)
        ring = self.assertBox(found, (300, 100, 324, 124), tol=1)
        self.assertLess(np.abs(np.array(ring.border[1]) - (24, 188, 156)).max(), 40)

    def test_the_knob_of_a_switch_does_not_cut_it_in_two(self):
        big = canvas((255, 255, 255), size=(3456, 6144))
        for y in (489, 585):
            paint_round_rect(big, (4 * 314, 4 * y, 4 * 354, 4 * y + 80), 40, (58, 65, 111))
            paint_round_rect(big, (4 * 315, 4 * y + 4, 4 * 353, 4 * y + 76), 36, (68, 75, 118))
            shade = np.zeros(big.shape[:2], np.float32)     # of the knob
            cv2.circle(shade, (4 * 343, 4 * y + 60), 30, 0.25, -1)
            shade = cv2.GaussianBlur(shade[4 * y - 80:4 * y + 200, 1200:1500], (0, 0), 14)[..., None]
            big[4 * y - 80:4 * y + 200, 1200:1500] = big[4 * y - 80:4 * y + 200, 1200:1500] * (1 - shade)
            cv2.circle(big, (4 * 343 + 2, 4 * y + 40), 33, (255, 255, 255), -1)
        found, _ = self.analyze(cv2.resize(big, (1536, 864), interpolation=cv2.INTER_AREA))
        self.assertBox(found, (314, 489, 354, 509), tol=1)
        self.assertFalse([c.box for c in found if 16 < c.box[2] - c.box[0] < 36])

    def test_text_close_to_the_outline_of_a_badge(self):
        img = canvas((0, 18, 45))
        cv2.circle(img, (212, 212), 12, (185, 208, 250), -1, cv2.LINE_AA)
        glyphs = np.zeros(img.shape[:2], bool)
        glyphs[206:219, 208:217] = True
        glyphs[204, 203] = True                          # a stain near the outline
        found, _ = self.analyze(img, glyphs)
        self.assertBox(found, (200, 200, 225, 225), tol=1)

    def test_two_buttons_side_by_side_stay_two(self):
        img = canvas((245, 247, 251))
        for x0, x1 in ((727, 781), (787, 889)):
            paint_round_rect(img, (x0 - 1, 81, x1 + 1, 116), 7, (241, 243, 247))
            paint_round_rect(img, (x0, 81, x1, 113), 6, (230, 231, 235))
            paint_round_rect(img, (x0 + 1, 82, x1 - 1, 112), 5, (255, 255, 255))
        found, _ = self.analyze(img)
        self.assertBox(found, (727, 81, 781, 113), tol=1)
        self.assertBox(found, (787, 81, 889, 113), tol=1)
        self.assertFalse(self.near(found, (727, 81, 889, 113)))

    def test_a_word_that_touches_a_box_leaves_its_side_whole(self):
        for right in (301, 460):                         # a line, or a filled button
            img = canvas((250, 250, 250))
            img[200:260, 300:right] = (40, 60, 200)
            clean = img.copy()
            glyphs = np.zeros(img.shape[:2], bool)
            for x in (270, 278, 286, 294):               # "nnll", the last letter against the side
                glyphs[222:238, x:x + 3] = True
            glyphs[228:231, 294:301] = True
            img[glyphs] = (40, 60, 200)
            glyphs[215:245, 299:301] = True              # the reader took part of the side as well
            sides = segment.sides_beside(img, glyphs)
            self.assertTrue(sides[205:255, 300].all())
            self.assertFalse(sides[:, 260:298].any())
            plate = segment.make_plate(img, glyphs, sides)
            np.testing.assert_allclose(plate[200:260, 300:460], clean[200:260, 300:460], atol=30)
            np.testing.assert_array_equal(plate[200:260, 300], clean[200:260, 300])
            self.assertFalse((segment.text_zone(glyphs, sides=sides) & sides).any())

    def test_a_line_behind_the_text_is_no_side_of_a_box(self):
        img = canvas((30, 40, 80))
        img[200:360, 300:] = (36, 46, 86)                # a panel in the photo under a paragraph
        glyphs = np.zeros(img.shape[:2], bool)
        for y in (230, 260, 290):
            glyphs[y:y + 3, 280:320] = True              # "T", its bar across the line
            glyphs[y:y + 14, 298:302] = True
        img[glyphs] = 255
        sides = segment.sides_beside(img, glyphs)
        self.assertFalse(sides.any())
        self.assertLess(segment.make_plate(img, glyphs, sides)[200:360].max(), 100)

    def test_an_icon_is_lifted_off_its_button(self):
        """Its picture is see-through around it, and on the button it looks as in the design."""
        img = canvas((250, 250, 252))
        paint_round_rect(img, (100, 100, 160, 160), 30, (228, 236, 252))
        cv2.circle(img, (130, 130), 9, (24, 82, 214), 3, cv2.LINE_AA)
        img[104:156, 120:140] += np.random.default_rng(0).integers(0, 3, (52, 20, 3), np.uint8)
        button = segment.Container((100, 100, 160, 160), segment.Fill("solid", (228, 236, 252)), (30,) * 4)
        box = (112, 112, 148, 148)
        beneath = np.full(img.shape, (228, 236, 252), np.uint8)
        icon = segment.lift(img, box, [button], beneath)
        self.assertEqual(icon.shape, (36, 36, 4))
        alpha = icon[..., 3:] / 255
        self.assertGreater((alpha < 0.05).mean(), 0.6)
        self.assertGreater(alpha.max(), 0.95)
        seen = icon[..., :3] * alpha + beneath[112:148, 112:148] * (1 - alpha)
        self.assertLess(np.abs(seen - img[112:148, 112:148]).max(), 5)

    def test_a_photo_or_a_picture_under_a_button_is_not_lifted(self):
        img = canvas((255, 255, 255))
        img[100:300, 100:400] = np.random.default_rng(0).integers(0, 200, (200, 300, 3))
        self.assertEqual(segment.lift(img, (100, 100, 400, 300), [], canvas((255, 255, 255)), largest=10**6).shape[2], 3)
        img[100:200, 100:400] = 255
        button = segment.Container((150, 240, 250, 280), segment.Fill("solid", (0, 90, 200)))
        self.assertEqual(segment.lift(img, (100, 100, 400, 300), [button], canvas((255, 255, 255)), largest=10**6).shape[2], 3)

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
        card.box = (100, 100, 500, 610)                  # it reaches past the picture's edge
        card.children, bar.parent = [bar], card
        kept = segment.drop_inside_rasters([card], [(0, 0, 1536, 600)])
        self.assertEqual([c.box for c in emit.walk(kept)], [card.box, bar.box])
        card.kind = "region"                             # a flat part of the photo is no card
        card.children, bar.parent = [bar], card
        kept = segment.drop_inside_rasters([card], [(0, 0, 1536, 600)])
        self.assertEqual([c.box for c in emit.walk(kept)], [card.box])

    def test_a_small_box_on_a_large_panel_over_a_photo_stays(self):
        fill = segment.Fill("solid", (255, 255, 255))
        panel = segment.Container((120, 80, 980, 625), fill)     # 61 % of the picture
        chip = segment.Container((180, 400, 250, 426), fill, traced=True, parent=panel)
        panel.children = [chip]
        kept = segment.drop_inside_rasters([panel], [(0, 0, 1100, 700)])
        self.assertEqual([c.box for c in emit.walk(kept)], [panel.box, chip.box])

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

    def test_a_page_frame_is_kept_around_a_glow(self):
        """No fill comes close to the soft glow inside. The strip along the line is flat."""
        img = canvas((0, 0, 0))
        frame = (10, 12, 1526, 852)
        paint_round_rect(img, frame, 40, (209, 160, 46))
        paint_round_rect(img, (12, 14, 1524, 850), 38, (0, 0, 0))
        y, x = np.mgrid[40:824, 40:1496]
        glow = np.sin((x - 40) / 1456 * 3 * np.pi) ** 2 * np.sin((y - 40) / 784 * 2 * np.pi) ** 2
        img[40:824, 40:1496] = (glow[..., None] * (70, 60, 50)).round().astype(np.uint8)
        found, _ = self.analyze(img)
        box = self.assertBox(found, frame)
        self.assertEqual(box.fill.kind, "solid")
        self.assertLess(max(box.fill.color), 6)

    def test_an_outlined_pill_keeps_its_border(self):
        """Its short sides are nearly all corner, so only their middle shows the line."""
        page, line = (248, 250, 252), (100, 116, 139)
        for w, h in ((120, 36), (200, 48), (300, 56)):
            with self.subTest(size=(w, h)):
                big = cv2.resize(canvas(page, (120, 360)), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
                paint_round_rect(big, (240, 240, 240 + 8 * w, 240 + 8 * h), 4 * h, line)
                paint_round_rect(big, (256, 256, 224 + 8 * w, 224 + 8 * h), 4 * h - 16, page)
                img = canvas(page)
                img[370:490, 470:830] = cv2.resize(big, (360, 120), interpolation=cv2.INTER_AREA)
                found, _ = self.analyze(img)
                self.assertIsNotNone(self.assertBox(found, (500, 400, 500 + w, 400 + h)).border)

    def test_a_soft_sky_belongs_to_the_photo(self):
        """Clouds have no texture and no fill comes close to them. Left out, they turned into one flat colour."""
        page = (249, 234, 214)
        img = canvas(page)
        x = np.arange(1536)[None, :]
        y = np.arange(300)[:, None]
        wave = (45 + 22 * np.sin(x / 180) * np.cos(y / 90)) * np.clip((300 - y) / 80, 0, 1)
        img[:300] = (np.array(page) - wave[..., None]).round().astype(np.uint8)
        band = np.zeros(img.shape[:2], bool)
        render = canvas(page)
        [sky] = segment.raster_regions(img, render, band=band, covered=band)
        self.assertEqual(sky[:3], (0, 0, 1536))
        self.assertGreater(sky[3], 260)
        with mock.patch.object(segment, "cloudy", return_value=False):      # nothing else finds it
            self.assertEqual(segment.raster_regions(img, render, band=band, covered=band), [])
        # A flat area of another colour is a box, not a picture.
        img[:300] = (200, 190, 170)
        self.assertFalse(segment.cloudy(img, np.s_[0:300, 0:1536], np.ones((300, 1536), bool)))

    def test_a_child_is_placed_inside_the_thicker_side_of_a_border(self):
        def box(b, **kw):
            return segment.Container(b, segment.Fill("solid", (255, 255, 255)), (0,) * 4, **kw)
        parent = box((300, 200, 700, 500), border=(1, (0, 0, 0)), sides={"top": (3, (0, 0, 0)), "left": (0, (0, 0, 0))})
        self.assertEqual(emit.origin(parent), (300, 203))
        self.assertEqual(emit.origin(box((300, 200, 700, 500), sides={"left": (4, (0, 0, 0))})), (304, 200))


class TouchUpTests(unittest.TestCase):
    """segment.touch_ups: `shown` is the page as drawn, `plate` the design without its text."""

    def setUp(self):
        self.card = segment.Container((100, 100, 500, 300), segment.Fill("solid", (255, 255, 255)), (12.0,) * 4)
        self.shown = canvas()
        paint_round_rect(self.shown, self.card.box, 12, (255, 255, 255))
        self.plate = self.shown.copy()

    def mend(self, found):
        out = self.shown.copy()
        for (x0, y0, x1, y1), _, picture in found:
            seen = picture[..., 3] > 0
            out[y0:y1, x0:x1][seen] = picture[..., :3][seen]
        return out

    def test_lines_beside_and_on_a_card_come_back(self):
        self.plate[303, 60:700] = (200, 150, 40)           # under the card, on the page
        self.plate[120:280, 102] = (200, 150, 40)          # on the card, beside its edge
        found = segment.touch_ups(self.plate, self.shown, [self.card])
        self.assertEqual([(b, c) for b, c, _ in found],
                         [((60, 303, 700, 304), None), ((102, 120, 103, 280), self.card)])
        np.testing.assert_array_equal(self.mend(found), self.plate)

    def test_a_straight_line_of_one_colour_is_drawn_by_css(self):
        picture = np.zeros((2, 90, 4), np.uint8)
        picture[0], picture[1] = (200, 150, 40, 255), (120, 90, 20, 255)
        self.assertEqual(segment.as_line(picture[:1]), segment.rgb((200, 150, 40)))
        for turned, way in ((picture, "to bottom"), (picture.transpose(1, 0, 2), "to right")):
            self.assertEqual(segment.as_line(turned), f"linear-gradient({way}, {segment.rgb((200, 150, 40))} 0px 1px, "
                                                      f"{segment.rgb((120, 90, 20))} 1px 2px)")
        fades = picture.copy()
        fades[..., :3] = np.linspace(0, 200, 90)[None, :, None]
        self.assertIsNone(segment.as_line(fades))
        self.assertIsNone(segment.as_line(np.full((20, 90, 4), 255, np.uint8)))
        for piece in (slice(0, 4), slice(40, 44), slice(86, 90)):      # another colour, or a gap
            for value in ((220, 38, 38, 255), (0, 0, 0, 0)):
                other = picture.copy()
                other[:, piece] = value
                self.assertIsNone(segment.as_line(other))
        line = emit.Raster((10, 20, 100, 21), None, paint="#c89628")
        self.assertIn("background:#c89628", emit.document("#fff", [], [line], []))
        self.assertNotIn("<img", emit.document("#fff", [], [line], []))

    def test_a_slanted_line_is_cut_into_small_pictures(self):
        cv2.line(self.plate, (600, 100), (1200, 700), (200, 150, 40), 2)
        found = segment.touch_ups(self.plate, self.shown, [self.card])
        self.assertLess(sum((x1 - x0) * (y1 - y0) for (x0, y0, x1, y1), _, _ in found), 0.12 * 600 * 600)
        np.testing.assert_array_equal(self.mend(found), self.plate)

    def test_noise_text_and_a_fill_that_is_off_stay_as_they_are(self):
        self.plate[600:604, 600:604] -= 20                 # a faint speck
        glyphs = np.zeros(self.plate.shape[:2], bool)
        glyphs[700:720, 600:700] = True                    # text: the plate is made up there
        self.plate[700:720, 600:700] = (90, 90, 90)
        paint_round_rect(self.plate, self.card.box, 12, (225, 225, 225))
        self.assertEqual(segment.touch_ups(self.plate, self.shown, [self.card], glyphs), [])

    def test_a_touch_up_is_painted_over_the_shadow_of_a_card(self):
        from PIL import Image
        line = emit.Raster((60, 310, 700, 311), Image.new("RGBA", (640, 1)), holder=(None,), paint="#c89628")
        photo = emit.Raster((600, 100, 700, 200), Image.new("RGB", (100, 100)))
        roots = emit.attach([self.card], [line, photo], [])[0]
        html = emit.children_html(roots, [self.card], [], 0)
        self.assertLess(html.index("<img"), html.index('class="c"'))
        self.assertLess(html.index('class="c"'), html.index("#c89628"))

    def test_many_cards_on_a_tall_page_are_quick(self):
        plate = canvas(size=(6000, 1536))
        cards = [segment.Container((x, y, x + 60, y + 40), segment.Fill("solid", (255, 255, 255)), (4.0,) * 4)
                 for y in range(20, 5900, 100) for x in range(20, 1400, 200)]
        shown = plate.copy()
        for c in cards:
            x0, y0, x1, y1 = c.box
            plate[y0 + 20, x0 + 4:x1 - 4] = 0
        started = time.process_time()
        self.assertEqual(len(segment.touch_ups(plate, shown, cards)), len(cards))
        self.assertLess(time.process_time() - started, 10)

    def test_a_picture_with_a_holder_is_drawn_in_it(self):
        inner = segment.Container((200, 150, 400, 250), segment.Fill("solid", (240, 240, 240)), (0.0,) * 4)
        segment.nest([self.card, inner])
        from PIL import Image
        picture = Image.new("RGBA", (20, 4), (0, 0, 0, 255))
        for holder, parent in (((self.card,), self.card), (None, inner)):
            raster = emit.Raster((210, 160, 230, 164), picture, holder=holder)
            emit.attach([self.card], [raster], [])
            self.assertIs(raster.parent, parent)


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
    def printed(items, size=(560, 90)):
        """(picture, measured words) of `items`: (x, baseline, px, text[, degrees]) in IESans."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        picture, words = Image.new("RGB", size, (255, 255, 255)), []
        for x, y, px, text, *turn in items:
            font = ImageFont.truetype(io.BytesIO(typeface.Face(600).ttf), px)
            ink = Image.new("L", size)
            ImageDraw.Draw(ink).text((x, y), text, font=font, fill=255, anchor="ls")
            if turn:
                ink = ink.rotate(turn[0], center=(x, y), resample=Image.BICUBIC)
            picture.paste((30, 40, 60), mask=ink)
            words.append(ocr.Word(text, 99, ink.point(lambda v: 255 * (v > 80)).getbbox(), "textreader", snapped=True))
        source = np.asarray(picture)
        for w in words:
            ocr.measure(w, source)
        return picture, words

    def test_places_where_a_line_may_change_its_size(self):
        def places(*words):
            return textfit.cuts([ocr.Word(text, 99, ink, "t", ink=ink) for text, ink in words], self.Metrics())
        big, small = (10, 10, 60, 28), (70, 16, 100, 28)
        self.assertEqual(places(("2,300", big), ("+3%", small)), [1])
        self.assertEqual(places(("98", big), ("of", (70, 18, 80, 28)), ("100", (90, 16, 110, 28))), [1, 2])
        self.assertEqual(places(("Top", (0, 16, 8, 28)), ("10", big), ("in", (70, 18, 80, 28)), ("2024", (90, 16, 110, 28))), [1, 2, 3])
        self.assertEqual(places(("2,300", big), ("400", (70, 10, 100, 27))), [])        # one size, a pixel off
        self.assertEqual(places(("EPIC", big), ("FURY", (70, 16, 100, 28))), [])        # no number
        self.assertEqual(places(("2,300", big), ("apples", small)), [])                 # as low as its letters
        self.assertEqual(places(("7", (10, 10, 15, 18)), ("8", (20, 10, 25, 16))), [])  # too small to tell

    @staticmethod
    def built(picture, words):
        """([text, px] of every line of the page built from `picture`, in the page's order, report)."""
        from render import Browser
        import build
        browser = Browser(picture.size)
        try:
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(ocr, "measured_words", lambda *a, **k: words):
                picture.save(Path(folder) / "row.png")
                html, report = build.build(Path(folder) / "row.png", browser=browser, log=lambda line: None, rebuild_fonts=False)
            browser.load(html)
            return browser.evaluate("""() => [...document.querySelectorAll('.t')].map(e => [e.textContent, parseFloat(getComputedStyle(e).fontSize)])"""), report
        finally:
            browser.close()

    def test_numbers_in_another_size_are_cut_off_and_read_in_order(self):
        """Rows of numbers with a small change beside each, a raised "2", a large number between words and a turned word."""
        picture, words = self.printed([(20, 30, 24, "2,300"), (90, 30, 14, "+3%"), (220, 30, 24, "3,462"), (290, 30, 14, "-2%"),
                                       (20, 75, 18, "ADMIN"), (88, 66, 11, "2"), (220, 77, 24, "98"), (258, 77, 13, "of"), (276, 77, 13, "100"),
                                       (20, 120, 13, "ONLY"), (61, 120, 26, "12"), (97, 120, 13, "LEFT"),
                                       (520, 80, 16, "NEW", 80)], size=(560, 140))
        shown, report = self.built(picture, words)
        self.assertEqual([text for text, _ in shown], ["2,300", "+3%", "3,462", "-2%", "ADMIN", "2", "98", "of 100", "ONLY", "12", "LEFT"])
        for (text, size), true in zip(shown, (24, 14, 24, 14, 18, 11, 24, 13, 13, 26, 13)):
            self.assertAlmostEqual(size, true, delta=0.08 * true, msg=text)
        self.assertEqual([text for text, _ in report["dropped_words"]], ["NEW"])

    def test_a_small_number_in_a_pill_is_read_after_its_number(self):
        from PIL import Image
        picture, words = self.printed([(20, 40, 24, "2,300"), (92, 38, 14, "+3%"), (20, 95, 24, "3,462"), (92, 93, 14, "-2%")], size=(300, 120))
        source = np.array(picture)
        for x0, y0, x1, y1 in ((86, 21, 126, 45), (86, 76, 124, 100)):
            source[y0:y1, x0:x1] = source[y0:y1, x0:x1] * np.array([190, 235, 200]) // 255
        for w in words:
            ocr.measure(w, source)
        shown, report = self.built(Image.fromarray(source), words)
        self.assertEqual([text for text, _ in shown], ["2,300", "+3%", "3,462", "-2%"])
        self.assertEqual(report["containers"], 2)

    def test_a_line_of_one_size_is_not_cut(self):
        """A "/" is taller in some typefaces than in others, and a word's box can take in something beside it."""
        from render import Browser
        picture, words = self.printed([(20, 40, 24, "24/7"), (90, 40, 24, "SUPPORT")])
        x0, y0, x1, y1 = words[0].ink
        words[0].ink = (x0, y0 - 5, x1, y1 + 3)
        source = np.asarray(picture)
        browser = Browser(picture.size)
        try:
            browser.load(textfit.font_page())
            metrics = textfit.Metrics(browser)
            line = ocr.Line(words, (x0, y0 - 5, words[1].ink[2], y1 + 3), [("24/7 SUPPORT", (30, 40, 60))])
            self.assertEqual(textfit.cuts(words, metrics), [1])
            self.assertEqual(textfit.split_sizes(browser, metrics, source, [line], np.full_like(source, 255)), [line])
        finally:
            browser.close()

    def test_a_word_that_runs_up_the_picture_is_turned(self):
        for text, ink, turned in (("NEW", (423, 798, 435, 833), True), ("NEW", (423, 798, 473, 815), False),
                                  ("111", (10, 10, 24, 30), False), ("SALE", (10, 10, 31, 47), False), ("IT", (10, 10, 14, 40), False), ("new", (10, 10, 20, 40), False)):
            self.assertEqual(textfit.turned(ocr.Word(text, 99, ink, "t", ink=ink), self.Metrics()), turned, text)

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
        spans = textfit.word_spans(words, dict(x=100.0, size=20.0), [400] * 3, m)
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
        spans = textfit.word_spans(words, dict(x=100.0, size=20.0), [400] * 3, m)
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

    def test_split_weights_finds_a_bold_label_and_leaves_plain_lines(self):
        def words(text):
            return [self.Word(t, (100 * i, 10, 100 * i + 80, 24)) for i, t in enumerate(text.split())]

        def errors(*best):                     # each word's error grows with the distance from its weight
            return np.array([[10 + 6 * abs(w - b) / 100 for w in textfit.WEIGHTS] for b in best])

        bold, light = 800, 400
        self.assertEqual(textfit.split_weights(words("Learn: Module 3"), errors(bold, light, light)),
                         [bold, light, light])
        self.assertEqual(textfit.split_weights(words("3 Pending"), errors(bold, light)), [bold, light])
        self.assertIsNone(textfit.split_weights(words("My Torah Journey"), errors(bold, bold, bold)))
        self.assertIsNone(textfit.split_weights(words("Learn: Module 3"), errors(500, 400, 400)))
        self.assertIsNone(textfit.split_weights(words("Learn: Module 3"), errors(light, bold, bold)))
        # Noise in one word is not enough inside an ordinary line.
        noisy = np.array([[20, 19, 18, 17, 17, 17], [18, 18, 19, 20, 20, 20.0]])[:, :len(textfit.WEIGHTS)]
        self.assertIsNone(textfit.split_weights(words("Course Update"), noisy))

    def test_sure_text_reader_words_are_kept(self):
        word = ocr.Word("AM", 99.0, (0, 0, 9, 9), "textreader")
        for sure in (word, *(replace(word, text=t) for t in ("+12%", "-12", "©")), replace(word, text="·", conf=72.0)):
            self.assertTrue(textfit.trusted(sure), sure)
        for change in (dict(text="Q"), dict(text="-1"), dict(text="−7"), dict(text="—1"), dict(conf=80.0), dict(variant="gray")):
            self.assertFalse(textfit.trusted(replace(word, **change)))

    def test_words_of_another_weight_say_so(self):
        words = [self.Word("Learn:", (100, 10, 160, 30)), self.Word("Module", (168, 10, 228, 30))]
        spans = textfit.word_spans(words, dict(x=100.0, size=20.0), [700, 400], self.Metrics())
        t = emit.Text(runs=[("Learn: Module", (0, 0, 0))], x=100.0, baseline=30, weight=400, size=20.0,
                      ascent=14, box=(100, 10, 228, 30), words=words, spans=spans, weights=[700, 400])
        self.assertEqual(emit.used_weights([t]), [400, 700])
        body = emit.document("#fff", [], [], [t], title="T").split("<body", 1)[1]
        spans = re.findall(r'<span class="w" style="([^"]*)">', body)
        self.assertIn("font-weight:700", spans[0])
        self.assertNotIn("font-weight", spans[1])

    def test_narrow_lines_get_a_narrow_face(self):
        # The test metric draws 10px per letter at 20px.
        def line(*widths):
            words = [self.Word("abcde", (100 * i, 10, 100 * i + w, 30)) for i, w in enumerate(widths)]
            return emit.Text(runs=[("x", (0, 0, 0))], x=0, baseline=30, weight=700, size=20.0,
                             words=words, weights=[700] * len(words))
        self.assertEqual(textfit.narrow_lines([line(50, 48), line(41, 42), line(32, 33), line(24, 25)],
                                              self.Metrics()), [0, 0, 2, 3])
        self.assertEqual(emit.face_weight(700, 2) % 100, 2)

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
    def test_the_side_of_a_box_beside_a_word_is_no_letter(self):
        """Taken for ink, it would be taken out of the picture, and the box would have a hole."""
        for right in (126, 260):                         # a field's border, or a filled button
            img = canvas((250, 250, 250))
            for x in (100, 110, 120):                    # "lll"
                img[104:118, x:x + 3] = (40, 60, 200)
            img[90:132, 125:right] = (40, 60, 200)
            mask = ocr.measure(ocr.Word("lll", 90.0, (100, 104, 123, 118), "test"), img)
            self.assertFalse(mask[:, 124:].any())
            self.assertTrue(mask[104:118, 100:103].all() and mask[104:118, 120:123].all())

    def test_a_pale_line_at_the_end_of_a_word_is_the_side_of_a_box(self):
        for snapped in (False, True):
            img = canvas((255, 255, 255))
            for x in (100, 110, 120):                    # "lll"
                img[104:118, x:x + 3] = (90, 90, 90)
            img[84:140, 129] = (180, 184, 200)           # a field's side, inside the reader's box
            word = ocr.Word("lll", 90.0, (100, 99, 130, 124), "test", snapped=snapped)
            mask = ocr.measure(word, img)
            self.assertFalse(mask[:, 124:].any())
            self.assertTrue(mask[104:118, 120:123].all())
            self.assertEqual(tuple(word.ink), (100, 104, 123, 118))
            pixels, (x0, _) = ocr.glyph_pixels(img, (100, 99, 130, 124), (255, 255, 255))
            self.assertFalse(pixels[:, 124 - x0:].any())
            img[84:140, 129] = 255
            img[99:124, 129] = (90, 90, 90)              # as dark as the letters: a "|" that belongs to them
            word = ocr.Word("lll|", 90.0, (100, 99, 130, 124), "test", snapped=snapped)
            self.assertTrue(ocr.measure(word, img)[99:124, 129].all())

    def test_ink_that_runs_on_past_a_word_is_the_side_of_a_box(self):
        img = canvas((250, 250, 250))
        img[104:118, 100:103] = (40, 60, 200)            # "l", joined to the side of a field
        img[110:112, 100:125] = (40, 60, 200)
        img[60:160, 124:126] = (40, 60, 200)
        mask, (x0, y0) = ocr.glyph_pixels(img, (100, 104, 123, 118), (250, 250, 250))
        self.assertTrue(mask[104 - y0:118 - y0, 100 - x0].all())
        self.assertFalse(mask[:, 124 - x0:].any())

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

    def test_split_word_cuts_at_separators(self):
        parts, marks = ocr.split_word("Torah•Growth", (0, 0, 120, 20))
        self.assertEqual(parts, [("Torah", (0, 0, 50, 20)), ("Growth", (60, 0, 120, 20))])
        self.assertEqual(marks, [("•", (50, 0, 60, 20))])
        self.assertEqual(ocr.split_word("4:00", (0, 0, 40, 20)), ([("4:00", (0, 0, 40, 20))], []))

    def test_split_word_keeps_a_sign_with_its_number(self):
        box = (0, 0, 40, 20)
        for whole in ("<5", ">=5", "x<0.05", "<", "<=", "|", "-", "−"):
            self.assertEqual(ocr.split_word(whole, box), ([(whole, box)], []))
        self.assertEqual([p for p, _ in ocr.split_word("Home>Charts", box)[0]], ["Home", "Charts"])
        self.assertEqual([p for p, _ in ocr.split_word("24›", box)[0]], ["24"])

    def test_signs_beside_numbers_are_text_and_dividers_are_not(self):
        def kept(*texts):
            # A "<" is lower than the words around it.
            words = [ocr.Word(t, 99.0, (60 * i, 4 * (t[0] in "<>"), 60 * i + 50, 20 - 4 * (t[0] in "<>")),
                              "textreader") for i, t in enumerate(texts)]
            return [w.text for w in ocr.signs(words, [w for w in words if ocr.plausible(w)])]

        self.assertEqual(kept("p", "<", "0.05"), ["<"])
        self.assertEqual(kept("Speed", "<=", "9"), ["<="])
        self.assertEqual(kept("0.5", "-", "1.5"), ["-"])
        self.assertEqual(kept("8", "|", "3"), ["|"])
        self.assertEqual(kept("24", ">"), [])
        self.assertEqual(kept("Home", ">", "Charts"), [])
        self.assertEqual(kept("Home", "|", "Shop"), [])
        self.assertEqual(kept("-", "Menu"), [])
        self.assertEqual(kept("size", "=", "MAU"), ["="])
        self.assertEqual(kept("=", "Menu"), [])
        self.assertEqual(kept("v4", "—"), ["—"])
        self.assertEqual(kept("Menu", "-"), [])
        number = ocr.Word("12", 99.0, (30, 0, 50, 20), "textreader")
        for height, words in ((13, 1), (19, 0)):
            sign = ocr.Word("<", 99.0, (10, 10 - height // 2, 20, 10 - height // 2 + height), "textreader")
            self.assertEqual(len(ocr.signs([sign, number], [number])), words)

    def test_marks_between_words_are_text_and_bullets_are_not(self):
        def kept(text, box, *words, conf=99.0):
            words = [ocr.Word("Word", 99.0, b, "textreader") for b in words]
            return len(ocr.marks([ocr.Word(text, conf, box, "textreader"), *words], words))

        left, right = (0, 10, 40, 26), (56, 10, 96, 26)
        self.assertEqual(kept("•", (46, 16, 50, 20), left, right), 1)
        self.assertEqual(kept("›", (46, 14, 50, 22), left, right), 1)
        self.assertEqual(kept("→", (46, 14, 50, 22), left, right), 0)
        self.assertEqual(kept("•", (46, 16, 50, 20), left), 0)               # a status light
        self.assertEqual(kept("•", (46, 16, 50, 20), right), 0)              # a list
        self.assertEqual(kept("•", (68, 16, 72, 20), left, (76, 10, 110, 26)), 0)    # a legend
        self.assertEqual(kept("•", (42, 12, 54, 24), left, right), 0)        # too large for type
        self.assertEqual(kept("•", (46, 23, 50, 27), left, right), 1)        # at the foot of the line
        self.assertEqual(kept("•", (46, 28, 50, 32), left, right), 0)
        self.assertEqual(kept("•", (46, 11, 50, 15), left, (56, 16, 96, 32)), 0)     # above one of the two
        self.assertEqual(kept("›", (46, 17, 48, 20), left, right), 0)        # too small for type
        self.assertEqual(kept("›", (44, 14, 53, 22), left, right), 0)        # wider than high
        self.assertEqual(kept("•", (46, 16, 50, 20), left, right, conf=60.0), 0)

    def test_a_doubtful_bullet_as_small_as_a_middle_dot_is_one(self):
        words = [ocr.Word("Word", 99.0, b, "textreader") for b in ((0, 10, 40, 26), (56, 10, 96, 26))]
        for conf, wide, text in ((73.0, 3, "·"), (73.0, 6, "•"), (99.0, 3, "•")):
            (dot,) = ocr.marks([ocr.Word("•", conf, (46, 16, 46 + wide, 16 + wide), "textreader"), *words], words)
            self.assertEqual(dot.text, text)

    def test_a_mark_joins_the_line_of_its_words(self):
        words = [self.word(t, b) for t, b in (("Pro", (0, 10, 30, 24)), ("·", (35, 17, 37, 19)),
                                              ("Business", (42, 10, 100, 24)))]
        self.assertEqual([[w.text for w in line.words] for line in ocr.group_lines(words)],
                         [["Pro", "·", "Business"]])

    @staticmethod
    def word(text, box):
        return ocr.Word(text, 99.0, box, "textreader", ink=box, color=(0, 0, 0), background=(255, 255, 255))

    def test_the_fonts_have_every_mark(self):
        for weight in textfit.WEIGHTS:
            self.assertFalse([c for c in ocr.MARKS | {"©", "=", "–", "—"}
                              if ord(c) not in typeface.Face(weight).cmap])

    def test_a_number_counts_only_when_the_recognisers_agree(self):
        def votes(*rows):
            return again.agreed([(t, c, 0, 5) for t, c in rows])

        five = [("7", 0.99)] * 5
        self.assertEqual(votes(*five, ("1", 0.5))[0], "7")
        self.assertIsNone(votes(*five, ("1", 0.7)))              # another one is fairly sure of a "1"
        self.assertIsNone(votes(*five[:4], ("1", 0.5), ("", 0)))
        self.assertIsNone(votes(*[("7", 0.9)] * 6))              # none is sure
        self.assertIsNone(votes(*[("7", 0.99)] * 2, *[("7", 0.9)] * 4))
        self.assertIsNone(votes(*[("", 0.0)] * 6))

    @staticmethod
    def badge(text="", ring=False):
        """A red badge with white ink on a white page."""
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (120, 80), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((40, 30, 62, 50), radius=5, fill=(231, 74, 59))
        if ring:
            draw.ellipse((46, 35, 56, 45), outline=(255, 255, 255), width=2)
        draw.text((51, 40), text, font=ImageFont.load_default(size=14), fill=(255, 255, 255), anchor="mm")
        return np.asarray(img)

    @staticmethod
    def says(text, ends=(0.0, 1.0)):
        """Three recognisers that read `text` in every picture, spread between two shares of its width."""
        a, b = ends
        step = (b - a) / max(1, len(text))

        def recogniser(crops):
            return [([(c, 0.99, a + i * step, a + (i + 1) * step) for i, c in enumerate(text)], None) for _ in crops]
        return mock.Mock(recognize=recogniser, second=recogniser, third=recogniser)

    def test_only_numbers_count_in_a_badge(self):
        def read(text, img):
            return again.missed_words(img, [], self.says(text))

        (word,) = read("7", self.badge("7"))
        self.assertEqual((word.text, word.light), ("7", True))
        self.assertTrue(textfit.trusted(word))
        self.assertTrue(41 < word.box[0] < word.box[2] < 62 and 31 < word.box[1] < word.box[3] < 50, word.box)
        self.assertEqual([w.text for w in read("3+", self.badge("3+"))], ["3+"])
        self.assertEqual(read("f", self.badge("f")), [])
        self.assertEqual(read("0", self.badge(ring=True)), [])
        self.assertEqual(again.missed_words(self.badge("7"), [word], None), [])     # read before

    @staticmethod
    def drawn(*ink, fill=(20, 10, 60, 40)):
        """A red badge at `fill` with white boxes of ink."""
        img = np.full((50, 90, 3), 255, np.uint8)
        x0, y0, x1, y1 = fill
        img[y0:y1, x0:x1] = (231, 74, 59)
        for x0, y0, x1, y1 in ink:
            img[y0:y1, x0:x1] = 255
        return img

    def test_a_badge_that_is_not_whole_is_not_read(self):
        def read(text, img):
            return [w.text for w in again.missed_words(img, [], self.says(text))]

        one, two = (33, 18, 37, 32), (42, 18, 46, 32)
        self.assertEqual(read("11", self.drawn(one, two)), ["11"])
        # A digit from edge to edge cuts the badge in two, and its right half is a badge with "1".
        self.assertEqual(read("1", self.drawn((26, 10, 30, 40), (42, 18, 46, 32))), [])
        # A digit that reaches the edge is not seen as lying on the badge.
        self.assertEqual(read("11", self.drawn(one, two, (48, 10, 52, 24))), [])
        # Ink that nobody read: the point of "1.1", a dot before "1", also where it touches the digit.
        self.assertEqual(read("11", self.drawn(one, two, (39, 30, 41, 32))), [])
        self.assertEqual(read("1", self.drawn((24, 20, 32, 28), (42, 18, 46, 32))), [])
        self.assertEqual(read("1", self.drawn((26, 20, 44, 28), (42, 18, 46, 32))), [])
        # Characters that are not digits in a row: "OO", a wide "1", "2⁵", "1," and "-7" in one piece.
        wide = self.drawn((24, 18, 37, 32), (42, 18, 55, 32))
        tall = self.drawn((28, 18, 37, 32), (42, 18, 51, 32))
        self.assertEqual([read(t, wide) for t in ("00", "80", "88", "81")], [[], [], ["88"], []])
        self.assertEqual([read(t, tall) for t in ("00", "80")], [[], ["80"]])
        self.assertEqual(read("11", self.drawn(one, (42, 18, 46, 26))), [])
        self.assertEqual(read("11", self.drawn(one, (42, 18, 46, 35))), [])
        self.assertEqual(read("7", self.drawn((30, 18, 48, 32))), [])
        # Two digits whose soft edges meet are still two.
        soft = self.drawn((28, 18, 37, 32), (42, 18, 51, 32))
        soft[24:26, 37:42] = (240, 128, 118)
        self.assertEqual(read("88", soft), ["88"])
        # In tiny print a comma melts into its neighbours.
        tiny = self.drawn((37, 22, 39, 29), (43, 22, 45, 29), fill=(20, 14, 60, 38))
        self.assertEqual(read("11", tiny), [])
        self.assertEqual(read("1+", tiny), ["1+"])

    def test_a_badges_digits_stand_in_a_row(self):
        def row(text, *ink):
            img = np.zeros((20, 40, 3), np.uint8)
            for x0, y0, x1, y1 in ink:
                img[y0:y1, x0:x1] = 255
            return again.one_piece_each(text, img, np.zeros(3))

        first, second = (2, 2, 10, 16), (14, 2, 22, 16)
        self.assertTrue(row("25", first, second))
        self.assertFalse(row("25", first, (14, 2, 19, 10)))                 # raised and smaller: "2⁵"
        self.assertFalse(row("25", first, (14, 8, 19, 16)))                 # smaller on the same foot
        self.assertFalse(row("25", first, (14, 5, 22, 19)))                 # as high but lower
        self.assertFalse(row("25", first, (11, 14, 13, 16), second))        # "2.5"
        self.assertFalse(row("25", first))
        self.assertTrue(row("2+", first, (14, 6, 20, 12)))

    def test_a_badge_holds_its_number_in_the_middle(self):
        def inks(img):
            return len(again.badge_inks(img, *again.flat_areas(img)))

        self.assertEqual(inks(self.drawn((38, 18, 43, 32))), 1)
        self.assertEqual(inks(self.drawn((22, 18, 27, 32))), 0)          # at the left
        self.assertEqual(inks(self.drawn((38, 11, 43, 19))), 0)          # at the top
        self.assertEqual(inks(self.drawn((38, 23, 41, 27))), 0)          # a dot
        self.assertEqual(inks(self.drawn((22, 22, 58, 29))), 0)          # a bar
        photo = self.drawn((38, 18, 43, 32))
        slope = np.abs(np.arange(40) - 20)[None, :, None] // 2             # soft light across it
        part = photo[10:40, 20:60]
        photo[10:40, 20:60] = np.where(part == 255, part, part - slope)
        self.assertEqual(inks(photo), 0)

    @staticmethod
    def line_of(text, arrow=False):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (200, 60), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((30, 20), text, font=ImageFont.load_default(size=18), fill=(0, 0, 0))
        if arrow:
            draw.line((94, 25, 99, 31, 94, 37), fill=(0, 0, 0), width=2)
        return np.asarray(img)

    def test_a_missed_word_is_found(self):
        def read(text, img, taken=(), ends=(0.0, 1.0)):
            return again.missed_words(img, [self.word("x", b) for b in taken], self.says(text, ends))

        plain = self.line_of("Portfol")
        (word,) = read("Portfol", plain)
        self.assertEqual((word.text, word.variant, word.light), ("Portfol", "voted", False))
        self.assertEqual(read("Portfol", plain, taken=[(40, 20, 60, 40)]), [])
        self.assertEqual(read("Por", plain), [])                 # short words are as often icons
        self.assertEqual(read("2026", plain), [])
        # The arrow behind the word isn't part of it, and stays in the picture.
        (short,) = read("Portfol", self.line_of("Portfol", arrow=True), ends=(0.1, 0.76))
        self.assertLessEqual(abs(short.box[2] - word.box[2]), 1)

    def test_two_words_in_one_ink_are_not_read(self):
        ((found, *_),) = again.readings(self.says("7 a"), [((0, 0, 9, 9), np.zeros((9, 9, 3), np.uint8), (0, 0, 0))])
        self.assertEqual(found[0], "7 a")
        ((found, *_),) = again.readings(self.says("7 ›"), [((0, 0, 9, 9), np.zeros((9, 9, 3), np.uint8), (0, 0, 0))])
        self.assertEqual(found[0], "7")

    def test_text_reader_words_get_a_second_look(self):
        first, second = self.word("7", (0, 0, 5, 9)), self.word("8", (9, 0, 14, 9))
        with mock.patch.object(ocr, "read_tr", return_value=[first, second]), \
                mock.patch.object(ocr, "tr_engine"), mock.patch.object(ocr, "measure", return_value=1), \
                mock.patch.object(again, "without_icons", side_effect=lambda s, words, e: words[1:]), \
                mock.patch.object(again, "missed_words", side_effect=lambda s, words, e: [first] * len(words)):
            from PIL import Image
            self.assertEqual(ocr.measured_words(Image.new("RGB", (20, 20)), reader="textreader"), [second, first])

    def test_marks_and_the_copyright_sign_are_read(self):
        def rows(*texts):
            boxes = [(0, 10, 50, 26), (56, 15, 60, 20) if "•" in texts else (56, 10, 70, 26), (76, 10, 120, 26)]
            boxes[2] = (66, 10, 110, 26) if "•" in texts else boxes[2]
            return [(t, 0.99, b, b, False) for t, b in zip(texts, boxes)]

        for text in "•©":
            with mock.patch.object(ocr, "tr_words", return_value=rows("Word", text, "Word")):
                self.assertIn(text, [w.text for w in ocr.read_tr(np.zeros((40, 200, 3), np.uint8))])

    def test_a_mark_is_a_word_that_does_not_count_for_lightness(self):
        from types import SimpleNamespace as New
        img = np.full((40, 200, 3), 128, np.uint8)
        found = [New(text="Word", confidence=0.99, box=(10, 10, 50, 26)),
                 New(text="•", confidence=0.99, box=(53, 16, 57, 20)), New(text="·", confidence=0.99, box=(59, 16, 63, 20))]
        with mock.patch.object(ocr, "tr_engine", return_value=New(read=lambda s: found)), \
                mock.patch.object(ocr, "mostly_light", side_effect=[False, True, True]), \
                mock.patch.object(ocr, "snap_word", side_effect=lambda s, b, others, n, light: (len(others), light)):
            rows = ocr.tr_words(img)
        self.assertEqual([r[0] for r in rows], ["Word", "•", "·"])
        self.assertEqual([r[3] for r in rows], [2, 2, 2])        # each keeps clear of the other two, once
        self.assertEqual([r[4] for r in rows], [False] * 3)

    def test_an_icon_read_as_a_digit_is_dropped(self):
        def recogniser(text):
            return lambda crops: [([(c, 0.9, 0.1, 0.9) for c in text], None) for _ in crops]

        words = [self.word("7", (46, 34, 56, 46)), self.word("Seven", (0, 0, 30, 10))]
        for texts, left in ((("7", "", ""), 2), (("", "→", ""), 1)):
            engine = mock.Mock(**dict(zip(("recognize", "second", "third"), map(recogniser, texts))))
            self.assertEqual(len(again.without_icons(self.badge("7"), words, engine)), left)
            doubtful = [replace(words[0], conf=80.0), words[1]]
            self.assertEqual(len(again.without_icons(self.badge("7"), doubtful, engine)), 1)

    @unittest.skipUnless(ocr.tr_available(), "needs text-reader")
    def test_a_number_in_a_badge_is_read(self):
        for text in ("7", "0", "12"):
            self.assertEqual([w.text for w in again.missed_words(self.badge(text), [], ocr.tr_engine())], [text])

    def test_a_piece_of_a_word_is_not_read_twice(self):
        from unittest import mock
        whole, piece, other = (0, 0, 60, 20), (42, 2, 60, 20), (80, 0, 98, 20)
        rows = [("a=5", 0.97, whole, whole, False), ("5", 0.99, piece, piece, False), ("5", 0.99, other, other, False)]
        with mock.patch.object(ocr, "tr_words", return_value=rows):
            self.assertEqual(sorted(w.text for w in ocr.read_tr(None)), ["5", "a=5"])

    def test_snap_word_widens_narrow_boxes_and_stops_at_a_divider(self):
        img = canvas((255, 255, 255), (60, 200))
        for x0, x1 in ((40, 43), (47, 51), (54, 60)):
            img[20:34, x0:x1] = 20
        box = (42.0, 16.0, 58.0, 38.0)         # ends inside the outer letters
        self.assertEqual(ocr.snap_word(img, box, [], 3)[0], (40, 20, 60, 34))
        img[:, 70:71] = 225                    # a pale divider beside the word
        self.assertEqual(ocr.snap_word(img, box, [], 3)[0], (40, 20, 60, 34))

    def test_the_side_of_a_field_beside_a_word_is_not_its_ink(self):
        img = canvas((255, 255, 255))
        for x in (100, 110, 120):
            img[104:118, x:x + 3] = (40, 60, 200)
        img[96:126, 128] = (40, 60, 200)
        self.assertEqual(ocr.snap(img, (98, 101, 126, 121), reach=6), (100, 104, 123, 118))

    def test_an_ornament_under_a_heading_is_not_its_ink(self):
        img = canvas((0, 0, 0), (200, 400))
        for x in range(60, 340, 40):                       # seven letters
            img[40:110, x:x + 26] = (204, 139, 36)
            img[52:98, x + 8:x + 18] = 0
        img[126:128, 50:180] = img[126:128, 220:350] = (180, 120, 30)
        cv2.circle(img, (200, 127), 7, (204, 139, 36), -1)
        for box in ((55, 30, 335, 140), (55, 34, 335, 134)):
            self.assertEqual(ocr.snap_word(img, box, [], 7)[0], (60, 40, 326, 110))
        # An underscore stands beside the letters, not under them.
        word = canvas((255, 255, 255), (120, 400))
        for x in (60, 100, 240, 280):
            word[30:80, x:x + 30] = 20
        word[88:91, 140:230] = 20
        self.assertEqual(ocr.snap(word, (55, 20, 315, 100)), (60, 30, 310, 91))
        # A line that is all there is, such as a dash, is ink.
        img[40:110] = 0
        img[70:73, 100:140] = 255
        self.assertEqual(ocr.snap(img, (95, 50, 145, 90)), (100, 70, 140, 73))

    def test_snapped_box_stays_the_ink_box(self):
        # The line below starts 1px under the word; measuring again would take it in.
        img = canvas((255, 255, 255), (60, 100))
        img[20:30, 20:60] = 20
        img[31:40, 20:60] = 20
        box = (20, 20, 60, 30)
        for snapped in (True, False):
            word = ocr.Word("Program", 99.0, box, "x", snapped=snapped)
            ocr.measure(word, img)
            self.assertEqual(word.ink == box, snapped)

    def test_a_dark_line_across_white_letters_is_not_ink(self):
        # A wire runs through the middle letter and out of the search region.
        img = canvas((140, 140, 140), (100, 200))
        img[:, 97:100] = 30
        for x in range(40, 160, 20):
            img[35:65, x:x + 12] = 255
        self.assertEqual(ocr.snap_word(img, (45, 30, 150, 70), [], 6), ((40, 35, 152, 65), True))
        # Under thin letters it can be most of the contrast; the other direction finds them.
        img = canvas((140, 140, 140), (100, 400))
        img[45:95] = 30
        for x in range(140, 260, 20):
            img[35:65, x:x + 2] = 255
        self.assertEqual(ocr.snap_word(img, (145, 30, 240, 70), [], 6), ((140, 35, 242, 65), True))

    def test_light_words_leave_the_dark_line_in_the_picture(self):
        img = canvas((140, 140, 140), (100, 200))
        img[48:52] = 0
        for x in range(40, 160, 20):
            img[35:65, x:x + 4] = 255
        word = ocr.Word("letter", 99.0, (40, 35, 144, 65), "x", snapped=True, light=True)
        full = ocr.measure(word, img)
        self.assertEqual(word.color, (255, 255, 255))
        self.assertTrue(full[40, 41])
        self.assertFalse(full[50, 50])

    def test_missing_text_reader_says_how_to_get_it(self):
        with mock.patch.object(ocr, "_TR", None), mock.patch.object(ocr, "tr_available", lambda: False):
            with self.assertRaisesRegex(RuntimeError, "requirements.txt"):
                ocr.tr_engine()

    def test_text_reader_words_drop_doubtful_scraps(self):
        img = canvas((255, 255, 255), (60, 300))
        for x in range(20, 280, 6):
            img[20:34, x:x + 3] = 20
        read = [("Torah", (20, 16, 70, 38), .99), ("&", (76, 16, 88, 38), .97), ("D9", (100, 16, 115, 38), .5),
                ("3", (130, 16, 136, 38), .99)]
        engine = mock.Mock()
        engine.read.return_value = [mock.Mock(text=t, box=b, confidence=c) for t, b, c in read]
        with mock.patch.object(ocr, "_TR", engine):
            self.assertEqual({w.text for w in ocr.read_tr(img)}, {"Torah", "&", "3"})

    @unittest.skipUnless(ocr.tr_available(), "needs text-reader")
    def test_text_reader_reads_words_on_the_glyphs(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (480, 120), (15, 23, 60))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((20, 30, 460, 90), radius=12, fill=(24, 86, 178))
        draw.text((40, 42), "Alpha 248 (3)", font=ImageFont.load_default(size=28), fill=(255, 255, 255))
        words = sorted(ocr.read_tr(np.asarray(img)), key=lambda w: w.box[0])
        self.assertEqual([w.text for w in words], ["Alpha", "248", "(3)"])
        for w in words:
            self.assertGreater(w.box[1], 40)
            self.assertLess(w.box[3], 82)


def measured(text, box, color=(0, 0, 0)):
    word = ocr.Word(text, 90.0, box, "test")
    word.ink, word.color = box, color
    return word


class RuleTests(unittest.TestCase):
    """Lines under and through words."""

    def drawn(self, items, size=20, color=(30, 60, 200), ground=(255, 255, 255)):
        """(picture, measured words) of `items`: (x, text, kind of line or None)."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        font = ImageFont.truetype(io.BytesIO(typeface.Face(400).ttf), size)
        picture = Image.new("RGB", (420, 70), ground)
        pen, words = ImageDraw.Draw(picture), []
        for x, text, kind in items:
            pen.text((x, 40), text, font=font, fill=color, anchor="ls")
            x0, y0, x1, y1 = font.getbbox(text, anchor="ls")
            if kind:
                top = {"u": 42, "s": 33}[kind]
                pen.rectangle((x, top, x + round(font.getlength(text)) - 1, top), fill=color)
                x0, x1, y1 = 0, round(font.getlength(text)), max(y1, 3 if kind == "u" else y1)
            words.append(ocr.Word(text, 95, (x + x0, 40 + y0, x + x1, 40 + y1), "test", snapped=True))
        source = np.asarray(picture)
        for w in words:
            ocr.measure(w, source)
        return source, words

    def test_lines_under_and_through_words_are_found(self):
        for text, kind in (("terms", "u"), ("Privacy", "u"), ("$50.00", "s"), ("HEAT", None), ("mean", None), ("well-known", None)):
            for color, ground in (((30, 60, 200), (255, 255, 255)), ((240, 240, 240), (20, 30, 40))):
                source, [word] = self.drawn([(30, text, kind)], color=color, ground=ground)
                rule = rules.find(word, source)
                self.assertEqual(rule and rule.kind, kind, text)
                if kind:
                    self.assertEqual((rule.top, rule.bottom, rule.color), (42 if kind == "u" else 33, 43 if kind == "u" else 34, color))

    def test_a_border_under_a_word_is_not_its_line(self):
        source, [word] = self.drawn([(30, "Total", "u")])
        source = source.copy()
        source[42, 10:300] = (30, 60, 200)
        clean, [kept] = rules.take_off(source, [word], lambda picture: self.fail("nothing to read again"))
        self.assertIsNone(kept.rule)
        self.assertTrue((clean == source).all())

    def test_a_struck_word_is_measured_without_its_line(self):
        plain, [bare] = self.drawn([(30, "$50.00", None)])
        source, [word] = self.drawn([(30, "$50.00", "s")])
        clean, [struck] = rules.take_off(source, [word], lambda picture: self.fail("a struck word is not read again"))
        self.assertEqual(struck.rule.kind, "s")
        self.assertLessEqual(max(abs(a - b) for a, b in zip(struck.ink, bare.ink)), 1)
        # Between the letters the line is gone, and their stems go on through it.
        self.assertLess(np.abs(clean.astype(int) - plain).mean(), 0.35 * np.abs(source.astype(int) - plain).mean())

    def test_underlined_words_are_read_again_and_the_others_kept(self):
        source, words = self.drawn([(30, "our", None), (80, "terms", "u")])
        plain, again = self.drawn([(30, "0ur", None), (80, "terms.", None)])
        clean, got = rules.take_off(source, words, lambda picture: again)
        self.assertEqual([(w.text, w.rule and w.rule.kind) for w in got], [("our", None), ("terms.", "u")])
        self.assertTrue((clean[42, 80:120] == 255).all())

    def test_one_line_under_two_words_covers_their_space(self):
        rule = rules.Rule("u", 42, 43, (0, 0, 0), (10, 90), (255, 255, 255))
        words = [ocr.Word(w, 95, (x, 25, x + 30, 40), "test", rule=r) for w, x, r in (("a", 10, rule), ("b", 50, rule), ("c", 95, None))]
        text = emit.Text([("a b c", (0, 0, 0))], 10, 40, 400, 20, ascent=18, box=(10, 25, 125, 40), words=words,
                         spans=[(15, 30, 0, 150, 1), (55, 30, 0, 150, 1), (110, 30, 0, 150, 1)])
        self.assertEqual(rules.put_back([text]), 2)
        html = emit.text_html(text, 0)
        self.assertIn('text-underline-offset:2px">a </u></span>', html)
        self.assertIn(">b</u> </span>", html)
        self.assertIn(">c</span>", html)
        for w in words[:2]:
            w.rule = rules.Rule("s", 33, 34, (0, 0, 0), (10, 90), (255, 255, 255))
        rules.put_back([text])
        self.assertIn("text-underline-offset:-7px;text-decoration-skip-ink:none", emit.text_html(text, 0))
        self.assertIn(">a</s> </span>", emit.text_html(text, 0))

    def test_a_line_sticks_out_past_the_soft_edges_of_the_letters(self):
        """In small print the outer strokes of a "22" reach the ends of its bar at a third of the ink."""
        share = np.zeros((9, 8))
        share[2:7, 1:7] = 1
        share[4] = 1
        self.assertTrue(rules.sticks_out(share, 4, 5, rules.SOFT))
        share[2, 0] = 0.35
        self.assertFalse(rules.sticks_out(share, 4, 5, rules.SOFT))
        self.assertTrue(rules.sticks_out(share, 4, 5, rules.SOFT_DIGIT))

    def test_feet_and_bars_of_letters_are_no_lines(self):
        for text in ("22", "1222", "2.22", "LEE", "ELLE", "BILL", "SELL", "44", "444", "HEAT", "e-e", "ft", "4ft", "#4"):
            for size in (12, 13, 14, 16, 18, 24, 28):
                source, [word] = self.drawn([(30, text, None)], size=size)
                self.assertIsNone(rules.find(word, source), (text, size))
        # Slabs that touch, and bars of digits in one row, whatever the typeface.
        for text, rows, columns in (("LEE", (39, 40), (30, 66)), ("44", (33, 34), (30, 52))):
            source, [word] = self.drawn([(30, text, None)])
            source = source.copy()
            source[rows[0]:rows[1], columns[0]:columns[1]] = (30, 60, 200)
            ocr.measure(word, source)
            self.assertIsNone(rules.find(word, source), text)

    def test_short_prices_and_a_link_before_a_full_stop_have_their_line(self):
        for text, kind in (("$5", "u"), ("12", "u"), ("10", "s"), ("$5", "s")):
            source, [word] = self.drawn([(30, text, kind)])
            rule = rules.find(word, source)
            self.assertEqual(rule and rule.kind, kind, text)
        source, [word] = self.drawn([(30, "here.", "u")])
        source = source.copy()
        source[42, word.ink[2] - 5:] = 255                      # the line ends before the full stop
        rule = rules.find(word, source)
        self.assertEqual(rule and rule.kind, "u")

    def test_a_word_that_the_second_reading_misses_is_kept(self):
        source, words = self.drawn([(30, "128", "u"), (90, "our", None)])
        clean, got = rules.take_off(source, words, lambda picture: [])
        self.assertEqual(sorted((w.text, w.rule and w.rule.kind) for w in got), [("128", "u"), ("our", None)])
        self.assertLess(next(w for w in got if w.rule).ink[3], 42)       # and measured without its line
        # A second reading that joins it with its neighbour would have the neighbour twice.
        long = ocr.Word("128our", 95, (30, 24, 120, 41), "test", snapped=True)
        ocr.measure(long, clean)
        _, got = rules.take_off(source, self.drawn([(30, "128", "u"), (90, "our", None)])[1], lambda picture: [long])
        self.assertEqual(sorted(w.text for w in got), ["128", "our"])

    def test_the_lower_number_of_a_fraction_is_not_read_again(self):
        source, [upper, lower] = self.drawn([(30, "128", "u"), (120, "360", None)])
        source = source.copy()
        source[44:62, 28:70] = source[25:43, 118:160]
        lower = ocr.Word("360", 95, tuple(v + d for v, d in zip(lower.ink, (-90, 19, -90, 19))), "test", snapped=True)
        ocr.measure(lower, source)
        _, got = rules.take_off(source, [upper, lower], lambda picture: [])
        self.assertEqual({w.text: w.rule and w.rule.kind for w in got}, {"128": "u", "360": None})

    def test_a_strike_in_another_colour_lies_on_top(self):
        rule = rules.Rule("s", 33, 35, (230, 0, 0), (10, 90), (255, 255, 255))
        words = [ocr.Word(w, 95, (x, 25, x + 30, 40), "test", rule=rule) for w, x in (("a", 10), ("b", 50))]
        text = emit.Text([("a b", (0, 0, 0))], 10, 40, 400, 20, ascent=18, box=(10, 25, 80, 40), words=words,
                         spans=[(15, 30, 0, 150, 1), (55, 30, 0, 150, 1)])
        rules.put_back([text])
        html = emit.text_html(text, 0)
        self.assertIn('text-decoration:none;position:relative">a<i style="position:absolute;left:0;width:40px;top:11px;height:2px', html)
        self.assertIn('>b<i style="position:absolute;left:0;width:100%', html)
        # Between two pixel rows a line of the text's own colour is paler, and stays behind the letters.
        rule.color = (120, 120, 120)
        rules.put_back([text])
        self.assertNotIn("<i ", emit.text_html(text, 0))

    def test_a_strike_may_cover_the_ends_of_a_price_in_part(self):
        source, [word] = self.drawn([(30, "$98.94", None)])
        source = source.copy()
        x0, _, x1, _ = word.ink
        source[33, x0:x1] = (30, 60, 200)
        source[33, [x0, x1 - 1]] = (200, 210, 240)
        rule = rules.find(word, source)
        self.assertEqual(rule and rule.kind, "s")

    def test_one_struck_digit_has_its_line(self):
        """The line goes on past the digit on both sides; no stroke of its own does."""
        for size in (13, 16, 20):
            source, [word] = self.drawn([(30, "7", None)], size=size)
            self.assertIsNone(rules.find(word, source))
            source = source.copy()
            x0, y0, x1, y1 = word.ink
            row = (y0 + y1) // 2
            source[row, x0 - 1:x1 + 1] = (30, 60, 200)
            struck = ocr.Word("7", 95, (x0 - 1, y0, x1 + 1, y1), "test", snapped=True)
            ocr.measure(struck, source)
            rule = rules.find(struck, source)
            self.assertEqual(rule and (rule.kind, rule.top, rule.bottom), ("s", row, row + 1), size)
        for digit in "0123456789":
            for size in (11, 13, 16, 20, 28):
                source, [word] = self.drawn([(30, digit, None)], size=size)
                self.assertIsNone(rules.find(word, source), (digit, size))

    def test_a_strike_may_cover_the_ends_of_a_short_price_in_part(self):
        source, [word] = self.drawn([(30, "12", None)])
        source = source.copy()
        x0, y0, x1, y1 = word.ink
        source[33, x0 - 1:x1 + 1] = (30, 60, 200)
        source[33, [x0 - 1, x1]] = (165, 177, 233)
        word = ocr.Word("12", 95, (x0 - 1, y0, x1 + 1, y1), "test", snapped=True)
        ocr.measure(word, source)
        rule = rules.find(word, source)
        self.assertEqual(rule and rule.kind, "s")

    def test_a_hatched_strip_under_a_word_is_no_line(self):
        source, [word] = self.drawn([(30, "Sale!", None)], size=41)
        source = source.copy()
        x0, _, x1, y1 = word.ink
        for r in range(5):
            columns = np.arange(x0, x1)
            source[y1 + 3 + r, columns[(columns + r) % 5 > 0]] = (30, 60, 200)
        self.assertIsNone(rules.find(word, source))

    def test_a_strip_ends_with_its_word(self):
        """Its space is part of the word's element, and a line over it makes the next price negative."""
        from render import Browser
        browser = Browser((300, 80))
        try:
            rule = rules.Rule("s", 33, 35, (230, 0, 0), (10, 60), (255, 255, 255))
            words = [ocr.Word(w, 95, (x, 25, x + 50, 40), "test", rule=r) for w, x, r in (("$49.90", 10, rule), ("$39.90", 70, None))]
            text = emit.Text([("$49.90 $39.90", (0, 0, 0))], 10, 40, 400, 16, ascent=16, box=(10, 25, 120, 40), words=words,
                             spans=[(25, 50, 0, 320, 6), (85, 50, 0, 320, 6)])
            rules.put_back([text])
            browser.load(emit.document("#fff", [], [], [text], size=(300, 80)))
            strip, ink = browser.evaluate("""() => { const s = document.querySelector('s'), r = document.createRange();
                r.selectNodeContents(s.firstChild); return [s.querySelector('i').getBoundingClientRect().toJSON(), r.getBoundingClientRect().toJSON()]; }""")
            self.assertAlmostEqual(strip["left"], ink["left"], delta=0.1)
            self.assertAlmostEqual(strip["right"], ink["right"], delta=0.1)
            self.assertAlmostEqual(strip["top"], 33, delta=0.1)
        finally:
            browser.close()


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

    def test_sound_wants_the_holes_of_the_letter(self):
        reg = np.zeros((80, 80), bool)
        reg[10:70, 10:70] = True
        reg[20:35, 25:55] = False             # an "e", much simplified
        closed = reg.copy()
        opened = reg.copy()
        opened[20:35, 55:80] = False          # its side is gone, and it is a "c"
        self.assertTrue(typeface.sound(closed, reg))
        self.assertFalse(typeface.sound(opened, reg))
        bar = np.zeros_like(reg)
        bar[10:70, 36:44] = True              # a "T" whose thin bar is lost
        tee = bar.copy()
        tee[10:18, 5:75] = True
        self.assertTrue(typeface.sound(tee, tee))
        self.assertFalse(typeface.sound(bar, tee))
        two = reg.copy()
        two[45:60, 25:55] = False             # a hole more is a style
        self.assertTrue(typeface.sound(two, reg))

    def test_a_six_that_looks_like_a_five_is_noticed(self):
        face = typeface.Face(400)
        _, _, origin = typeface.grid(face.box("6"), typeface.CELL)
        shape = typeface.grid(face.box("6"), typeface.CELL)[0].shape
        six, five = (face.coverage(c, origin, shape) for c in "65")

        def check(char, drawn, region):
            big = cv2.resize(drawn, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 0.5
            return typeface.turned_into(char, big, region, face, origin)

        self.assertEqual(check("6", five, six), "5")
        self.assertIsNone(check("6", six, six))
        self.assertIsNone(check("5", five, five))
        # Holes tell a rounder "6" or "9" than IESans's from a "0" or an "8".
        heights = {c: typeface.hole_heights(face.coverage(c, origin, shape) > 0.5) for c in typeface.DIGITS}
        self.assertEqual("".join(c for c, h in heights.items() if len(h) == 1), "0469")
        self.assertLess(heights["6"][0], 0.4)
        self.assertGreater(heights["9"][0], 0.6)
        self.assertEqual(len(heights["8"]), 2)
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        ys, xs = np.nonzero(six > 0.5)
        cy, cx, h, w = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2, np.ptp(ys) / 2, np.ptp(xs) / 2
        oval = np.hypot((yy - cy) / h, (xx - cx) / w) <= 1
        bowl = np.hypot((yy - cy - 0.35 * h) / (0.35 * h), (xx - cx) / (0.55 * w)) <= 1
        self.assertIsNone(check("6", (oval & ~bowl).astype(np.float32), six))

    def test_a_digit_is_never_drawn_as_another(self):
        """A misread number must not get the letters of the right one, which would hide the mistake."""
        from PIL import Image, ImageDraw, ImageFont

        for weight in (400, 700):
            face = typeface.Face(weight)
            other = ImageFont.load_default(size=face.upem / typeface.CELL)   # Aileron, bundled with Pillow
            for char in typeface.DIGITS:
                uu, _, (u0, v0) = typeface.grid(face.box(char), typeface.CELL)
                for shown in typeface.DIGITS:
                    img = Image.new("L", uu.shape[::-1], 0)
                    half = typeface.CELL / 2
                    ImageDraw.Draw(img).text(((half - u0) / typeface.CELL, (v0 + half) / typeface.CELL), shown,
                                             font=other, anchor="ls", fill=255)
                    for name, drawn in (("IESans", face.coverage(shown, (u0, v0), uu.shape)),
                                        ("Aileron", np.asarray(img, np.float32) / 255)):
                        t = typeface.Template(char, weight, drawn, np.ones_like(drawn), (u0, v0), 1, 4.0,
                                              size=20.0, plain=drawn)
                        with self.subTest(weight=weight, says=char, shows=shown, typeface=name):
                            traced = typeface.outline(t, face) is not None
                            if name == "IESans" or char != shown:
                                self.assertEqual(traced, char == shown)

    def test_sharpen_keeps_a_stroke_thinner_than_a_pixel(self):
        # A bar 0.6px thick between two stems, drawn on a grid of 10 cells to the pixel.
        real = np.zeros((90, 90), np.float32)
        real[10:80, 20:35] = real[10:80, 55:70] = 1.0
        real[41:47, 35:55] = 1.0
        seen = cv2.GaussianBlur(real, (0, 0), 5.0)
        full = np.ones_like(real)
        self.assertFalse((seen[30:60, 45] >= 0.5).any())
        sharp = typeface.sharpen(seen, full, 5.0)
        self.assertTrue((sharp[30:60, 45] >= 0.5).any())
        self.assertLess(sharp[20, 45], 0.1)                # and paper stays paper
        self.assertAlmostEqual(float((sharp[70] >= 0.5).sum()), 30, delta=2)

    def test_outline_falls_back_on_the_plain_average(self):
        face = typeface.Face(400)
        uu, _, origin = typeface.grid(face.box("l"), typeface.CELL)
        plain = face.coverage("l", origin, uu.shape).astype(np.float32)
        broken = plain.copy()
        ys = np.nonzero(plain.max(axis=1) > 0.5)[0]
        broken[ys[len(ys) // 2] - 6:ys[len(ys) // 2] + 6] = 0.0
        t = typeface.Template("l", 400, broken, np.ones_like(plain), origin, 1, 1.0, size=20.0)
        self.assertIsNone(typeface.outline(t, face))
        t.plain = plain
        self.assertEqual(len(typeface.outline(t, face)), 1)

    def test_lines_of_another_typeface_get_a_face_of_their_own(self):
        import io

        from PIL import Image, ImageDraw, ImageFont
        picture = Image.new("L", (700, 200), 0)
        nodes = []
        # Three lines the page sets at 400; the picture has the middle one much bolder.
        for row, (size, drawn) in enumerate(((30, 400), (30, 900), (26, 400))):
            font = ImageFont.truetype(io.BytesIO(typeface.Face(drawn).ttf), size)
            chars, pen, base = [], 20.0, 50 + 60 * row
            for char in "handgloves":
                ImageDraw.Draw(picture).text((pen, base), char, font=font, fill=255, anchor="ls")
                chars.append([char, pen, pen + font.getlength(char)])
                pen += font.getlength(char) + 12
            nodes.append(dict(size=size, line=[20, base, size], weight=400, color=[0, 0, 0], baseline=base, chars=chars))
        ink = np.asarray(picture)[..., None].repeat(3, axis=2)

        class Browser:
            def fresh(self): pass                       # noqa: E704
            def load(self, html): pass                  # noqa: E704
            def evaluate(self, js): return nodes        # noqa: E704
        texts = [emit.Text(runs=[("handgloves", (0, 0, 0))], x=20, baseline=n["baseline"], weight=400,
                           size=float(n["size"]), weights=[400]) for n in nodes]
        fitted, more = typeface.tell_apart(Browser(), "", 255 - ink, np.full_like(ink, 255), texts, {})
        other = emit.face_weight(400, 0, 1)
        self.assertEqual(more, 1)
        self.assertEqual([t.weight for t in texts], [400, other, 400])
        self.assertEqual([t.weights for t in texts], [[400], [other], [400]])
        self.assertEqual(list(fitted), [other])

    def test_menu_words_that_share_few_letters_are_one_typeface(self):
        def sketches(weight, words):
            shape, origin = (90, 90), (0, 2000)
            draw = {c: typeface.Face(weight).coverage(c, origin, (180, 180)) for w in words for c in w}
            seen = np.ones(shape, bool)
            return [{c: (cv2.resize(draw[c].astype(np.float32), shape), seen, 16.0) for c in w} for w in words]
        # "HOME" and "JOIN" share one letter, but both share three with a longer word.
        menu = ["HOME", "JOIN", "THEJOURNEYM"]
        kinds = typeface.kinds_of(sketches(400, menu) + sketches(900, ["SHEPHERDSINJOM", "HOMEJN"]), 2000)
        self.assertEqual(len(set(kinds[:3])), 1)
        self.assertEqual(len(set(kinds[3:])), 1)
        self.assertNotEqual(kinds[0], kinds[3])

    def test_one_uneven_line_is_not_another_typeface(self):
        words = [dict.fromkeys("abcd", (None, None, 16.0)) for _ in range(3)]

        def kinds(lines, off):
            with mock.patch.object(typeface, "unlike", lambda a, b, upem: dict.fromkeys(
                    "abcd", 0.05 if (a in lines) == (b in lines) else off)):
                return typeface.kinds_of(words, 2000)
        for k, word in enumerate(words):
            word["n"] = (k, None, 16.0)
        self.assertEqual(kinds(words[2:], 0.2), [0, 0, 0])
        self.assertEqual(kinds(words[2:], 0.3), [0, 0, 1])
        self.assertEqual(len(set(kinds(words[1:], 0.2))), 2)
        words[2].update(dict.fromkeys("abcd", (None, None, 40.0)))
        self.assertEqual(kinds(words[2:], 0.2), [0, 0, 1])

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

    class Widths:
        """Metrics.get for a face whose characters are 50 units wide, but "M" 90."""

        def get(self, pairs):
            out = []
            for text, _ in pairs:
                width = sum(90.0 if c == "M" else 50.0 for c in text)
                out.append([0.0, width, 70.0, 20.0, width, 90.0, 25.0])
            return out

    def test_learn_widths_finds_the_narrow_letter(self):
        # The design draws "M" at 0.85 of the font's width and everything else as it is.
        texts = []
        for i, line in enumerate(("My Module", "My Media", "Mentor Plan", "Learn More", "Notes and Plans") * 3):
            words = []
            for k, text in enumerate(line.split()):
                width = sum(76.5 if c == "M" else 50.0 for c in text) * 0.2
                words.append(ocr.Word(text, 99.0, (0, 0, 1, 1), "x", ink=(100 * k, 0, 100 * k + width, 14)))
            texts.append(emit.Text(runs=[(line, (0, 0, 0))], x=0, baseline=14, weight=400, size=20.0, words=words))
        widths = typeface.learn_widths(texts, self.Widths())
        self.assertAlmostEqual(widths["M"], 0.85, delta=0.05)
        for c, ratio in widths.items():
            if c != "M":
                self.assertAlmostEqual(ratio, 1.0, delta=0.05)
        self.assertEqual(typeface.learn_widths([], self.Widths()), {})

    def test_fitted_fonts_narrow_one_glyph_only(self):
        import io

        from fontTools.ttLib import TTFont
        self.assertEqual(typeface.fitted_fonts([400], {}), {})
        stock = typeface.Face(400)
        font = TTFont(io.BytesIO(typeface.fitted_fonts([400], {"M": 0.9})[400]))
        big, other = stock.cmap[ord("M")], stock.cmap[ord("o")]
        advance = stock.font["hmtx"][big][0]
        self.assertAlmostEqual(font["hmtx"][big][0], 0.9 * advance, delta=1)
        self.assertAlmostEqual(font["glyf"][big].xMax, 0.9 * stock.font["glyf"][big].xMax, delta=2)
        self.assertEqual(font["glyf"][big].yMax, stock.font["glyf"][big].yMax)
        self.assertEqual(font["hmtx"][other], stock.font["hmtx"][other])
        self.assertIn("IEPage", font["name"].getDebugName(1))
        faces = typeface.fitted_fonts([400], {"M": 0.9}, [0, 2])
        self.assertEqual(sorted(faces), [400, 402])
        font = TTFont(io.BytesIO(faces[402]))
        self.assertAlmostEqual(font["hmtx"][big][0], 0.9 * emit.NARROW[2] * advance, delta=1)
        self.assertAlmostEqual(font["hmtx"][other][0], emit.NARROW[2] * stock.font["hmtx"][other][0], delta=1)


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
            nodes.append(dict(size=self.SIZE, line=[0, 0, self.SIZE], weight=400, color=[0, 0, 0], baseline=self.BASE,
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

    @staticmethod
    def width(fonts):
        x0, _, x1, _ = typeface.Face(400, fonts[400]).box("l")
        return x1 - x0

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

    def test_a_letter_far_too_light_keeps_the_stock_glyph(self):
        self.assertEqual(self.rebuild([("l", self.stem(0.6))])[:2], ("l", []))
        # A light typeface's "1" has 0.41 of the ink of IESans's.
        self.assertEqual(self.rebuild([("l", self.stem(0.42))])[:2], ("l", []))
        self.assertEqual(self.rebuild([("l", self.stem(0.15))])[:2], ("", ["l400"]))

    def test_a_line_that_is_off_as_a_whole_keeps_its_letters(self):
        # A hanging "J" puts a line's baseline too low: all its letters end 4px up, and are its own.
        word = "UNEYH"
        self.assertEqual(self.rebuild([(c, self.letter(c, up=4)) for c in word])[:2], ("EHNUY", []))
        # One letter that is off by itself is not.
        rest = [(c, self.letter(c)) for c in "UNEY"]
        self.assertEqual(self.rebuild([*rest, ("H", self.letter("H", up=5))])[:2], ("ENUY", ["H400"]))

    def test_shorter_capitals_are_the_same_letters(self):
        def short(d, pen, font):
            d.text((pen, self.BASE), "N", font=font.font_variant(size=self.SIZE * 0.85), fill=255, anchor="ls")
        self.assertEqual(self.rebuild([("N", short)])[:2], ("N", []))

    def test_two_samples_that_disagree_are_not_averaged(self):
        same = [("l", self.stem(1.8)), ("l", self.stem(1.8))]
        self.assertEqual(self.rebuild(same)[:2], ("l", []))
        # Their average would be neither; the letter follows the first that is sound.
        thin = self.rebuild([("l", self.stem(0.7))])
        both = self.rebuild([("l", self.stem(0.7)), same[0]])
        self.assertEqual(both[:2], ("l", []))
        self.assertAlmostEqual(self.width(both[2]), self.width(thin[2]), delta=12)
        # One of two "6"s may be a misread "5". Whatever is drawn then is still a "6".
        self.assertEqual(self.rebuild([("6", self.letter("6"))] * 2)[:2], ("6", []))
        for shown in "589":
            _, _, fonts = self.rebuild([("6", self.letter("6")), ("6", self.letter(shown))])
            face = typeface.Face(400, fonts.get(400))
            uu, _, origin = typeface.grid(face.box("6"), typeface.CELL)
            holes = typeface.hole_heights(face.coverage("6", origin, uu.shape) > 0.5)
            self.assertEqual(len(holes), 1)
            self.assertLess(holes[0], 0.4)
        self.assertEqual(self.rebuild([("6", self.letter("5"))] * 2)[:2], ("", ["6400"]))
        broken = self.rebuild([("l", self.stem(gap=3)), same[0]])
        self.assertAlmostEqual(self.width(broken[2]), self.width(self.rebuild(same[:1])[2]), delta=12)

    def test_every_stroke_keeps_the_ink_the_picture_has(self):
        # A thin bar needs a low coverage to be traced; the stems must not grow with it.
        grid = np.zeros((60, 60), np.float32)
        grid[10:50, 10:18] = grid[10:50, 40:48] = 1
        grid[28:30, 10:48] = 1
        blurred = cv2.GaussianBlur(grid, (0, 0), 2.5)
        t = typeface.Template("H", 400, blurred, np.ones_like(grid), (0, 0), 1, 4.0, size=16, plain=blurred)
        big = cv2.resize(blurred, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        low = big >= 0.3
        thin = typeface.thinned(t, low)
        ink = 4 * float(blurred.sum())
        self.assertGreater(low.sum(), 1.15 * ink)
        self.assertLess(thin.sum(), 1.08 * ink)
        self.assertEqual(typeface.pieces(thin), typeface.pieces(low))
        self.assertTrue(thin[:, 58].any())

    def test_a_line_has_letters_and_gaps_of_its_own(self):
        """Two lines of one face, the second bolder and its letters further apart."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        size, words = 40, ("name", "mean")
        plain, bold = (ImageFont.truetype(io.BytesIO(typeface.Face(w).ttf), size) for w in (400, 800))
        picture, nodes, texts = Image.new("L", (300, 200), 0), [], []
        for row, (word, font) in enumerate(zip(words, (plain, bold))):
            base, pen, chars = 60 + 90 * row, 30.0, []
            for i, c in enumerate(word):
                ImageDraw.Draw(picture).text((pen + row * i, base), c, font=font, fill=255, anchor="ls")
                chars.append([c, pen, pen + plain.getlength(c) + 1])
                pen += plain.getlength(c) + 1
            nodes.append(dict(size=size, line=[30, base - 40, size], weight=400, color=[0, 0, 0], baseline=base, chars=chars))
            texts.append(emit.Text([(word, (0, 0, 0))], 30, base, 400, size, ascent=40, box=(30, base - 40, 200, base),
                                   words=[ocr.Word(word, (30, base - 40, 200, base), 95, 0)], spans=[(100, 140, 0, 350, 4)]))
        ink = np.asarray(picture)[..., None].repeat(3, axis=2)

        class Browser:
            def fresh(self): pass                       # noqa: E704
            def load(self, html): pass                  # noqa: E704
            def evaluate(self, js): return nodes        # noqa: E704
        fonts, report = typeface.rebuild(Browser(), "", 255 - ink, np.full_like(ink, 255), {}, texts)
        self.assertEqual(report["looks_like_another"], [])
        first, second = (typeface.Face(400, fonts[t.family, 400]) for t in texts)
        self.assertNotEqual(texts[0].family, texts[1].family)
        self.assertEqual({chr(c) for c in second.cmap}, set("mean"))

        def ink_of(face):
            uu, _, origin = typeface.grid(typeface.Face(400).box("n"), typeface.CELL)
            return float(face.coverage("n", origin, uu.shape).sum())
        self.assertGreater(ink_of(second), 1.25 * ink_of(first))
        # Each letter of "mean" stands a pixel further off than the last; that is in the gaps or the outlines.
        page = emit.font_faces([400], fonts)
        self.assertIn(f'font-family:"{texts[1].family}"', page)
        self.assertIn(f"{texts[1].family},IESans", emit.text_html(texts[1], 0))

    def line(self, letters, page=None):
        """(nodes, ink) of one line: the design has `letters` (char, size, x), the page even letters of 40 px."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        data = typeface.Face(400).ttf
        picture, pen, chars = Image.new("L", (400, 90), 0), 30.0, []
        for char, size, x in letters:
            ImageDraw.Draw(picture).text((x, self.BASE), char, font=ImageFont.truetype(io.BytesIO(data), size), fill=255, anchor="ls")
        plain = ImageFont.truetype(io.BytesIO(data), self.SIZE)
        for char in page or [c for c, _, _ in letters]:
            chars.append([char, pen, pen + plain.getlength(char)])
            pen += plain.getlength(char)
        node = dict(size=self.SIZE, line=[30, 20, self.SIZE], weight=400, color=[0, 0, 0], baseline=self.BASE, chars=chars)
        return [node], np.asarray(picture)[..., None].repeat(3, axis=2)

    def samples_of(self, nodes, ink):
        class Browser:
            def evaluate(self, js): return nodes        # noqa: E704
        samples = typeface.positions(Browser())
        maps = {(0.0, 0.0, 0.0): typeface.alpha_map(255 - ink.astype(np.float32), np.full_like(ink, 255, np.float32), (0, 0, 0))}
        return typeface.settle(samples, maps, {400: typeface.Face(400)})

    def test_letters_are_found_where_the_design_has_them(self):
        """Uneven gaps put the letters up to 12 px from the page's pens, onto their neighbours."""
        pens = [c[1] for c in self.line([(c, 40, 0) for c in "sml"])[0][0]["chars"]]
        at = {c: round(x) + off for c, x, off in zip("sml", pens, (0, 8, 12))}
        nodes, ink = self.line([(c, 40, x) for c, x in at.items()])
        for s in self.samples_of(nodes, ink):
            self.assertAlmostEqual(s.pen, at[s.char], delta=1.5)
            self.assertTrue(s.apart)

    def test_capitals_after_a_larger_first_letter_are_drawn_smaller(self):
        big = [("S", 40, 30), ("E", 40, 54), ("N", 40, 78), ("T", 40, 110)]
        small = [("S", 40, 30), ("E", 30, 54), ("N", 30, 74), ("T", 30, 100)]
        for letters, share in ((big, 1.0), (small, 0.75)):
            nodes, ink = self.line(letters)
            samples = self.samples_of(nodes, ink)
            self.assertEqual(samples[0].small, 1.0)
            for s in samples[1:]:
                self.assertAlmostEqual(s.small, share, delta=0.03)
        text = emit.Text([("SENT", (0, 0, 0))], 30, 60, 400, 40, ascent=40, box=(30, 20, 130, 60),
                         words=[ocr.Word("SENT", 95, (30, 20, 130, 60), "test")], spans=[(80, 100, 0, 250, 4)])

        class Browser:
            def fresh(self): pass                       # noqa: E704
            def load(self, html): pass                  # noqa: E704
            def evaluate(self, js): return nodes        # noqa: E704
        fonts, _ = typeface.rebuild(Browser(), "", 255 - ink, np.full_like(ink, 255), {}, [text])
        face = typeface.Face(400, fonts[text.family, 400])
        glyf, name = face.font["glyf"], face.cmap[ord("E")]
        smaller = {k: v for lookup in face.font["GSUB"].table.LookupList.Lookup for sub in lookup.SubTable
                   for k, v in getattr(sub, "mapping", {}).items()}
        self.assertAlmostEqual(glyf[smaller[name]].yMax / glyf[name].yMax, 0.75, delta=0.03)
        [feature] = [f for f in face.font["GSUB"].table.FeatureList.FeatureRecord if f.FeatureTag == "ccmp"]
        self.assertTrue(feature.Feature.LookupListIndex)

    def test_a_line_with_one_word_in_even_capitals_has_no_small_ones(self):
        """"SEN" in small capitals beside "ENT" without."""
        nodes, ink = self.line([("S", 40, 30), ("E", 30, 54), ("N", 30, 74)])
        more, beside = self.line([("E", 40, 230), ("N", 40, 254), ("T", 40, 286)])
        for c in more[0]["chars"]:
            c[1], c[2] = c[1] + 200, c[2] + 200
        self.assertEqual({s.small for s in self.samples_of(nodes + more, np.maximum(ink, beside))}, {1.0})

    def test_capitals_after_a_sign_stay_large_as_in_the_font(self):
        def follow(text):
            word = [typeface.Sample(c, 400, 20.0, 0.0, 40.0, (0, 0, 0), 0.0, 10.0) for c in text]
            small = {id(s) for s in typeface.after_first(word)}
            return "".join(c.lower() if id(s) in small else c for c, s in zip(text, word))
        for want in ("Seven", "(Online)", "T-Shirts", "O'neil's", "&", "12B", "R&D"):
            self.assertEqual(follow(want.upper()), want)
        self.assertEqual(typeface.after_first([typeface.Sample(c, 400, 20.0, 0, 40, (0, 0, 0), 0, 10) for c in "SEe"]), [])

    def test_small_capitals_of_accented_letters_and_of_none(self):
        """"É" is made of two glyphs, and a line's bold weight can hold only digits."""
        face = typeface.Face(400)
        font = typeface.Face(400, typeface.build_font(face, {}, set("AÉ"), {("A", "É" + typeface.SMALLER): 20.0}, small=0.75))
        glyf, name = font.font["glyf"], font.cmap[ord("É")]
        smaller = {k: v for lookup in font.font["GSUB"].table.LookupList.Lookup for sub in lookup.SubTable
                   for k, v in getattr(sub, "mapping", {}).items()}
        small = glyf[smaller[name]]
        self.assertAlmostEqual(small.yMax / glyf[name].yMax, 0.75, delta=0.01)
        self.assertEqual(sorted(typeface.Face(400, typeface.build_font(face, {}, set("12,"), {}, small=0.75)).cmap), sorted(map(ord, "12,")))

    def test_a_first_letter_is_not_centred_in_the_blank_before_it(self):
        """Only a letter inside its word has columns that end on both sides at its neighbours."""
        face = typeface.Face(400)
        x0, _, x1, _ = face.box("1")
        wide = [np.array([(x0, 0), (x0, 1400), (x1 + 300, 1400), (x1 + 300, 0)], float)]
        samples = [typeface.Sample(c, 400, 15.0, x, 40.0, (0, 0, 0), lo, hi, apart=True)
                   for c, x, lo, hi in (("1", 10.0, 6.0, 17.0), ("0", 19.0, 17.0, 32.0))]
        with mock.patch.object(typeface, "templates", return_value=[]):
            _, _, starts, _ = typeface.own_letters(samples, {}, face, {"1": wide}, 0.0)
        self.assertEqual(starts[samples[0].word], 0.0)

    def test_ink_above_a_word_makes_no_small_capitals(self):
        nodes, ink = self.line([("S", 40, 30), ("E", 40, 54), ("N", 40, 78), ("T", 40, 110)])
        ink = ink.copy()
        ink[16:18, 36:44] = 255
        self.assertEqual({s.small for s in self.samples_of(nodes, ink)}, {1.0})

    def test_thin_letters_side_by_side_get_columns_of_their_own(self):
        """A blank beside the first "l" must not end both of them."""
        ink = np.full(40, 0.0, np.float32)
        ink[[12, 15, 18]], ink[[16, 17]] = 8, 0.6
        first, _ = typeface.gap(ink, 13.2, 14.6)
        second, _ = typeface.gap(ink, 15.4, 16.8, first)
        self.assertGreaterEqual(second, first + 1)

    def test_a_line_whose_samples_disagree_keeps_the_shared_letter(self):
        """Two samples that are not one shape average into a letter drawn double."""
        face = typeface.Face(400)
        _, _, origin = typeface.grid(face.box("o"), typeface.CELL)
        shape = typeface.grid(face.box("o"), typeface.CELL)[0].shape
        ink = face.coverage("o", origin, shape).astype(np.float32)
        one = typeface.Template("o", 400, ink, np.ones_like(ink), origin, 2, 6.0, size=20, plain=ink)
        s = typeface.Sample("o", 400, 20.0, 10.0, 40.0, (0, 0, 0), 9.0, 22.0)
        for singles, own in (([], True), ([one, one], False)):
            with mock.patch.object(typeface, "templates", return_value=[typeface.replace(one, singles=singles)]), \
                    mock.patch.object(typeface, "alone", return_value=None):
                self.assertEqual("o" in typeface.own_letters([s], {}, face, {}, 0.0)[0], own)

    def test_samples_that_only_lie_apart_are_laid_on_one_of_them(self):
        from PIL import Image, ImageDraw, ImageFont
        import io
        face = typeface.Face(400)
        font = ImageFont.truetype(io.BytesIO(face.ttf), 20)
        for second, shift in (("a", 1.0), ("a", -1.5), ("s", None)):
            picture = Image.new("L", (100, 60), 0)
            pen = ImageDraw.Draw(picture)
            pen.text((20, 40), "a", font=font, fill=255, anchor="ls")
            big = Image.new("L", (800, 60 * 8), 0)
            ImageDraw.Draw(big).text(((50 + (shift or 0)) * 8, 320), second, font=font.font_variant(size=160), fill=255, anchor="ls")
            picture = np.maximum(np.asarray(picture), np.asarray(big.resize((100, 60), Image.BOX)))
            ink = picture.astype(np.float32)[..., None].repeat(3, axis=2)
            maps = {(0, 0, 0): typeface.alpha_map(255 - ink, np.full_like(ink, 255), (0, 0, 0))}
            samples = [typeface.Sample("a", 400, 20.0, x, 40.0, (0, 0, 0), x - 1, x + 12) for x in (20.0, 50.0)]
            t = typeface.Template("a", 400, None, None, None, 2, 5.0, singles=[None, None])
            with mock.patch.object(typeface, "outline", return_value=["contours"]):
                got = typeface.alone(t, samples, maps, face, 0.0)
            self.assertEqual(got, None if shift is None else ["contours"])
            if shift is not None:
                self.assertAlmostEqual(samples[1].shift[0], shift, delta=0.3)

    def test_gaps_are_added_to_the_kerning(self):
        face = typeface.Face(400)
        name = {c: face.cmap[ord(c)] for c in "AVo"}
        before = typeface.kerning(face.font, name["A"], name["V"])
        self.assertLess(before, 0)
        font = typeface.Face(400, typeface.build_font(face, {}, set("AVo"), {("A", "V"): 100.0, ("o", "A"): 7.0}))
        self.assertEqual(typeface.kerning(font.font, name["A"], name["V"]), before + 100)
        self.assertEqual(typeface.kerning(font.font, name["V"], name["A"]), typeface.kerning(face.font, name["V"], name["A"]))
        self.assertEqual(sorted(map(chr, font.cmap)), ["A", "V", "o"])

    def test_a_letter_that_looks_like_another_is_not_traced(self):
        """An "e" that was read as "c" must not be drawn as an "e", or nobody sees the wrong text."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        from pathlib import Path
        serif = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
        drawn = [typeface.Face(w).ttf for w in (400, 800)] + ([serif.read_bytes()] if serif.exists() else [])
        shown = "science nation place fever Fast East HANDS"
        for number, source in enumerate(drawn):
            # A page of 35 letters in a serif typeface holds too little to tell its "E" from its "F".
            for wrong in ("", "ec", "ce", "nh", "ao", "EF")[:5 if number == 2 else 6]:
                said = shown if not wrong else shown.replace(wrong[0], wrong[1], 1)
                font = ImageFont.truetype(io.BytesIO(source), 18)
                picture, chars, pen = Image.new("L", (640, 60), 0), [], 20.0
                for a, b in zip(shown, said):
                    ImageDraw.Draw(picture).text((pen, 40), a, font=font, fill=255, anchor="ls")
                    chars.append([b, pen, pen + font.getlength(a)])
                    pen += font.getlength(a)
                node = dict(size=18, line=[20, 20, 18], weight=400, color=[0, 0, 0], baseline=40, chars=chars)

                class Browser:
                    def evaluate(self, js): return [node]           # noqa: E704
                samples = typeface.positions(Browser())
                ink = np.asarray(picture, np.float32)[..., None].repeat(3, axis=2)
                found = typeface.misread(samples, {(0, 0, 0): typeface.alpha_map(255 - ink, np.full_like(ink, 255), (0, 0, 0))})
                at = shown.replace(" ", "").index(wrong[0]) if wrong else None
                if wrong:
                    self.assertIn(at, found, (number, wrong))
                # A right letter may be doubted too, such as the one that the wrong one looks like.
                self.assertLessEqual(len(found), 3, (number, wrong))

    def line_of_text(self, shown, said, size=18, weights=None):
        """Samples of a line drawn in IESans as `shown` and read as `said`, and its ink."""
        from PIL import Image, ImageDraw, ImageFont
        import io
        picture, nodes, pen = Image.new("L", (1000, 60), 0), [], 20.0
        for a, b, weight in zip(shown, said, weights or [400] * len(shown)):
            font = ImageFont.truetype(io.BytesIO(typeface.Face(weight).ttf), size)
            ImageDraw.Draw(picture).text((pen, 40), a, font=font, fill=255, anchor="ls")
            if not nodes or nodes[-1]["weight"] != weight:
                nodes.append(dict(size=size, line=[20, 20, size], weight=weight, color=[0, 0, 0], baseline=40, chars=[]))
            nodes[-1]["chars"].append([b, pen, pen + font.getlength(a)])
            pen += font.getlength(a)

        class Browser:
            def fresh(self): pass                       # noqa: E704
            def load(self, html): pass                  # noqa: E704
            def evaluate(self, js): return nodes        # noqa: E704
        return Browser(), 255 - np.asarray(picture)[..., None].repeat(3, axis=2)

    def test_a_digit_read_as_a_letter_is_not_traced(self):
        shown = "Oslo 2019 Il lot 1160 Ohio 10 mg"
        for at, char in ((6, "O"), (6, "o"), (7, "I"), (7, "l")):
            said = shown[:at] + char + shown[at + 1:]
            browser, ink = self.line_of_text(shown, said)
            maps = {(0, 0, 0): typeface.alpha_map(np.float32(ink), np.full_like(ink, 255, np.float32), (0, 0, 0))}
            found = typeface.misread(typeface.positions(browser), maps)
            self.assertIn(len(shown[:at].replace(" ", "")), found, said)

    def test_other_letters_do_not_vouch_for_a_misread_one(self):
        """With few letters of its kind on the page, the list of the nearest runs out of them."""
        for at, char in ((5, "n"), (8, "c")):
            shown = "born here"
            browser, ink = self.line_of_text(shown, shown[:at] + char + shown[at + 1:])
            maps = {(0, 0, 0): typeface.alpha_map(np.float32(ink), np.full_like(ink, 255, np.float32), (0, 0, 0))}
            self.assertIn(at - 1, typeface.misread(typeface.positions(browser), maps), char)

    def test_all_weights_of_a_line_get_a_font_or_none(self):
        """A browser draws a weight that the line's family lacks in one that it has."""
        shown, said = "Total:  ", "Total: x"           # nothing to trace the "x" from
        browser, ink = self.line_of_text(shown, said, weights=[700] * 6 + [400] * 2)
        text = emit.Text(runs=[(said, (0, 0, 0))], x=20.0, baseline=40.0, weight=700, size=18.0, ascent=20.0)
        fonts, report = typeface.rebuild(browser, "", ink, np.full_like(ink, 255), texts=[text])
        self.assertEqual({k[1] for k in fonts if isinstance(k, tuple)}, {400, 700})

    def test_a_letter_that_lost_its_tail_is_not_used(self):
        """Small print can lose the end of a "y", which leaves a "v"."""
        face = typeface.Face(400)
        for clip in (False, True):
            browser, ink = self.line_of_text("yoyo eye", "yoyo eye", 24)
            if clip:
                ink[41:] = 255
            maps = {(0, 0, 0): typeface.alpha_map(np.float32(ink), np.full_like(ink, 255, np.float32), (0, 0, 0))}
            own = typeface.own_letters(typeface.positions(browser), maps, face, {}, 0.0)[0]
            self.assertIn("o", own)
            self.assertEqual("y" in own, not clip)

    def test_a_small_line_keeps_the_digits_of_the_page(self):
        shown = "A1 proof 86.8 volume 750 ml"
        for size, digits in ((12, False), (20, True)):
            browser, ink = self.line_of_text(shown, shown, size)
            text = emit.Text(runs=[(shown, (0, 0, 0))], x=20.0, baseline=40.0, weight=400, size=float(size), ascent=20.0)
            own = typeface.rebuild(browser, "", ink, np.full_like(ink, 255), texts=[text])[1]["own_letters"]
            self.assertEqual(any(c.isdigit() for c in "".join(own.values())), digits, (size, own))

    def test_a_small_line_does_not_borrow_digits_of_another_look(self):
        face = typeface.Face(400)
        usual = {c: typeface.stock_contours(face, c) for c in "0123456789"}
        wide = {c: [(p - p.mean(axis=0)) * (1.5, 1) + p.mean(axis=0) for p in contours] for c, contours in usual.items()}
        browser, ink = self.line_of_text("Only 234 bottles", "Only 234 bottles", 13)
        maps = {(0, 0, 0): typeface.alpha_map(np.float32(ink), np.full_like(ink, 255, np.float32), (0, 0, 0))}
        for shared, plain in ((wide, True), (usual, False)):
            own = typeface.own_letters(typeface.positions(browser), maps, face, shared, 0.0)[0]
            self.assertEqual({c for c in own if c.isdigit()}, set("234") if plain else set())


def _browser_ready():
    if shutil.which("tesseract") is None:
        return False
    try:
        from render import Browser
        Browser().close()
        return True
    except Exception:
        return False


@unittest.skipUnless(_browser_ready() and ocr.tr_available(), "needs headless Chrome, Tesseract and text-reader")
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
    <p style="left:96px;top:300px;font-weight:400;font-size:24px;color:#374151">Dose &lt;5 mg for 0.5 - 1.5 hours, p &lt; 0.05</p>
    <p style="left:96px;top:350px;font-weight:400;font-size:24px;color:#374151">Order 68895 of 36609 and 1724</p>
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
            again, _ = build(design, None, "Round trip", holdout=True, browser=browser, log=lambda *_: None)
        self.assertLess(report["score"]["mae"], 4.0)
        self.assertLess(report["score"]["raster_coverage"], 0.05)
        for word in ("Dashboard", "Weekly", "Progress", "Lessons", "Continue", "learning"):
            self.assertIn(word, html)
        text = " ".join(re.sub(r"<[^>]+>", " ", html[html.index("<body"):]).split())
        self.assertIn("Dose &lt;5 mg for 0.5 - 1.5 hours, p &lt; 0.05", text)
        self.assertIn("Order 68895 of 36609 and 1724", text)
        self.assertEqual(html, again)
        self.assertIn("engine test artifact", html)
        self.assertIn('name="robots" content="noindex"', html)

    def test_any_picture_size(self):
        """A page is as large as its picture: narrow and tall, wide and low, or blank."""
        from PIL import Image

        from build import build
        from render import Browser

        page = self.PAGE.format(fonts=emit.font_faces([400, 700]))
        with tempfile.TemporaryDirectory() as tmp, Browser() as browser:
            design = Path(tmp) / "design.png"
            for size in ((1000, 1500), (1700, 500)):
                with self.subTest(size=size):
                    browser.resize(size)
                    browser.load(page.replace("width:1536px;height:864px",
                                              f"width:{size[0]}px;height:{size[1]}px"))
                    Image.fromarray(browser.capture()).save(design)
                    out = Path(tmp) / "out"
                    html, report = build(design, out, browser=browser, log=lambda *_: None)
                    with Image.open(out / "render.png") as render:
                        self.assertEqual(render.size, size)
                    self.assertEqual(report["score"]["viewport"], f"{size[0]}x{size[1]}@1x")
                    self.assertLess(report["score"]["mae"], 4.0)
                    self.assertIn("Lessons", html)
            Image.new("RGB", (300, 200), "white").save(design)
            html, report = build(design, None, browser=browser, log=lambda *_: None)
            self.assertEqual(report["score"]["mae"], 0)
            self.assertEqual(report["text_refine_history"], [0.0] * 4)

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
        patch = segment.Container((700, 405, 1000, 480), segment.Fill("solid", (218, 221, 226)),
                                  kind="patch")
        line = ((1100, 300, 1300, 301), None, np.full((1, 200, 4), (200, 150, 40, 255), np.uint8))
        speck = ((1100, 320, 1120, 340), None, np.full((20, 20, 4), (200, 150, 40, 255), np.uint8))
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
            seen, reach = [], segment.reach_edges

            def reach_edges(*args, wrong=None, **kw):
                seen.append(wrong[405:480, 700:1000].mean())
                return reach(*args, wrong=wrong, **kw)
            with mock.patch.object(segment, "patch_containers", return_value=[patch]), \
                    mock.patch.object(segment, "reach_edges", reach_edges), \
                    mock.patch.object(segment, "touch_ups", return_value=[line, speck]):
                html, report = build(path, None, browser=browser, log=lambda *_: None)

        # Only touch-ups that are images are listed; the line is drawn by CSS.
        self.assertEqual(report["touch_up_boxes"], [[1100, 320, 1120, 340]])
        self.assertEqual((report["touch_ups"], report["touch_up_lines"]), (2, 1))
        self.assertEqual(html.count('<img class="r"'), report["rasters"] + 1)
        # The page is drawn again with the patch before the pictures reach for it.
        self.assertEqual([round(float(v), 1) for v in seen], [0.0, 1.0])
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
