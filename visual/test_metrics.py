import unittest
from PIL import Image
from run import SIZE, BANDS, metrics, error
from trial import evaluate


class MeasurementTests(unittest.TestCase):
    def test_all_channels(self):
        a = Image.new("RGB", (1, 1))
        b = Image.new("RGB", (1, 1), (6, 12, 18))
        self.assertEqual(error(a, b), 12)
        self.assertEqual(error(a, a), 0)
        with self.assertRaises(ValueError):
            error(a, Image.new("RGB", (2, 1)))

    def test_bands_tile_viewport(self):
        for role, boxes in BANDS.items():
            mask = Image.new("L", SIZE, 0)
            for box in boxes.values():
                self.assertIsNone(mask.crop(box).getbbox(), role)
                mask.paste(255, box)
            self.assertEqual(mask.getextrema(), (255, 255), role)

    def test_region_attribution(self):
        ref = Image.new("RGB", SIZE)
        changed = ref.copy()
        changed.paste((255,255,255), BANDS["Student"]["shortcuts"])
        d = metrics(ref, changed, "Student")
        self.assertEqual(d["shortcuts"], 255)
        self.assertEqual(d["title"], 0)
        self.assertEqual(d["cards"], 0)
        self.assertAlmostEqual(d["full"], 255 * 912 * 136 / (1536 * 864), places=5)


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.frames = [Image.new("RGB", (3, 1)) for _ in range(6)]
        for index in (2, 3):
            self.frames[index].putpixel((0, 0), (6, 6, 6))
        self.scores = [dict(title=6, full=2) if i not in (2, 3)
                       else dict(title=0, full=0) for i in range(6)]
        self.boxes = {"title": (0, 0, 1, 1)}

    def check_trial(self):
        return evaluate(self.frames, self.scores, self.boxes)["eligible"]

    def test_repeatable_improvement(self):
        self.assertTrue(self.check_trial())

    def test_changed_pixel_outside_target(self):
        for index in (2, 3):
            self.frames[index].putpixel((1, 0), (0, 0, 1))
        self.assertFalse(self.check_trial())

    def test_drift_in_last_rollback(self):
        self.frames[-1].putpixel((0, 0), (0, 0, 1))
        self.assertFalse(self.check_trial())

    def test_regression_in_second_target(self):
        self.boxes["other"] = (2, 0, 3, 1)
        for i, score in enumerate(self.scores):
            score["other"] = int(i in (2, 3))
        self.assertFalse(self.check_trial())


if __name__ == "__main__":
    unittest.main()
