"""Verify that a lossless PNG round trip preserves every RGBA channel."""
import unittest
from io import BytesIO

from PIL import Image


class PNGTest(unittest.TestCase):
    def test_rgba_round_trip(self):
        pixels = [(31, 10, 250, 0), (1, 2, 3, 128), (255, 0, 4, 255),
                  (0, 255, 0, 1), (92, 46, 27, 254), (0, 0, 0, 255)]
        source = Image.new("RGBA", (3, 2))
        source.putdata(pixels)
        buffer = BytesIO()
        source.save(buffer, format="PNG")
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            self.assertEqual(decoded.format, "PNG")
            self.assertEqual(decoded.size, (3, 2))
            self.assertEqual(decoded.mode, "RGBA")
            self.assertEqual(decoded.tobytes(), source.tobytes())


if __name__ == "__main__":
    unittest.main()
