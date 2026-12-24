"""Keep comparisons anchored to the same project inputs."""
import json
import unittest
from pathlib import Path

from run import digest, history, REFS


class OriginalsTest(unittest.TestCase):
    def test_original_bytes(self):
        expected = json.loads(Path("visual/originals.json").read_text())
        files = [str(path) for role in REFS for path in history(role)]
        self.assertEqual(len(files), 30)
        self.assertTrue(set(files).issubset(expected))
        self.assertEqual(len(expected), 35)
        for path, known in expected.items():
            with self.subTest(path=path):
                self.assertEqual(digest(Path(path)), known)


if __name__ == "__main__":
    unittest.main()
