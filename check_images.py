"""Run locally with python check_images.py /path/to/private/images.

Requires Pillow. Reads PNG and WebP files without uploading or modifying them.
Only aggregate counts are printed. Compares decoded 8-bit RGBA, not metadata.
"""
import hashlib
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image


def check(path, counts, unique):
    data = path.read_bytes()
    unique.add(hashlib.sha256(data).digest())
    with Image.open(BytesIO(data)) as source:
        counts[source.format] += 1
        if source.n_frames != 1:
            raise ValueError("multiple frames")
        original = source.convert("RGBA")
    if original.getextrema()[3][0] < 255:
        counts["transparent"] += 1
    output = BytesIO()
    original.save(output, format="PNG")
    output.seek(0)
    with Image.open(output) as result:
        if (result.format != "PNG" or result.size != original.size
                or result.mode != "RGBA" or result.tobytes() != original.tobytes()):
            raise ValueError("round trip mismatch")
    counts["passed"] += 1


def main(folder):
    counts = Counter()
    unique = set()
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".png", ".webp"}:
            counts["tested"] += 1
            try:
                check(path, counts, unique)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                counts["failed"] += 1
                counts[type(exc).__name__] += 1
    print(dict(counts), "unique files:", len(unique))
    return 0 if counts["tested"] and not counts["failed"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit("Usage: python check_images.py DIRECTORY")
    sys.exit(main(Path(sys.argv[1])))
