"""Multi-pass Tesseract OCR tuned for rendered UI designs.

Tesseract reads dark text on light backgrounds best, while dashboards mix both
polarities. Each image is read at 2x scale in grey and inverted grey, plus
adaptive-threshold passes that may add only sure, long words, and the passes
are merged. Every accepted word then gets a pixel-level glyph mask,
a tight ink box and an ink colour measured from the source image itself, so
later stages never depend on Tesseract's loose word boxes.
"""
from dataclasses import dataclass, field
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
import pytesseract


@dataclass
class Word:
    text: str
    conf: float
    box: tuple          # Tesseract box in source pixels (x0, y0, x1, y1)
    variant: str
    ink: tuple = None   # tight glyph box measured from pixels
    color: tuple = None
    background: tuple = None
    contrast: float = 0.0
    mask: object = None   # glyph pixels (dist >= 12) inside the padded box
    mask_at: tuple = None # (x, y) of the mask's top-left corner
    match: float = None   # synthesis correlation from textfit.verify_words


@dataclass
class Line:
    words: list
    ink: tuple
    runs: list = field(default_factory=list)   # [(text, color)] split by colour

    @property
    def text(self):
        return " ".join(w.text for w in self.words)


# The passes run as parallel Tesseract processes; OpenMP threads inside each
# would oversubscribe the cores and slow a page from seconds to minutes.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def _read(gray, scale, psm, variant, extra=""):
    data = pytesseract.image_to_data(gray, config=f"--psm {psm} {extra}".strip(),
                                     output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        conf = float(data["conf"][i])
        if not text or conf < 0:
            continue
        x, y = data["left"][i] / scale, data["top"][i] / scale
        w, h = data["width"][i] / scale, data["height"][i] / scale
        words.append(Word(text, conf, (int(x), int(y), int(np.ceil(x + w)),
                                       int(np.ceil(y + h))), variant))
    return words


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0.0


def plausible(word):
    """Reject icon glyphs that Tesseract reads as stray characters."""
    t = word.text
    letters = sum(c.isalnum() for c in t)
    if letters == 0:
        return False
    if word.conf >= 75:
        return True
    if len(t) == 1:
        return t.isdigit() and word.conf >= 60
    if word.conf < 45:
        return False
    # Mixed junk such as "a5", "©", "ao |" from icons and photo edges.
    if letters / len(t) < 0.6:
        return False
    return bool(re.search(r"[A-Za-z]{2,}|\d", t))


def measure(word, source):
    """Glyph mask, tight ink box, ink and background colour from pixels."""
    h, w = source.shape[:2]
    x0, y0, x1, y1 = word.box
    pad = 2
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(w, x1 + pad), min(h, y1 + pad)
    crop = source[Y0:Y1, X0:X1].astype(np.int16)
    if crop.size == 0:
        return None
    ring = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(ring, axis=0)
    dist = np.abs(crop - bg).max(axis=2)
    peak = dist.max()
    if peak < 30:
        return None
    mask = dist >= max(20, 0.3 * peak)
    ys, xs = np.nonzero(mask)
    strong = dist >= 0.8 * peak
    word.ink = (X0 + int(xs.min()), Y0 + int(ys.min()),
                X0 + int(xs.max()) + 1, Y0 + int(ys.max()) + 1)
    word.color = tuple(int(round(v)) for v in crop[strong].mean(axis=0))
    word.background = tuple(int(round(v)) for v in bg)
    word.contrast = float(peak)
    word.mask = dist >= 12
    word.mask_at = (X0, Y0)
    full = np.zeros((h, w), bool)
    full[Y0:Y1, X0:X1] = word.mask
    return full


def read_words(image, scale=2, psm=11, adaptive=True):
    """OCR both polarities and keep the most confident reading of each word.

    Tesseract's default global Otsu threshold can turn light text on a dark
    strip of an otherwise light page (a header, a button) into a solid block
    in either polarity. With `adaptive`, adaptive-Otsu and Sauvola passes add
    words the two main passes missed, but only confident, long ones: on
    photos those binarisations read a lot of texture as text.
    """
    rgb = image.convert("RGB")
    big = rgb.resize((rgb.width * scale, rgb.height * scale), Image.Resampling.LANCZOS)
    gray = big.convert("L")
    passes = [(gray, "gray", ""), (ImageOps.invert(gray), "invert", "")]
    if adaptive:
        passes += [(gray, "adaptive", "-c thresholding_method=1"),
                   (gray, "sauvola", "-c thresholding_method=2")]
    with ThreadPoolExecutor(len(passes)) as pool:
        runs = list(pool.map(lambda p: _read(p[0], scale, psm, p[1], p[2]), passes))
    kept = []
    for found in (runs[0] + runs[1], [w for run in runs[2:] for w in run]):
        extra = bool(kept)
        for word in sorted(found, key=lambda w: -w.conf):
            if not plausible(word):
                continue
            if extra and not confident_extra(word):
                continue
            if any(iou(word.box, k.box) > 0.3 or (extra and inside(word.box, k.box)) for k in kept):
                continue
            kept.append(word)
    return kept


def inside(a, b, slack=2):
    """Box a lies within box b, or b within a."""
    def within(p, q):
        return p[0] >= q[0] - slack and p[1] >= q[1] - slack and p[2] <= q[2] + slack and p[3] <= q[3] + slack
    return within(a, b) or within(b, a)


def confident_extra(word):
    """Extra passes add only sure, long words: on these dashboards their other
    finds were digits and fragments read from icons and photo texture."""
    t = word.text.strip(".,:;!?()")
    return word.conf >= 90 and len(t) >= 4 and t.isalpha()


def similar(c1, c2, tol=60):
    return max(abs(a - b) for a, b in zip(c1, c2)) <= tol


def group_lines(words):
    """Join words that share a baseline band and sit within a word gap."""
    words = sorted(words, key=lambda w: (w.ink[1] + w.ink[3]) / 2)
    lines = []
    for word in sorted(words, key=lambda w: w.ink[0]):
        x0, y0, x1, y1 = word.ink
        hgt = y1 - y0
        best = None
        for line in lines:
            last = line.words[-1]
            lx0, ly0, lx1, ly1 = line.ink
            lh = max(w.ink[3] - w.ink[1] for w in line.words)
            overlap = min(y1, ly1) - max(y0, ly0)
            gap = x0 - last.ink[2]
            if (overlap >= 0.5 * min(hgt, ly1 - ly0) and -2 <= gap <= 0.75 * max(hgt, lh)
                    and 0.45 <= hgt / max(lh, 1) <= 2.2):
                if best is None or gap < best[0]:
                    best = (gap, line)
        if best:
            line = best[1]
            line.words.append(word)
            lx0, ly0, lx1, ly1 = line.ink
            line.ink = (min(lx0, x0), min(ly0, y0), max(lx1, x1), max(ly1, y1))
        else:
            lines.append(Line([word], word.ink))
    for line in lines:
        runs = []
        for word in line.words:
            if runs and similar(runs[-1][1], word.color):
                text, color, n = runs[-1]
                mixed = tuple(round((c * n + d) / (n + 1)) for c, d in zip(color, word.color))
                runs[-1] = (text + " " + word.text, mixed, n + 1)
            else:
                runs.append((word.text, word.color, 1))
        line.runs = [(t, c) for t, c, _ in runs]
    lines.sort(key=lambda l: (l.ink[1], l.ink[0]))
    return lines


def glyph_mask(words, shape):
    """Union of the glyph masks of the given (measured) words."""
    mask = np.zeros(shape[:2], bool)
    for w in words:
        x, y = w.mask_at
        mh, mw = w.mask.shape
        mask[y:y + mh, x:x + mw] |= w.mask
    return mask


def measured_words(image, adaptive=True):
    """OCR words that carry a pixel measurement (ink box, colours, mask)."""
    source = np.asarray(image.convert("RGB"))
    return [w for w in read_words(image, adaptive=adaptive) if measure(w, source) is not None]
