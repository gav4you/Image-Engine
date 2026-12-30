"""Does every letter and digit of the page still look like the one in the design?

One wrong digit changes a price, one wrong letter turns "Pay" into "Poy", yet a 6 drawn
like a 5 differs from it by a few pixels, less than two typefaces differ. So each letter
drawn in the page is held against its own original and against every other letter: the
design's own and a plain set. It is wrong when it looks clearly more like another letter
than like its original and than like any example of itself.
"""
import io
import string
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent.parent / "generator" / "fonts"
HIGH, WIDE = 24, 24
CLEARLY = 0.68         # how much nearer another letter has to be
SAME = 0.02            # so near to its original that no other letter needs a look
OWN = 6                # examples of each letter taken from the design
# Letters that differ only in height or not at all count as one.
ALIKE = ("Cc", "Oo", "Ss", "Vv", "Ww", "Xx", "Zz", "Uu", "Pp", "Kk", "IiljJ")
KIND = {c: next((a[0] for a in ALIKE if c in a), c) for c in string.ascii_letters + string.digits}


def ink(frame, box):
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = frame[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1].astype(np.float32)
    if min(crop.shape[:2]) < 4:
        return None
    ground = np.median(np.concatenate([crop[0], crop[-1]]), axis=0)
    crop = np.abs(crop - ground).max(axis=2)
    return np.clip(crop / max(np.percentile(crop, 98), 1), 0, 1)


def shape(m):
    """One letter's ink at a fixed height, in the middle of a fixed square."""
    ys, xs = np.nonzero((m > 0.3).any(axis=1))[0], np.nonzero((m > 0.15).any(axis=0))[0]
    if len(ys) < 4:
        return None
    m = m[:, xs[0]:xs[-1] + 1]
    m = m[ys[0]:ys[-1] + 1]
    w = max(1, min(WIDE, round(m.shape[1] * HIGH / m.shape[0])))
    out = np.zeros((HIGH, WIDE), np.float32)
    left = (WIDE - w) // 2
    out[:, left:left + w] = cv2.resize(m, (w, HIGH), interpolation=cv2.INTER_AREA if m.shape[0] > HIGH else cv2.INTER_LINEAR)
    return cv2.GaussianBlur(out, (0, 0), 1.0)


def spans(word, other=None):
    """Where the word's letters stand, as shares of the width of its ink, or None.

    A design without code has no places of its own: the page's, for the same text, stand in.
    """
    for w in (word, other):
        if w and len(w.get("letters") or []) == len(word["text"]):
            x0, x1 = w["box"][0], w["box"][2]
            return [((a - x0) / (x1 - x0), (b - x0) / (x1 - x0)) for a, b in w["letters"]]
    return None


def cut(frame, word, parts):
    """{position: (letter, shape)} for the letters and digits of a word."""
    m = ink(frame, word["box"]) if parts else None
    if m is None:
        return {}
    w = m.shape[1] - 2                         # ink() adds a pixel on each side
    found = {}
    for i, (c, (a, b)) in enumerate(zip(word["text"], parts)):
        if c in KIND:
            s = shape(m[:, max(0, round(1 + a * w)):max(0, round(1 + b * w))])
            if s is not None:
                found[i] = c, s
    return found


GAMMA = np.linspace(0.6, 1.6, 9, dtype=np.float32)


def apart(shapes, b):
    """How different each shape is from b, whatever its weight and a pixel of place."""
    a = np.stack(shapes)
    bs = b[None] ** GAMMA[:, None, None]
    pick = np.abs(bs.sum((1, 2))[None] - a.sum((1, 2))[:, None]).argmin(axis=1)
    b = bs[pick]
    return np.min([np.abs(a - np.roll(b, (dy, dx), (1, 2))).mean((1, 2)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)


@lru_cache
def plain_font(weight, size):
    font = TTFont(FONTS / f"IESans-{weight}.woff2")
    font.flavor = None
    raw = io.BytesIO()
    font.save(raw)
    raw.seek(0)
    return ImageFont.truetype(raw, size)


@lru_cache
def plain_letters():
    out = []
    for weight in (400, 700):
        for size in (15, 30):
            pen = plain_font(weight, size)
            for c in KIND:
                im = Image.new("L", (80, 80), 0)
                ImageDraw.Draw(im).text((15, 15), c, font=pen, fill=255)
                m = np.asarray(im, np.float32) / 255
                xs = np.nonzero((m > 0.15).any(axis=0))[0]
                out.append((c, shape(m[:, xs[0]:xs[-1] + 1])))
    return out


class Known:
    """Letters to hold a drawn one against: a plain typeface's and the design's own."""

    def __init__(self, truth, page_words=()):
        own = {}
        for word, twin in page_words:
            for c, s in cut(truth["frame"], word, spans(word, twin)).values():
                own.setdefault(c, []).append(s)
        self.all = plain_letters() + [(c, s) for c, many in own.items()
                                      for s in many[::max(1, len(many) // OWN)][:OWN]]
        self.names = np.array([c for c, _ in self.all])
        self.kinds = np.array([KIND[c] for c in self.names])
        self.digit = np.array([c.isdigit() for c in self.names])
        flat = np.stack([s.ravel() for _, s in self.all])
        self.flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)

    def nearest(self, shapes, c, look=8):
        """The nearest example of c and of any other letter, each as (distance, letter)."""
        s = np.stack([x.ravel() for x in shapes])
        near = (self.flat @ (s / np.linalg.norm(s, axis=1, keepdims=True)).T).max(axis=1)
        same = self.kinds == KIND[c]
        best = []
        for wanted in (same, ~same & (self.digit == c.isdigit())):
            order = np.argsort(np.where(wanted, -near, 2))[:min(look, wanted.sum())]
            best.append(min((apart(shapes, self.all[k][1]).min(), self.all[k][0]) for k in order))
        return best


def places(m, a, b):
    """The letter of the page that should stand between a and b, cut in a few places nearby."""
    w = m.shape[1] - 2
    for left in range(-2, 3):
        for right in range(-2, 3):
            x0, x1 = max(0, round(1 + a * w) + left), min(w + 2, round(1 + b * w) + right)
            if x1 - x0 >= max(2, 0.8 * (b - a) * w):      # half a digit looks like a 1
                s = shape(m[:, x0:x1])
                if s is not None:
                    yield s


def wrong(truth, page, t, p, known):
    """The first letter of the page's word p that looks like another one, as '6 like 5', or ''."""
    parts = spans(t, p)
    was = cut(truth["frame"], t, parts)
    m = ink(page["frame"], p["box"]) if was else None
    if m is None:
        return ""
    for i, (c, original) in sorted(was.items()):
        shapes = list(places(m, *(spans(p) or parts)[i]))
        if not shapes:
            continue
        own = apart(shapes, original).min()
        if own < SAME:
            continue
        (like, _), (far, other) = known.nearest(shapes, c)
        if far < CLEARLY * min(own, like):
            return f"{c} like {other}"
    return ""
