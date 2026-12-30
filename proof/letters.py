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


def places(m, a, b, reach=2):
    """The letter that should stand between a and b, cut out in a few ways nearby: (shapes, clean).

    clean tells which cuts go through the least ink: a cut through an "o" leaves a "c".
    """
    w = m.shape[1] - 2                         # ink() adds a pixel on each side
    rows = np.pad(m.sum(axis=0), 1)
    cuts = []
    for left in range(-reach, reach + 1):
        for right in range(-reach, reach + 1):
            x0, x1 = max(0, round(1 + a * w) + left), min(w + 2, round(1 + b * w) + right)
            if x1 - x0 >= max(2, 0.8 * (b - a) * w):
                through = min(rows[x0], rows[x0 + 1]) + min(rows[x1], rows[x1 + 1])
                cuts.append((through, x0, x1))
    least = min(cuts, default=(0,))[0]
    out = [(s, through <= least + 0.03 * m.shape[0]) for through, x0, x1 in cuts if (s := shape(m[:, x0:x1])) is not None]
    return [s for s, _ in out], np.array([c for _, c in out], bool)


def cut(frame, word, parts):
    """{position: (letter, shapes)} for the letters and digits of a word."""
    m = ink(frame, word["box"]) if parts else None
    if m is None:
        return {}
    found = {i: (c, *places(m, a, b, 1)) for i, (c, (a, b)) in enumerate(zip(word["text"], parts)) if c in KIND}
    return {i: v for i, v in found.items() if v[2].any()}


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
            for c, shapes, clean in cut(truth["frame"], word, spans(word, twin)).values():
                own.setdefault(c, []).append(shapes[np.nonzero(clean)[0][clean.sum() // 2]])
        self.all = plain_letters() + [(c, s) for c, many in own.items()
                                      for s in many[::max(1, len(many) // OWN)][:OWN]]
        self.names = np.array([c for c, _ in self.all])
        self.kinds = np.array([KIND[c] for c in self.names])
        self.digit = np.array([c.isdigit() for c in self.names])
        flat = np.stack([s.ravel() for _, s in self.all])
        self.flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)

    def nearest(self, shapes, wanted, look=8):
        """The nearest of the wanted examples, as (distance, letter)."""
        s = np.stack([x.ravel() for x in shapes])
        near = (self.flat @ (s / np.linalg.norm(s, axis=1, keepdims=True)).T).max(axis=1)
        order = np.argsort(np.where(wanted, -near, 2))[:min(look, wanted.sum())]
        return min((apart(shapes, self.all[k][1]).min(), self.all[k][0]) for k in order)


def wrong(truth, page, t, p, known):
    """The first letter of the page's word p that looks like another one, as '6 like 5', or ''."""
    parts = spans(t, p)
    was = cut(truth["frame"], t, parts)
    m = ink(page["frame"], p["box"]) if was else None
    if m is None:
        return ""
    for i, (c, original, _) in sorted(was.items()):
        shapes, clean = places(m, *(spans(p) or parts)[i])
        if not clean.any():
            continue
        own = min(apart(shapes, s).min() for s in original)
        if own < SAME:
            continue
        same = known.kinds == KIND[c]
        like, _ = known.nearest(shapes, same)
        far, other = known.nearest([s for s, ok in zip(shapes, clean) if ok], ~same & (known.digit == c.isdigit()))
        if far < CLEARLY * min(own, like):
            return f"{c} like {other}"
    return ""
