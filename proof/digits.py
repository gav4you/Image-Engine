"""Does every digit of the page still look like the digit in the design?

One wrong digit changes a price or a phone number, yet a 6 drawn like a 5 differs from it
by a few pixels, less than two typefaces differ. So each digit drawn in the page is held
against its own original and against every other digit: the design's own and a plain set.
It is wrong when it looks clearly more like another digit than like its original.
"""
import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent.parent / "generator" / "fonts"
HIGH, WIDE = 24, 24
CLEARLY = 0.72         # how much nearer another digit has to be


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


def runs(frame, word):
    """The word's ink and where each of its letters starts and ends, as shares of its width."""
    if not any(c in "0123456789" for c in word["text"]):
        return None, []
    m = ink(frame, word["box"])
    if m is None:
        return None, []
    for level in (0.15, 0.3, 0.45):
        on = np.concatenate([[False], (m > level).any(axis=0), [False]]).astype(int)
        parts = list(zip(np.nonzero(np.diff(on) == 1)[0], np.nonzero(np.diff(on) == -1)[0]))
        if len(parts) == len(word["text"]):
            break
    else:                                      # small letters touch: cut near where a plain font ends each one
        ends = np.cumsum([advance(c) for c in word["text"]])
        ends = ends / ends[-1] * m.shape[1]
        rows, at = m.sum(axis=0), [0]
        for e in ends[:-1]:
            near = [x for x in range(int(e) - 1, int(e) + 3) if at[-1] + 2 <= x < m.shape[1] - 1]
            if not near:
                return None, []
            at.append(min(near, key=lambda x: (rows[x], abs(x - e))))
        parts = list(zip(at, at[1:] + [m.shape[1]]))
    return m, [(a / m.shape[1], b / m.shape[1]) for a, b in parts]


def cut(frame, word):
    """{position: (digit, shape)} for the digits of a word."""
    m, parts = runs(frame, word)
    found = {i: (c, shape(m[:, round(a * m.shape[1]):round(b * m.shape[1])]))
             for i, (c, (a, b)) in enumerate(zip(word["text"], parts)) if c in "0123456789"}
    return {i: v for i, v in found.items() if v[1] is not None}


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
def advance(c):
    return max(plain_font(400, 100).getlength(c), 1)


@lru_cache
def plain_digits():
    out = []
    for weight in (400, 700):
        for size in (15, 30):
            pen = plain_font(weight, size)
            for d in "0123456789":
                im = Image.new("L", (60, 60), 0)
                ImageDraw.Draw(im).text((10, 10), d, font=pen, fill=255)
                m = np.asarray(im, np.float32) / 255
                xs = np.nonzero((m > 0.15).any(axis=0))[0]
                out.append((d, shape(m[:, xs[0]:xs[-1] + 1])))
    return out


def known(truth):
    return plain_digits() + [v for w in truth["words"] for v in cut(truth["frame"], w).values()]


def places(m, a, b):
    """The letter of the page that should stand between a and b, cut in a few places nearby."""
    w = m.shape[1]
    for left in range(-2, 4):
        for right in range(-3, 3):
            x0, x1 = max(0, round(a * w) + left), min(w, round(b * w) + right)
            if x1 - x0 >= max(2, 0.8 * (b - a) * w):      # half a digit looks like a 1
                s = shape(m[:, x0:x1])
                if s is not None:
                    yield s


def wrong(truth, page, t, p, examples):
    """The first digit of the page's word p that looks like another one, as '6 like 5', or ''."""
    was = cut(truth["frame"], t)
    if not was:
        return ""
    _, parts = runs(truth["frame"], t)
    m = ink(page["frame"], p["box"])
    if m is None:
        return ""
    for i, (d, original) in sorted(was.items()):
        shapes = list(places(m, *parts[i]))
        if not shapes:
            continue
        own = apart(shapes, original).min()
        if own < 0.02:
            continue
        other = min((apart(shapes, e).min(), k) for k, e in examples if k != d)
        if other[0] < CLEARLY * own:
            return f"{d} like {other[1]}"
    return ""
