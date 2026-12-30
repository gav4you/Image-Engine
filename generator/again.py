"""A second look at text that text-reader's line finders passed over.

They miss a lone number in a small badge, such as the "7" on a bell, and now
and then a word. Here the places are found from the picture's flat colours
instead, and each is cut out and given to text-reader's three recognisers,
twice, with a narrow and a wide margin. A wrong number is worse than a
picture of the right one, so only what they agree on counts.
"""
import re
from collections import Counter

import cv2
import numpy as np

from ocr import Word

SAME = 3              # most colour step between neighbours in one flat area; a gradient takes smaller ones
BADGE = (9, 44)       # px, height of a badge
SMALL = 300           # px; a flat area smaller than this is a letter's, or a part of one
MARGINS = (0.2, 0.45)  # of the ink's height, above and below it
VOTES = 5             # of the six readings that must agree
SURE = 0.95           # and three of them at least this sure
DISSENT = 0.6         # while no other reading is as sure as this
NUMBER = re.compile(r"\d{1,3}\+?")


def flat_areas(source):
    """(labels, areas) of the areas in which each pixel is nearly the colour of its neighbours.

    Pixels and the steps between them share one grid, so that two areas which
    touch at a sharp edge stay apart.
    """
    h, w = source.shape[:2]
    a = source.astype(np.int16)
    grid = np.zeros((2 * h - 1, 2 * w - 1), np.uint8)
    grid[::2, ::2] = 1
    grid[::2, 1::2] = np.abs(np.diff(a, axis=1)).max(axis=2) <= SAME
    grid[1::2, ::2] = np.abs(np.diff(a, axis=0)).max(axis=2) <= SAME
    n, labels = cv2.connectedComponents(grid, connectivity=4)
    labels = labels[::2, ::2]
    return labels, np.bincount(labels.ravel(), minlength=n)


def bounds(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def whole(source, box, own, far, inner, colour):
    """Whether an area is all of its badge and `inner` is all that stands on it.

    Lettering that reaches a small badge's edge cuts its fill apart, and what
    is left of "3.14" is a badge with "14". So no more of the same colour may
    lie beyond the area, and nothing else within its outline.
    """
    x0, y0, x1, y1 = box
    gap = max(4, (y1 - y0) // 3)
    a, b = max(0, x0 - gap), max(0, y0 - gap)
    around = np.abs(source[b:y1 + gap, a:x1 + gap].astype(np.int16) - colour).max(axis=2) <= 6
    around[max(0, y0 - 2 - b):y1 + 2 - b, max(0, x0 - 2 - a):x1 + 2 - a] = False
    if around.sum() > 2:
        return False
    hull = np.zeros(own.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(own.astype(np.uint8))), 1)
    hull = cv2.erode(hull, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return not (far & (hull > 0) & ~inner).any()


def badge_inks(source, labels, areas):
    """[(ink box, its pixels, fill colour)] of the small filled shapes that hold something in their middle."""
    out = []
    h, w = source.shape[:2]
    lo, hi = BADGE
    order = np.argsort(labels, axis=None, kind="stable")
    starts = np.concatenate([[0], np.cumsum(areas)])
    for i in np.flatnonzero((areas >= 0.35 * lo * lo) & (areas <= 3 * hi * hi)):
        ys, xs = np.divmod(order[starts[i]:starts[i + 1]], w)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if not (lo <= bh <= hi and lo <= bw <= 3 * bh and len(xs) >= 0.35 * bw * bh):
            continue
        fill = source[ys, xs].astype(np.int16)
        colour = np.median(fill, axis=0)
        if np.abs(fill - colour).max(axis=1).mean() > 1.5:       # a piece of a photograph
            continue
        crop = source[y0:y1, x0:x1].astype(np.int16)
        far = (np.abs(crop - colour).max(axis=2) > 24).astype(np.uint8)
        n, parts, stats, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
        inner = [k for k in range(1, n) if stats[k, 0] > 0 and stats[k, 1] > 0
                 and stats[k, 0] + stats[k, 2] < bw and stats[k, 1] + stats[k, 3] < bh]
        ink = np.isin(parts, inner)
        if not ink.any():
            continue
        a0, b0, a1, b1 = bounds(ink)
        if (b1 - b0 < max(5, 0.25 * bh) or a1 - a0 > 4 * (b1 - b0)
                or abs((b0 + b1) - bh) > 0.3 * bh + 2 or abs((a0 + a1) - bw) > 0.3 * bw + 3):
            continue
        own = np.zeros((bh, bw), bool)
        own[ys - y0, xs - x0] = True
        if not whole(source, (x0, y0, x1, y1), own, far > 0, ink, colour):
            continue
        near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        clean = np.where(near[..., None], crop, colour).astype(np.uint8)
        out.append(((x0 + a0, y0 + b0, x0 + a1, y0 + b1),
                    clean[max(0, b0 - 1):b1 + 1, max(0, a0 - 1):a1 + 1], colour))
    return out


def stray_inks(source, labels, areas, taken):
    """[(ink box, its pixels, background)] of what stands on a flat ground like a word and touches no `taken` box."""
    ink = areas[labels] < SMALL
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    joined = np.zeros(ink.shape, np.uint8)
    for x, y, w, h, _ in stats[1:].tolist():
        if 4 <= h <= 40 and w <= 60:
            side = int(0.35 * h) + 1
            joined[y:y + h, max(0, x - side):x + w + side] = 1
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out = []
    for x, y, w, h, _ in stats[1:].tolist():
        if not (6 <= h <= 45 and 1.5 * h <= w <= 14 * h):
            continue
        box = bounds(ink[y:y + h, x:x + w])
        x0, y0, x1, y1 = x + box[0], y + box[1], x + box[2], y + box[3]
        if any(x0 < b[2] + 2 and b[0] - 2 < x1 and y0 < b[3] + 2 and b[1] - 2 < y1 for b in taken):
            continue
        around = source[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3].astype(np.int16)
        rim = np.concatenate([around[0], around[-1], around[:, 0], around[:, -1]])
        ground = np.median(rim, axis=0)
        if (np.abs(rim - ground).max(axis=1) > 6).mean() <= 0.03:
            out.append(((x0, y0, x1, y1), source[y0:y1, x0:x1], ground))
    return out


def framed(pixels, ground, margin):
    """The pixels in a frame of their background: (picture, px added at the left)."""
    h, w = pixels.shape[:2]
    p, q = max(1, round(margin * h)), max(2, int(0.6 * h))
    out = np.empty((h + 2 * p, w + 2 * q, 3), np.uint8)
    out[:] = ground
    out[p:p + h, q:q + w] = pixels
    return out, q


def readings(engine, inks):
    """Per ink, its six readings: [(text, least confidence, first and last x within the ink)], first words only."""
    out = [[] for _ in inks]
    for margin in MARGINS:
        crops = [framed(pixels, ground, margin) for _, pixels, ground in inks]
        for recogniser in (engine.recognize, engine.second, engine.third):
            for found, (crop, side), (chars, _) in zip(out, crops, recogniser([c for c, _ in crops])):
                text = "".join(c[0] for c in chars)
                word = re.match(r"\S+", text)
                rest = text[word.end():] if word else ""
                if not word or any(c.isalnum() for c in rest):
                    found.append((text, min((c[1] for c in chars), default=0.0), 0, 0))
                    continue
                part = chars[:len(word.group())]
                found.append((word.group(), min(c[1] for c in part),
                              part[0][2] * crop.shape[1] - side, part[-1][3] * crop.shape[1] - side))
    return out


def one_piece_each(text, pixels, ground):
    """Whether the ink is as many pieces as the text has characters, and its digits look like digits in a row.

    The recognisers read "3.14", "1,2" and "2⁵" as whole numbers now and then,
    and a sign, a point or a stroke through the number melts into it in tight
    type. A piece too many, too wide, too low or too small gives them away.
    """
    far = np.abs(pixels.astype(np.int16) - ground).max(axis=2)
    for level in (24, 0.35 * far.max(), 0.5 * far.max()):       # soft edges join digits that stand close
        n, _, stats, _ = cv2.connectedComponentsWithStats((far > level).astype(np.uint8), connectivity=8)
        if n - 1 >= len(text):
            break
    if n - 1 != len(text):
        return False
    pieces = sorted(stats[1:].tolist())
    digits = [(c, *p[:4]) for c, p in zip(text, pieces) if c.isdigit()]
    high = max(h for *_, h in digits)
    low = max(y + h for _, _, y, _, h in digits)
    slack = max(1, 0.1 * high)
    for c, _, y, w, h in digits:
        # A ring or an "O" reads as "0" and a bar as "1"; in type both are taller than wide.
        widest = {"0": 1 / 1.15, "1": 0.7}.get(c, 0.95)
        if high - h > slack or low - (y + h) > slack or w > widest * h + (c != "0"):
            return False
    # In smaller type a comma melts into the digits beside it: "1,2" was a sure "12".
    return text != "00" and (len(digits) == 1 or high >= 8)


def agreed(found):
    """(text, confidence, readings) that the readings of one ink agree on, or None."""
    text, votes = Counter(f[0] for f in found).most_common(1)[0]
    same = [f for f in found if f[0] == text]
    if (not text or votes < VOTES or sum(f[1] >= SURE for f in same) < 3
            or any(f[1] >= DISSENT for f in found if f[0] != text)):
        return None
    return text, float(np.median([f[1] for f in same])), same


def without_icons(source, words, engine):
    """The words without the short numbers that hardly any recogniser reads again.

    An arrow was a sure "7", a ring of people an "8", and Hebrew letters "77".
    Cut out by itself a real number is read by at least two of the six, and by
    four where text-reader was less than 90% sure of it.
    """
    lone = [w for w in words if re.fullmatch(r"\d{1,4}", w.text)]
    inks = []
    for w in lone:
        x0, y0, x1, y1 = (int(v) for v in w.box)
        rim = source[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2]
        ground = np.median(np.concatenate([rim[0], rim[-1], rim[:, 0], rim[:, -1]]), axis=0)
        inks.append((w.box, source[y0:y1, x0:x1], ground))
    found = readings(engine, inks) if inks else []
    icons = [w for w, six in zip(lone, found)
             if sum(re.sub(r"\W", "", f[0]) == w.text for f in six) < (2 if w.conf >= 90 else 4)]
    return [w for w in words if not any(w is i for i in icons)]


def missed_words(source, words, engine):
    """Words of the picture that are not among `words`: numbers in badges, and words of four letters or more.

    In a badge, letters don't count: an "f" or an "i" there is as often an
    icon. Elsewhere numbers don't, since a chevron alone looks like a "7".
    """
    labels, areas = flat_areas(source)
    taken = [w.box for w in words]
    badges = [b for b in badge_inks(source, labels, areas)
              if not any(b[0][0] < t[2] and t[0] < b[0][2] and b[0][1] < t[3] and t[1] < b[0][3] for t in taken)]
    inks = badges + stray_inks(source, labels, areas, taken)
    if not inks:
        return []
    out = []
    for i, ((box, pixels, ground), found) in enumerate(zip(inks, readings(engine, inks))):
        sure = agreed(found)
        if not sure:
            continue
        text, confidence, same = sure
        x0, y0, x1, y1 = box
        if i < len(badges):
            if not NUMBER.fullmatch(text) or not one_piece_each(text, pixels, ground):
                continue
        else:
            if len(text) < 4 or not text.strip(".,:;!?").isalpha():
                continue
            # An arrow behind the word is not part of it.
            ink = np.abs(pixels.astype(np.int16) - ground).max(axis=2) > 24
            left, right = np.median([f[2] for f in same]), np.median([f[3] for f in same])
            n, parts, stats, centres = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
            letters = np.isin(parts, [k for k in range(1, n) if left - 2 <= centres[k][0] <= right + 2])
            if not letters.any():
                continue
            a0, b0, a1, b1 = bounds(letters)
            box = (x0 + a0, y0 + b0, x0 + a1, y0 + b1)
        light = bool(np.abs(pixels - np.asarray(ground)).max() and
                     pixels.reshape(-1, 3)[np.abs(pixels - np.asarray(ground)).max(axis=2).argmax()].sum() > np.sum(ground))
        word = Word(text, 100.0 * confidence, box, "voted", snapped=True, light=light)
        if not any(min(box[2], k.box[2]) > max(box[0], k.box[0]) and min(box[3], k.box[3]) > max(box[1], k.box[1])
                   for k in out):
            out.append(word)
    return out
