"""OCR tuned for rendered UI designs: text-reader, PP-OCRv6 or multi-pass Tesseract.

text-reader (https://github.com/gav4you/text-reader) reads the most words
correctly and leaves icons out. `read_tr` cuts its words at separators and
snaps their boxes to the glyphs.

Tesseract reads dark text on light backgrounds best, while dashboards mix both
polarities. Each image is read at 2x scale in grey and inverted grey, plus
adaptive-threshold passes that may add only sure, long words, and the passes
are merged. Every accepted word then gets a pixel-level glyph mask,
a tight ink box and an ink colour measured from the source image itself, so
later stages never depend on Tesseract's loose word boxes.

PP-OCRv6 (through RapidOCR, offline ONNX models) reads more words correctly,
but its boxes are line-height and a few pixels off, and it glues separators
such as "·" to the word before. `read_pp` splits its lines at spaces and
separators using per-character boxes and snaps each word to its glyphs. The
reader is chosen per build.
"""
from dataclasses import dataclass, field, replace
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps
import pytesseract

READERS = ("textreader", "ppocr", "tesseract")   # the first is the default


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
    snapped: bool = False # the box is already tight around the glyphs
    light: bool = None    # whether its ink is lighter than the background, where known
    match: float = None   # synthesis correlation from textfit.verify_words
    rule: object = None   # the line under or through it, a rules.Rule


@dataclass
class Line:
    words: list
    ink: tuple
    runs: list = field(default_factory=list)   # [(text, color)] split by colour
    row: tuple = None                          # the ink box of the line that this is a part of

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


def ink_distance(crop, bg, light=None):
    """Colour distance from the background, zero for what `light` (or dark) ink can't be.

    A colour about as light as the background is kept either way.
    """
    diff = crop - np.asarray(bg, np.float32)
    dist = np.abs(diff).max(axis=2)
    if light is None:
        return dist
    brighter = diff.sum(axis=2)
    return np.where((-brighter if light else brighter) > dist, 0, dist)


def box_side(ink, dist):
    """The columns at the ends of a word that hold the side of a box, not a letter.

    It is an upright line, thin and paler than the letters. It stands apart from
    them and reaches further than they do, both above and below.
    """
    found = np.zeros(ink.shape[1], bool)
    used = np.flatnonzero(ink.any(axis=0))
    if not len(used):
        return found
    groups = np.split(used, np.flatnonzero(np.diff(used) > 1) + 1)
    if len(groups) < 3:
        return found
    for end, rest in ((groups[0], groups[1:]), (groups[-1], groups[:-1])):
        rows, letters = (np.flatnonzero(ink[:, c].any(axis=1)) for c in (end, np.concatenate(rest)))
        if len(end) <= 3 and rows[0] <= letters[0] - 2 and rows[-1] >= letters[-1] + 2 and \
                len(rows) == rows[-1] - rows[0] + 1 and dist[:, end].max() <= 0.7 * dist[:, np.concatenate(rest)].max():
            found[end] = True
    return found


def measure(word, source):
    """Glyph mask, tight ink box, ink and background colour from pixels.

    A box that a reader's `snap` found is the ink box already. Measuring it
    again in the padded box would add the line below or, over a photograph,
    bright sky, and the text would come out too large and too light.
    """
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
    dist = ink_distance(crop, bg, word.light)
    peak = dist.max()
    if peak < 30:
        return None
    mask = dist >= max(20, 0.3 * peak)
    line = box_side(mask, dist)
    mask[:, line] = False
    ys, xs = np.nonzero(mask)
    strong = dist >= 0.8 * peak
    word.ink = (X0 + int(xs.min()), Y0 + int(ys.min()),
                X0 + int(xs.max()) + 1, Y0 + int(ys.max()) + 1)
    if word.snapped and not line.any():
        word.ink = word.box
    word.color = tuple(int(round(v)) for v in crop[strong].mean(axis=0))
    word.background = tuple(int(round(v)) for v in bg)
    word.contrast = float(peak)
    word.mask, word.mask_at = glyph_pixels(source, word.box, bg, pad, light=word.light)
    full = np.zeros((h, w), bool)
    mx, my = word.mask_at
    mh, mw = word.mask.shape
    full[my:my + mh, mx:mx + mw] = word.mask
    return full


GLYPH_LEVEL = 12   # colour distance from the background that counts as glyph
GLYPH_REACH = 3    # px past the padded box within which a word's glyphs are followed


def glyph_pixels(source, box, bg, pad=2, reach=GLYPH_REACH, light=None):
    """The glyph pixels a word's box holds, whole: (mask, top-left corner).

    OCR boxes cut glyphs short. A comma's tail or a descender's tip outside
    the box stayed in the plate and showed under the live text as a second,
    fainter mark ("Torah„"), and a neighbour's edge inside the box was cut
    out as a sliver. So the mask is made of connected glyph components: a
    component that lies within `pad + reach` of the box is taken whole when
    most of its ink, weighted by contrast, is inside the box, and left out
    whole when it is not, such as a period the reader did not read, which
    then stays in the plate. Ink that runs out of that window belongs to
    something larger, such as a border, and keeps only its part within
    `pad` of the box. That part has no side of a box in it: a line at either end
    of the word that runs on above and below it. `light` is as in `ink_distance`.
    """
    h, w = source.shape[:2]
    x0, y0, x1, y1 = box
    m = pad + reach
    E0, F0, E1, F1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    crop = source[F0:F1, E0:E1].astype(np.int16)
    dist = ink_distance(crop, bg, light)
    ink = dist >= GLYPH_LEVEL
    n, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    rim = np.zeros(n, bool)
    rim[np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = True
    rim[0] = False
    inside = np.zeros(ink.shape, bool)
    inside[max(0, y0 - F0):y1 - F0, max(0, x0 - E0):x1 - E0] = True
    padded = np.zeros(ink.shape, bool)
    padded[max(0, y0 - pad - F0):y1 + pad - F0, max(0, x0 - pad - E0):x1 + pad - E0] = True
    weight = np.where(ink, dist, 0).astype(np.float64)
    total = np.bincount(labels.ravel(), weights=weight.ravel(), minlength=n)
    held = np.bincount(labels[inside], weights=weight[inside], minlength=n)
    own = (held >= 0.5 * total) & ~rim
    own[0] = False
    rest = rim[labels] & padded
    tall = np.flatnonzero(ink[max(0, y0 - F0 - pad - 1):y1 - F0 + pad + 1].all(axis=0))
    left, right = tall[tall < x0 - E0 + pad], tall[tall >= x1 - E0 - pad]
    if len(left):
        rest[:, :left.max() + 1] = False
    if len(right):
        rest[:, right.min():] = False
    y, x = (slice(max(0, a - pad - o), b + pad - o) for a, b, o in ((y0, y1, F0), (x0, x1, E0)))
    rest[:, x][:, box_side(ink[y, x], dist[y, x])] = False
    return own[labels] | rest, (E0, F0)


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
    symbols = [w for w in runs[0] + runs[1] if w.text in SYMBOL_WORDS and w.conf >= 80]
    for word in sorted(symbols, key=lambda w: -w.conf):
        if between_words(word, kept) and not any(iou(word.box, k.box) > 0.3 for k in kept):
            kept.append(word)
    return kept


# Words without letters or digits that a line of text may hold. `plausible`
# rejects symbol-only words, because icons read as "&", ">" or "=" are common,
# so these count only between two words of a line, at their height. Otherwise
# the "&" of "Torah & Character" was neither live text nor kept in a picture,
# and it vanished from the page.
SYMBOL_WORDS = frozenset({"&", "+"})


def between_words(word, kept, sides=2):
    """A word with a kept word of about its height close on each side in its line.

    With `sides=1`, one side is enough.
    """
    x0, y0, x1, y1 = word.box
    h = y1 - y0
    left = right = False
    for k in kept:
        kx0, ky0, kx1, ky1 = k.box
        kh = ky1 - ky0
        if min(y1, ky1) - max(y0, ky0) < 0.6 * min(h, kh) or not 0.6 <= h / max(kh, 1) <= 1.5:
            continue
        if 0 <= x0 - kx1 <= 1.5 * kh:
            left = True
        if 0 <= kx0 - x1 <= 1.5 * kh:
            right = True
    return left + right >= sides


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


def coloured(words):
    """A line's text in runs of one colour, as [(text, colour)]."""
    runs = []
    for word in words:
        if runs and similar(runs[-1][1], word.color):
            text, color, n = runs[-1]
            mixed = tuple(round((c * n + d) / (n + 1)) for c, d in zip(color, word.color))
            runs[-1] = (text + " " + word.text, mixed, n + 1)
        else:
            runs.append((word.text, word.color, 1))
    return [(t, c) for t, c, _ in runs]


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
            # A dash or a dot is as low as its stroke, whatever the size of its line.
            level = 0.45 <= hgt / max(lh, 1) <= 2.2 or word.text in DASHES | MARKS | {"="} and hgt < lh
            if overlap >= 0.5 * min(hgt, ly1 - ly0) and -2 <= gap <= 0.75 * max(hgt, lh) and level:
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
        line.runs = coloured(line.words)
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


def measured_words(image, adaptive=True, reader="tesseract"):
    """OCR words that carry a pixel measurement (ink box, colours, mask)."""
    source = np.asarray(image.convert("RGB"))
    if reader == "tesseract":
        words = read_words(image, adaptive=adaptive)
    elif reader == "ppocr":
        words = read_pp(source)
    elif reader == "textreader":
        import again
        words = again.without_icons(source, read_tr(source), tr_engine())
        words += again.missed_words(source, words, tr_engine())
    else:
        raise ValueError(f"unknown reader {reader!r}; choose one of {', '.join(READERS)}")
    return [w for w in words if measure(w, source) is not None]


# --- PP-OCRv6 through RapidOCR ------------------------------------------------

# Drawn between words and never part of one. PP-OCRv6 glues the small ones to
# the word before ("Torah·Guidance·"); Tesseract reads them, if at all, as
# separate junk that `plausible` drops, so they stay in the plate either way.
SEPARATORS = frozenset("•·∙‧◦●○▪■□|│¦→←↑↓⇒⇐›‹»«▸▶►◂◀<>")

_PP = None


def pp_available():
    import importlib.util
    return importlib.util.find_spec("rapidocr") is not None and \
        importlib.util.find_spec("onnxruntime") is not None


def pp_engine():
    """RapidOCR with its bundled PP-OCRv6 models, built once per process."""
    global _PP
    if _PP is None:
        from rapidocr import RapidOCR
        _PP = RapidOCR(params={"Global.log_level": "error",
                               "Global.return_word_box": True,
                               "Global.return_single_char_box": True})
    return _PP


def quad_box(quad):
    q = np.asarray(quad, float).reshape(-1, 2)
    return (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))


def pp_lines(source):
    """[(text, [(char, score, box)])] for each line PP-OCRv6 reads in an RGB array.

    The characters are the line's non-space characters in order, each with a
    line-height box.
    """
    result = pp_engine()(np.ascontiguousarray(source[:, :, ::-1]))   # RapidOCR takes BGR
    lines = []
    for text, chars in zip(result.txts or (), result.word_results or ()):
        lines.append((text, [(c, float(s), quad_box(q)) for c, s, q in chars]))
    return lines


def split_line(text, chars):
    """Words and separators of one reader line: ([(word, score, box)], [box]).

    Spaces and separator symbols end a word; separators are returned apart,
    as boxes only. A word's box spans its characters' boxes and its score is
    their mean. If the characters do not line up with the text, the words
    share the span of all characters in proportion to their length.
    """
    if len(chars) != sum(not c.isspace() for c in text):
        if not chars:
            return [], []
        boxes = np.array([b for _, _, b in chars], float)
        x0, y0, x1, y1 = boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()
        score = float(np.mean([s for _, s, _ in chars]))
        cleaned = "".join(" " if c in SEPARATORS else c for c in text)
        out, total = [], max(1, len(cleaned))
        for part in re.finditer(r"\S+", cleaned):
            a, b = part.start() / total, part.end() / total
            out.append((part.group(), score, (x0 + a * (x1 - x0), y0, x0 + b * (x1 - x0), y1)))
        return out, []
    words, separators, run = [], [], []

    def flush():
        if run:
            boxes = np.array([b for _, _, b in run], float)
            words.append(("".join(c for c, _, _ in run), float(np.mean([s for _, s, _ in run])),
                          (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())))
            run.clear()

    it = iter(chars)
    for ch in text:
        if ch.isspace():
            flush()
            continue
        _, score, box = next(it)
        if ch in SEPARATORS:
            flush()
            separators.append(box)
        else:
            run.append((ch, score, box))
    flush()
    return words, separators


def off_the_rule(stats, keep, h):
    """The components in `keep` without a line ruled over or under the letters, and what stands on it.

    The loose box of a large heading reaches down to the ornament below it. As
    ink of the word, that would be taken out of the picture and never drawn.
    Nor is the side of a field beside the word a letter: it is taller than the text.
    """
    rows = lambda i: (stats[i, 1], stats[i, 1] + stats[i, 3])  # noqa: E731
    keep = [i for i in keep if stats[i, 2] > max(2, 0.08 * h) or stats[i, 3] <= 1.2 * h]
    letters = [i for i in keep if stats[i, 3] >= 0.35 * h]
    for i in keep:
        wide, high = stats[i, 2], stats[i, 3]
        if not letters or wide < max(24, 8 * high) or high > max(3, 0.08 * h):
            continue
        middle = sum(rows(i)) / 2
        if any(rows(k)[0] <= middle <= rows(k)[1] for k in letters):
            continue
        # An underscore has letters beside it, not over it.
        over = sum(max(0, min(stats[i, 0] + wide, stats[k, 0] + stats[k, 2]) - max(stats[i, 0], stats[k, 0]))
                   for k in letters)
        if over < 0.3 * wide:
            continue
        keep = [k for k in keep if k in letters or not rows(k)[0] <= middle <= rows(k)[1]]
    return keep


def snap(source, box, others=(), reach=0.0, level=0.3, light=None):
    """Tight ink box of the glyphs a reader placed in a loose line-height box.

    The background comes from the border of the reader's own box, not from a
    wider search region, whose edge can fall on another surface (the rim of a
    button) and turn that whole surface into "ink". Ink components are found
    in a region a text height wider than the box. One that runs out of that
    region, or is a solid block as large as the text (a pill, a badge, a
    bar), is not a glyph. The rest belong to the nearest of this box and the
    `others` on its line (the other words and the separators) by horizontal
    distance from their centre, and this word keeps those within `reach` of
    its box: PP-OCR boxes sit up to about half a character off the ink, so a
    first or last letter can fall just outside, while an icon beside the word
    lies farther out and a separator is nearer its own box. `level` is the
    share of the strongest contrast from which a pixel counts as ink. With
    `light` given, only what is lighter (or darker) than the background is ink.
    """
    H, W = source.shape[:2]
    x0, y0, x1, y1 = box
    h = y1 - y0
    if h < 3 or x1 - x0 < 2:
        return None
    X0, X1 = int(max(0, x0 - h)), int(min(W, np.ceil(x1 + h)))
    Y0, Y1 = int(max(0, y0 - 0.3 * h)), int(min(H, np.ceil(y1 + 0.3 * h)))
    bx0, by0 = max(X0, int(x0)), max(Y0, int(y0))
    bx1, by1 = min(X1, int(np.ceil(x1))), min(Y1, int(np.ceil(y1)))
    if bx1 - bx0 < 2 or by1 - by0 < 2:
        return None
    inner = source[by0:by1, bx0:bx1].astype(np.int16)
    ring = np.concatenate([inner[0], inner[-1], inner[:, 0], inner[:, -1]])
    dist = ink_distance(source[Y0:Y1, X0:X1].astype(np.int16), np.median(ring, axis=0), light)
    part = (slice(by0 - Y0, by1 - Y0), slice(bx0 - X0, bx1 - X0))
    peak = dist[part].max()
    if peak < 30:
        return None
    mask = (dist >= max(20, level * peak)).astype(np.uint8)
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)

    def gap(cx, b):
        return max(b[0] - cx, 0.0, cx - b[2])

    keep = []
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if ((x == 0 and X0 > 0) or (y == 0 and Y0 > 0) or
                (x + w == X1 - X0 and X1 < W) or (y + hh == Y1 - Y0 and Y1 < H)):
            continue
        if area >= 0.8 * w * hh and w >= 0.6 * h and hh >= 0.6 * h:
            continue
        cx, cy = centres[i][0] + X0, centres[i][1] + Y0
        if not y0 <= cy <= y1:
            continue
        d = gap(cx, box)
        if d > reach or any(gap(cx, o) < d for o in others):
            continue
        keep.append(i)
    keep = off_the_rule(stats, keep, h)
    if not keep:
        return None
    left = min(stats[i, 0] for i in keep)
    top = min(stats[i, 1] for i in keep)
    right = max(stats[i, 0] + stats[i, 2] for i in keep)
    bottom = max(stats[i, 1] + stats[i, 3] for i in keep)
    return (X0 + int(left), Y0 + int(top), X0 + int(right), Y0 + int(bottom))


REACH = 0.6   # of a character's width: how far outside its box a word's glyph may lie


def pp_words(source):
    """[(word, score, reader box, snapped box or None)] for every PP-OCRv6 word."""
    out = []
    for text, chars in pp_lines(source):
        words, separators = split_line(text, chars)
        boxes = [b for _, _, b in words] + separators
        for i, (word, score, box) in enumerate(words):
            others = boxes[:i] + boxes[i + 1:]
            reach = REACH * (box[2] - box[0]) / max(1, len(word))
            out.append((word, score, box, snap(source, box, others, reach)))
    return out


def keep_best(found):
    """Plausible words, most confident first, one per place."""
    kept = []
    for word in sorted(found, key=lambda w: -w.conf):
        if plausible(word) and not any(iou(word.box, k.box) > 0.3 for k in kept):
            kept.append(word)
    return kept


def read_pp(source):
    """PP-OCRv6 words, split at spaces and separators, boxes snapped to glyphs."""
    return keep_best([Word(text, 100.0 * score, tight, "ppv6", snapped=True)
                      for text, score, _, tight in pp_words(source) if tight is not None])


# --- text-reader (https://github.com/gav4you/text-reader) ---------------------

_TR = None


def tr_available():
    import importlib.util
    return importlib.util.find_spec("textreader") is not None


def tr_engine():
    """text-reader with its default settings, built once per process."""
    global _TR
    if _TR is None:
        if not tr_available():
            raise RuntimeError("text-reader is not installed: run `python -m pip install -r "
                               "generator/requirements.txt`, or choose --reader ppocr or tesseract")
        from textreader import TextReader
        _TR = TextReader()
    return _TR


def split_word(text, box):
    """A read word cut at separators: ([(part, box)], [(separator, box)]).

    text-reader gives one box per word, so the parts share its width in
    proportion to their length.
    """
    x0, y0, x1, y1 = box
    n = len(text)

    def place(a, b):
        return (x0 + a / n * (x1 - x0), y0, x0 + b / n * (x1 - x0), y1)

    if SIGN.fullmatch(text):
        return [(text, box)], []
    # "<5" and "x>=5" are one word, unlike "Home>Charts" and the chevron in "24>".
    kept = {i for m in re.finditer(r"[<>]=?(?=[-+.$€£]?\d)", text) for i in range(*m.span())}
    marks = [i for i, c in enumerate(text) if c in SEPARATORS and i not in kept]
    ends = [-1, *marks, n]
    parts = [(text[a + 1:b], place(a + 1, b)) for a, b in zip(ends, ends[1:]) if b > a + 1]
    return parts, [(text[i], place(i, i + 1)) for i in marks]


# Signs that a reader gives as words of their own, and that change what a number says.
DASHES = frozenset("-–—−")
SIGN = re.compile(r"[<>]=?|[=≤≥≠≈±×|]|[-–—−]")


def neighbours(word, kept, reach=1.5):
    """The kept words just before and after a word in its line, or None; `reach` in their heights."""
    x0, y0, x1, y1 = word.box
    line = [k for k in kept if k is not word and k.box[1] < (y0 + y1) / 2 < k.box[3]]
    before = [k for k in line if 0 <= x0 - k.box[2] <= reach * (k.box[3] - k.box[1])]
    after = [k for k in line if 0 <= k.box[0] - x1 <= reach * (k.box[3] - k.box[1])]
    return (max(before, key=lambda k: k.box[2], default=None),
            min(after, key=lambda k: k.box[0], default=None))


def signs(found, kept):
    """The lone signs among `found` that belong to the text, given the words `kept`.

    "p < 0.05" without its "<" says something else. The same marks are also
    icons and dividers: a chevron after "24", a bar between two labels. So a
    comparison counts before a number, a bar between two numbers, a dash or
    an equals sign between any two words, and a long dash also after the last
    word of a line. The reader is less sure of a lone "<" (0.86 on
    clean print), so that may be as doubtful as a short word.
    """
    out = []
    for w in found:
        if not SIGN.fullmatch(w.text) or w.conf < (75 if w.text[0] in "<>" else 90):
            continue
        y0, y1 = w.box[1], w.box[3]
        before, after = neighbours(w, kept)
        before = before.text if before else ""
        # The chevron of a pager ("‹ 12 ›") is about as tall as its number, a "<" two thirds.
        if after and w.text in "<>" and y1 - y0 > 0.92 * (after.box[3] - after.box[1]):
            continue
        after = after.text if after else ""
        number = re.match(r"[-+.$€£(]*\d", after)
        if (before and (after or w.text in "–—") if w.text in DASHES
                else number and re.search(r"\d\W*$", before) if w.text == "|"
                else number or w.text == "=" and before and after):
            out.append(w)
    return out


# Drawn between two words, as in "Torah • Guidance" and "Home › Charts".
MARKS = frozenset("•·›‹")


def marks(found, kept):
    """The lone marks among `found` that stand between two of the words `kept`.

    A dot is also a legend's key, a list's bullet or a status light, and an
    angle also opens a menu. A mark between words is as far from the one as
    from the other, and has the size and place that it has in type.
    """
    out = []
    for w in found:
        if w.text not in MARKS or w.conf < 70:
            continue
        before, after = neighbours(w, kept, 2.5)
        if not before or not after:
            continue
        x0, y0, x1, y1 = w.box
        gaps = sorted((x0 - before.box[2], after.box[0] - x1))
        tall = min(k.box[3] - k.box[1] for k in (before, after))
        if gaps[1] > 2 * gaps[0] + 3:
            continue
        wide, high = x1 - x0, y1 - y0
        if (max(wide, high) <= 0.6 * tall and abs(wide - high) <= max(1, 0.3 * tall) if w.text in "•·"
                else 0.3 * tall <= high <= 1.1 * tall and wide < high):
            # A doubtful bullet as small as a middle dot is one: they are read alike.
            doubtful = w.text == "•" and w.conf < 90 and max(wide, high) <= 0.27 * tall
            out.append(replace(w, text="·") if doubtful else w)
    return out


def cut(source, box):
    """The pixels of a box, at least one, as numbers that can be subtracted."""
    h, w = source.shape[:2]
    x0, y0 = min(max(0, int(round(box[0]))), w - 1), min(max(0, int(round(box[1]))), h - 1)
    return source[y0:max(int(round(box[3])), y0 + 1), x0:max(int(round(box[2])), x0 + 1)].astype(np.int16)


def border(source, box):
    """The pixels on the border of a box."""
    crop = cut(source, box)
    return np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])


def mostly_light(source, box):
    """Whether most of the strong contrast in a box is lighter than the median of its border."""
    diff = cut(source, box) - np.median(border(source, box), axis=0)
    dist = np.abs(diff).max(axis=2)
    return bool((diff.sum(axis=2) > 0)[dist >= 0.5 * dist.max()].mean() > 0.5)


def snap_word(source, box, others, letters, light=None):
    """The tight ink box of a word that text-reader placed at `box`, and whether its ink is light.

    Its boxes end at the middle of the outer letters, so they are a little
    narrower than the ink; a lone digit's is only 3 px wide. They are widened
    first, or the digit itself would count as background. Over a photograph
    the usual ink level can take in sky or stone that runs out of the search
    region, and the letters are lost with it, so stricter levels are tried
    too. Something dark can also cross white letters, or the reverse, so ink
    is only what is lighter, or only what is darker, than the background:
    first what `light` says, or most of the box's strong contrast, then the
    other. If the ink stays under 60% of the width of the reader's box, the
    widened box stands, without the empty rows above and below the letters.
    """
    h = box[3] - box[1]
    width = lambda b: b[2] - b[0]  # noqa: E731

    def widen(b):
        side = TR_SIDE * (b[3] - b[1])
        return (b[0] - side, b[1], b[2] + side, b[3])

    wide, others = widen(box), [widen(b) for b in others]
    first = mostly_light(source, wide) if light is None else light
    rim = border(source, wide)
    photo = np.median(np.abs(rim - np.median(rim, axis=0)).max(axis=1)) > 3
    best, lit = None, first
    for light in (first, not first):
        tight = None
        for level in (0.3, 0.5, 0.7):
            strict = snap(source, wide, others, TR_SIDE * h, level, light)
            # On a photo, a stricter level finds a wider box where the last one
            # lost a letter, and a much lower one where it took in texture.
            if strict and (tight is None
                           or (photo or width(tight) < 0.9 * width(box)) and width(strict) > width(tight) + 3
                           or photo and width(strict) >= 0.94 * width(tight)
                           and strict[3] - strict[1] <= 0.85 * (tight[3] - tight[1])):
                tight = strict
        if tight and (best is None or width(tight) > width(best)):
            best, lit = tight, light
        if best and width(best) >= 0.9 * width(box):
            return best, lit
    if letters < 2 or best and width(best) >= 0.6 * width(box):
        return best, lit
    return tuple(int(round(v)) for v in (wide[0], box[1] + 0.15 * h, wide[2], box[3] - 0.15 * h)), None


TR_SIDE = 0.18   # of the box's height: how far a word's ink may lie outside its text-reader box


def tr_words(source):
    """[(word, score, reader box, snapped box or None, light ink or None)] for every text-reader word.

    A mark that may stand between words is a word here too (see `marks`).
    """
    words, separators, dots = [], [], []
    for w in tr_engine().read(source):
        parts, cuts = split_word(w.text, w.box)
        words += [(text, w.confidence, box) for text, box in parts]
        separators += [box for text, box in cuts if text not in MARKS]
        dots += [(text, w.confidence, box) for text, box in cuts if text in MARKS]
    plain = len(words)          # the marks come last: they don't count for the lightness of a line
    words += dots

    def beside(a, b):
        return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])

    boxes = [b for _, _, b in words] + separators
    lit = [mostly_light(source, b) for _, _, b in words]
    out = []
    for i, (text, score, box) in enumerate(words):
        others = [b for j, b in enumerate(boxes) if j != i and beside(box, b)]
        letters = sum(c.isalnum() for c in text)
        # Words that stand together are all light or all dark.
        gap = 3 * (box[3] - box[1])
        near = [lit[j] for j, (_, _, b) in enumerate(words[:plain])
                if beside(box, b) and b[0] - box[2] <= gap and box[0] - b[2] <= gap]
        light = lit[i] if 2 * sum(near) == len(near) else 2 * sum(near) > len(near)
        out.append((text, score, box, *snap_word(source, box, others, letters, light)))
    return out


def read_tr(source):
    """text-reader words, cut at separators, boxes snapped to glyphs.

    It is nearly always sure of real words. A doubtful one or two characters
    long is an icon ("v", "D9"). It reads no icon as "&", "+", "/" or "©", so these
    count beside a single word too, as in "& Events" on a line of its own.
    """
    found = [Word(text, 100.0 * score, tight, "textreader", snapped=True, light=light)
             for text, score, _, tight, light in tr_words(source) if tight is not None]
    kept = keep_best([w for w in found if len(w.text) > 2 or w.conf >= 75])
    # A piece of a word read once more ("a=5" and its "5") would double a digit.
    kept = [w for w in kept if not any(len(w.text) < len(k.text) and w.text in k.text and inside(w.box, k.box)
                                       for k in kept)]
    symbols = [w for w in found if w.text in SYMBOL_WORDS | {"/", "©"} and w.conf >= 90]
    return kept + [w for w in symbols if between_words(w, kept, sides=1)] + signs(found, kept) + marks(found, kept)
