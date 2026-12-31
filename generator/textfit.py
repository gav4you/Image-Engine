"""Fit live text to the design: size, weight, spacing and position.

1. Canvas metrics (measureText at 100px) give each string's exact ink extent
   for every IESans weight, so font size, letter spacing, word spacing and the
   pen position follow analytically from the measured ink boxes.
2. Verification by synthesis: each OCR word is drawn with its fitted
   parameters and correlated with the design's own glyph coverage. Icons that
   Tesseract misread as words ("SS", "ey", "000") do not correlate and are
   dropped, so they stay in the image instead of becoming fake text.
3. Weight: every weight is drawn over the text-free plate in the line's
   colours, and the one closest to the design after a 2px blur wins, a
   lighter one on a near-tie.
4. Render refinement: whole-page renders try small offsets, sizes and
   spacings for every line at once and each line keeps the variant with the
   lowest local error.
"""
import base64
import itertools
import re
from dataclasses import replace

import cv2
import numpy as np

import ocr
from emit import NARROW, Text, face_weight, font_faces

WEIGHTS = (400, 500, 600, 700, 800, 900)
INK_BIAS = 0.0     # px added to measured ink extents (calibrated in tests)

MEASURE_JS = """async (items) => {
    for (const w of [...new Set(items.map(i => i[1]))])
        await document.fonts.load(`${w} 100px IESans`);
    const c = document.createElement('canvas').getContext('2d');
    return items.map(([text, w]) => {
        c.font = `${w} 100px IESans`;
        const m = c.measureText(text);
        return [m.actualBoundingBoxLeft, m.actualBoundingBoxRight,
                m.actualBoundingBoxAscent, m.actualBoundingBoxDescent, m.width,
                m.fontBoundingBoxAscent, m.fontBoundingBoxDescent];
    });
}"""

DRAW_JS = """async (items) => {
    const out = [];
    const cv = document.createElement('canvas');
    for (const [text, w, size, ls, ws, x, y, W, H] of items) {
        cv.width = W; cv.height = H;
        const c = cv.getContext('2d');
        c.font = `${w} ${size}px IESans`;
        c.letterSpacing = `${ls}px`;
        c.wordSpacing = `${ws}px`;
        c.fillStyle = '#000';
        c.fillText(text, x, y);
        const d = c.getImageData(0, 0, W, H).data;
        const a = new Uint8Array(W * H);
        for (let i = 0; i < W * H; i++) a[i] = d[4 * i + 3];
        let s = '';
        for (let i = 0; i < a.length; i += 8192)
            s += String.fromCharCode.apply(null, a.subarray(i, i + 8192));
        out.push(btoa(s));
    }
    return out;
}"""


def font_page(fonts=None):
    weights = sorted({*WEIGHTS, *(fonts or {})})
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{font_faces(weights, fonts)}"
            "</style></head><body style='font-family:IESans'>"
            + "".join(f"<span style='font-weight:{w}'>Aa</span>" for w in weights)
            + "</body></html>")


class Metrics:
    """Cache of canvas text metrics at 100px."""

    def __init__(self, browser):
        self.browser = browser
        self.cache = {}

    def get(self, pairs):
        todo = sorted({p for p in pairs if p not in self.cache})
        if todo:
            for p, m in zip(todo, self.browser.evaluate(MEASURE_JS, [list(p) for p in todo])):
                self.cache[p] = m
        return [self.cache[p] for p in pairs]

    def __call__(self, text, weight):
        return self.get([(text, weight)])[0]


def coverage(source, box, bg, ink):
    """Glyph coverage 0..1 of the design inside box, from ink/background colours."""
    x0, y0, x1, y1 = box
    crop = source[y0:y1, x0:x1].astype(np.float32)
    bg = np.array(bg, np.float32)
    ink = np.array(ink, np.float32)
    span = ink - bg
    denom = float((span ** 2).sum())
    if denom < 1:
        return np.zeros(crop.shape[:2], np.float32)
    return np.clip(((crop - bg) * span).sum(axis=2) / denom, 0, 1)


def _weighted_median(values, weights):
    order = np.argsort(values)
    v, wt = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    cum = np.cumsum(wt)
    return float(v[np.searchsorted(cum, cum[-1] / 2)])


def solve(m, words, ink, metrics, weight):
    """Analytic size, letter spacing, word spacing and pen position for a line.

    With several words the size and baseline are character-weighted medians of
    per-word estimates, so one misread icon at the start of a line (a
    magnifier read as "Q") cannot inflate the whole line.
    """
    x0, y0, x1, y1 = ink
    L, R, A, D = m[:4]
    text = " ".join(w.text for w in words)
    iw = (x1 - x0) + INK_BIAS
    size = ((y1 - y0) + INK_BIAS) / max((A + D) / 100, 1e-3)
    baseline = y0 + A * size / 100
    wm = metrics.get([(w.text, weight) for w in words]) if len(words) > 1 else None
    if wm:
        sizes, bases, counts = [], [], []
        for w, (_, _, wa, wd, *_rest) in zip(words, wm):
            if wa + wd > 1:
                s_w = ((w.ink[3] - w.ink[1]) + INK_BIAS) / ((wa + wd) / 100)
                sizes.append(s_w)
                bases.append(w.ink[1] + wa * s_w / 100)
                counts.append(len(w.text))
        if len(sizes) >= 2:
            size = _weighted_median(sizes, counts)
            baseline = _weighted_median(bases, counts)
    num = den = 0.0
    if len(words) > 1 or len(words[0].text) > 1:
        wm = wm or metrics.get([(w.text, weight) for w in words])
        for w, (wl, wr, *_rest) in zip(words, wm):
            n = len(w.text)
            if n >= 2:
                num += (w.ink[2] - w.ink[0] + INK_BIAS) - size * (wl + wr) / 100
                den += n - 1
    letter = num / den if den else 0.0
    letter = float(np.clip(letter, -0.12 * size, 0.25 * size))
    spaces = text.count(" ")
    rest = iw - size * (L + R) / 100 - letter * (len(text) - 1)
    word = rest / spaces if spaces else 0.0
    word = float(np.clip(word, -0.3 * size, 1.5 * size))
    return dict(size=size, letter=letter, word=word,
                x=x0 + L * size / 100, baseline=baseline,
                ascent=round(m[5] * size / 100), em_ascent=m[5] / 100)


def draw(browser, jobs):
    """Rasterise (text, weight, size, ls, ws, x, y, W, H) jobs; alpha 0..1 maps."""
    out = []
    for i in range(0, len(jobs), 200):
        chunk = jobs[i:i + 200]
        for job, data in zip(chunk, browser.evaluate(DRAW_JS, chunk)):
            W, H = job[7], job[8]
            out.append(np.frombuffer(base64.b64decode(data), np.uint8).reshape(H, W) / 255.0)
    return out


def correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


BLUR = 2.0              # px; Gaussian sigma when comparing drawn and designed ink
WEIGHT_TOLERANCE = 0.03  # a lighter weight within 3% of the lowest error wins


def composite_error(alpha, source, plate, box, colours, blur=0.0):
    """Pixel error of drawing alpha over the text-free plate in the best run colour.

    With blur, both sides are smoothed first. The references are generated
    images whose letterforms only approximate any font, so strokes never line
    up exactly; unsmoothed error then rewards the thinnest weight, because a
    thin stroke that misses costs less than a correct one that misses. Smoothed
    error compares how much ink sits where, which is what weight decides.
    """
    x0, y0, x1, y1 = box
    src = source[y0:y1, x0:x1].astype(np.float32)
    under = plate[y0:y1, x0:x1].astype(np.float32)
    a = alpha[..., None].astype(np.float32)
    if blur:
        src = cv2.GaussianBlur(src, (0, 0), blur)
    best = None
    for c in colours:
        pred = under * (1 - a) + np.array(c, np.float32) * a
        if blur:
            pred = cv2.GaussianBlur(pred, (0, 0), blur)
        err = np.abs(pred - src).mean(axis=2)
        best = err if best is None else np.minimum(best, err)
    return float(best.mean())


def score(browser, metrics, source, groups, weight, pad=3, plate=None):
    """Fit and draw each (words, ink, bg, colour[, colours]) group at one weight, or one each.

    Returns the fits and, per group, (correlation with the design's glyph
    coverage, smoothed composite error over the plate, or None without one).
    """
    h, w = source.shape[:2]
    weights = weight if isinstance(weight, list) else [weight] * len(groups)
    pairs = [(" ".join(x.text for x in g[0]), v) for g, v in zip(groups, weights)]
    ms = metrics.get(pairs)
    fits, jobs, boxes = [], [], []
    for (words, ink, bg, color, *_), m, weight in zip(groups, ms, weights):
        fit = solve(m, words, ink, metrics, weight)
        x0, y0 = max(0, ink[0] - pad), max(0, ink[1] - pad)
        x1, y1 = min(w, ink[2] + pad), min(h, ink[3] + pad)
        fits.append(fit)
        boxes.append((x0, y0, x1, y1))
        jobs.append([" ".join(x.text for x in words), weight, fit["size"], fit["letter"],
                     fit["word"], fit["x"] - x0, fit["baseline"] - y0, x1 - x0, y1 - y0])
    drawn = draw(browser, jobs)
    scores = []
    for (words, ink, bg, color, *rest), box, alpha in zip(groups, boxes, drawn):
        error = None
        if plate is not None:
            error = composite_error(alpha, source, plate, box, rest[0] if rest else [color],
                                    blur=BLUR)
        scores.append((correlation(alpha, coverage(source, box, bg, color)), error))
    return fits, scores


SHORT_WORDS = set("""a i am an as at be by do go he if in is it me my no of on or pm so
to up us we all and any are but can day due for get has her him his how its new not now
off one our out own per see she the too two use way who why yes yet you jan feb mar apr may
jun jul aug sep oct nov dec mon tue wed thu fri sat sun""".split())
NUMBER = re.compile(r"^[(\[]?[0-9][0-9:.,/%]*(am|pm|h|m|k)?[)\]]?[.,:;]?$", re.I)


def wordlike(text):
    """Text a design would plausibly print: long words, common short words, numbers."""
    core = text.strip(".,:;!?()[]\"'’‘“”")
    if NUMBER.match(text) or core.lower() in SHORT_WORDS:
        return True
    return len(core) >= 4 and sum(c.isalpha() for c in core) >= 0.75 * len(core)


def trusted(word):
    """A word whose reader is right when it is this sure, so its drawing need not match.

    text-reader leaves icons out or is unsure of them. The synthesis test then
    only costs real words: "Program" inside a ring, "AM" in light grey,
    "(5 Active)" cut at the space, "+12%" with a small raised "+". A lone
    character is still tested, also behind a sign: "−7" was a sure "-1".
    """
    if word.variant == "voted":         # three recognisers agree on it (again.py)
        return True
    # `ocr.marks` lets these through only between two words, at the size and place they have in type.
    if word.variant == "textreader" and word.text in ocr.MARKS:
        return True
    if word.variant != "textreader" or word.conf < 95:
        return False
    # `ocr.signs` lets these through only beside a number or between words.
    if word.text == "©" or ocr.SIGN.fullmatch(word.text) and word.text not in ocr.DASHES:
        return True
    return len(word.text.lstrip("+±" + "".join(ocr.DASHES))) >= 2


TALL = re.compile(r"[$€£%+−–.,:/#()-]*[A-IK-PR-Z0-9][A-IK-PR-Z0-9$€£%+−–.,:/#()-]*")
TURNED = 0.22       # share of a word's usual width for its height; Six Caps, a very narrow typeface, has 0.25


def turned(word, metrics):
    """Whether a word runs up or down the picture, like the "NEW" along the rim of a round badge.

    It can't be drawn as a line of text, and it would pull the words beside it out of place.
    """
    if len(word.text) < 3 or not TALL.fullmatch(word.text):
        return False
    left, right, up, down = metrics(word.text, 400)[:4]
    x0, y0, x1, y1 = word.ink
    return (x1 - x0) * (up + down) < TURNED * (left + right) * (y1 - y0)


def verify_words(browser, metrics, source, words, strong=0.45, weak=0.15):
    """Drop OCR words whose drawn glyphs do not match the design's glyphs.

    A word stays when its synthesis correlation is strong, or moderate and the
    word is wordlike. Icons misread as short letter clusters fail both tests.
    A word that is turned stays in the picture too, however well it was read.
    """
    groups = [([w], w.ink, w.background, w.color) for w in words]
    _, scores = score(browser, metrics, source, groups, 700)
    kept, dropped = [], []
    for w, (corr, _) in zip(words, scores):
        w.match = corr
        floor = 0.3 if len(w.text) <= 2 and not w.text.isdigit() else weak
        ok = corr >= strong or (corr >= floor and wordlike(w.text))
        core = w.text.strip(".,:;!?").lower()
        if len(core) >= 2 and len(set(core)) == 1 and core.isalpha():
            # "eee", "ooo": a grid of dots or a row of bullets, not a word.
            ok = corr >= 0.75
        elif "|" in w.text or any(w.text.count(a) != w.text.count(b) for a, b in ("()", "[]", "{}")):
            ok = False                      # bar charts read as "afl]", "afl|"
        elif len(core) == 1 and core.isalpha() and core not in ("a", "i"):
            ok = corr >= 0.7                # a lone letter is usually an icon
        elif len(core) == 2 and core.isalpha() and not wordlike(w.text):
            ok = corr >= 0.6                # initials pass; "ol" from an icon does not
        (kept if (ok or trusted(w)) and not turned(w, metrics) else dropped).append(w)
    return kept, dropped


ANOTHER_SIZE = 1.25     # times the text size of the word before, and
ANOTHER_PX = 3.5        # px more or less
CUT = 0.7               # most error that each cut of a line may leave of what there was without it


def group(line):
    """What `score` needs of a line."""
    bg = tuple(np.median([w.background for w in line.words], axis=0))
    color = max((w.color for w in line.words),
                key=lambda c: np.abs(np.array(c) - np.array(bg)).max())
    colours = list({tuple(c) for _, c in line.runs} | {tuple(color)})
    return line.words, line.ink, bg, color, colours


def fit_costs(browser, metrics, source, lines, plate):
    """How far each line, fitted and drawn in its best weight, is from the design: error times area."""
    groups = [group(line) for line in lines]
    errors = np.array([[e for _, e in score(browser, metrics, source, groups, w, plate=plate)[1]] for w in WEIGHTS])
    return [float(e) * (x1 - x0 + 6) * (y1 - y0 + 6)
            for e, (x0, y0, x1, y1) in zip(errors.min(axis=0), (line.ink for line in lines))]


def cuts(words, metrics):
    """The places where a line may go on in another text size, each the index of a word.

    Only words of capitals and digits show a size, since most typefaces have
    those equally high, and one of the two needs a digit: a word that shares
    its ink with a drawing ("EPIC" beside a sword) looks larger than it is.
    The size may change at any gap between the two ("98 of 100"), and again on
    their other sides ("Top 10 in 2024").
    """
    out, last = set(), None
    for i, (w, m) in enumerate(zip(words, metrics.get([(w.text, 400) for w in words]))):
        if not TALL.fullmatch(w.text):
            continue
        size = (w.ink[3] - w.ink[1] + INK_BIAS) / ((m[2] + m[3]) / 100)
        number = any(c.isdigit() for c in w.text)
        if last and (number or last[2]) and max(size, last[1]) >= ANOTHER_SIZE * min(size, last[1]) \
                and abs(size - last[1]) >= ANOTHER_PX:
            out |= set(range(last[0], i + 2)) & set(range(1, len(words)))
        last = i, size, number
    return sorted(out)


def part_of(line, words):
    """Some of a line's words as a line of their own, which remembers where the whole line stands."""
    boxes = np.array([w.ink for w in words])
    ink = (*boxes[:, :2].min(axis=0).tolist(), *boxes[:, 2:].max(axis=0).tolist())
    return replace(line, words=words, ink=ink, runs=ocr.coloured(words), row=line.row or line.ink)


def split_sizes(browser, metrics, source, lines, plate):
    """Cuts each line where a number goes on in another text size: "2,300 +3%", "SB ADMIN" with a raised "2".

    A line is fitted at one size, and the small "+3%" was drawn at the size of
    the number before it. The words' heights only say where to look, because a
    "/" or "(" is taller in some typefaces and old-style digits are lower. So
    the line is drawn whole, with one cut and with two ("ONLY 12 LEFT"), and a
    cut is kept where it clearly comes closer to the design (`CUT`). A part
    can be cut again.
    """
    def split(line):
        places = cuts(line.words, metrics)
        ways = [(), *itertools.combinations(places, 1), *(itertools.combinations(places, 2) if len(places) <= 8 else ())]
        if len(ways) == 1:
            return [line]
        tries = [[part_of(line, line.words[a:b]) for a, b in zip((0, *way), (*way, None))] if way else [line]
                 for way in ways]
        costs = iter(fit_costs(browser, metrics, source, [part for parts in tries for part in parts], plate))
        costs = [sum(next(costs) for _ in parts) / CUT ** (len(parts) - 1) for parts in tries]
        best = tries[costs.index(min(costs))]
        return [line] if len(best) == 1 else [piece for part in best for piece in split(part)]
    return [part for line in lines for part in split(line)]


def fit_lines(browser, metrics, source, lines, plate, narrow=None):
    """Choose the weight per line, or per part of one, and return positioned Text elements.

    Every weight is fitted analytically, drawn over the text-free plate in the
    line's colours and compared with the design after smoothing (see
    composite_error). The lowest error wins, but a lighter weight within
    WEIGHT_TOLERANCE of it is preferred: IESans grows wider with weight, so a
    heavier near-tie needs tighter spacing to fit the same width and its
    letters start to touch. A line such as "Assignment: Reflection" may have two
    weights (split_weights). `narrow` holds, per line, which of emit.NARROW's
    widths its face has (narrow_lines).
    """
    narrow = narrow or [0] * len(lines)
    groups = [group(line) for line in lines]
    results = {w: score(browser, metrics, source, groups, [face_weight(w, k) for k in narrow], plate=plate)
               for w in WEIGHTS}
    errors = [[results[w][1][i][1] for w in WEIGHTS] for i in range(len(lines))]
    singles = [([w], w.ink, g[2], w.color, g[4]) for line, g in zip(lines, groups)
               if len(line.words) > 1 for w in line.words]
    each = [k for line, k in zip(lines, narrow) if len(line.words) > 1 for _ in line.words]
    alone = np.array([[s[1] for s in score(browser, metrics, source, singles, [face_weight(w, k) for k in each],
                                           plate=plate)[1]] for w in WEIGHTS]).T
    texts, at = [], 0
    for i, line in enumerate(lines):
        best = lightest(errors[i])
        weights = None
        if len(line.words) > 1:
            n = len(line.words)
            weights = split_weights(line.words, alone[at:at + n])
            at += n
            if weights:
                best = max(weights, key=lambda w: sum(len(x.text) for x, v in zip(line.words, weights) if v == w))
        fit = results[best][0][i]
        best = face_weight(best, narrow[i])
        weights = [face_weight(w, narrow[i]) for w in weights] if weights else [best] * len(line.words)
        texts.append(Text(runs=list(line.runs), row=line.row, x=fit["x"], baseline=fit["baseline"],
                          weight=best, size=fit["size"], letter=fit["letter"],
                          word=fit["word"], ascent=fit["ascent"], box=line.ink,
                          words=line.words, em_ascent=fit["em_ascent"], weights=weights,
                          spans=word_spans(line.words, fit, weights, metrics)))
    if texts:
        top = max(texts, key=lambda t: t.size)
        if top.size >= 1.6 * float(np.median([t.size for t in texts])):
            top.tag = "h1"
    return texts


NARROW_FROM = 0.8       # a line narrower than this share of IESans's width gets a narrow face


def narrow_lines(texts, metrics):
    """Per line, the index in emit.NARROW of the width that its letters have.

    Closer letters can't stand in for a narrow typeface: they overlap, and the
    lettering traced from them mixes two typefaces and turns a "6" into a "5".
    """
    out = []
    for t in texts:
        rows = [(w.ink[2] - w.ink[0], (m[0] + m[1]) * t.size / 100)
                for w, m in zip(t.words, metrics.get([(w.text, v) for w, v in zip(t.words, t.weights)]))
                if len(w.text) > 1]
        ratio = sum(r[0] for r in rows) / max(sum(r[1] for r in rows), 1e-6) if rows else 1.0
        out.append(0 if ratio >= NARROW_FROM
                   else 1 + int(np.argmin([abs(ratio - v) for v in NARROW[1:]])))
    return out


def lightest(errors):
    """The lightest weight whose error is within WEIGHT_TOLERANCE of the lowest."""
    low = min(errors)
    return min(w for w, e in zip(WEIGHTS, errors) if e <= low * (1 + WEIGHT_TOLERANCE))


SPLIT_STEP = 200        # least difference in weight between the two parts of a line
SPLIT_LABEL = 0.92      # the parts' error against one weight's: for a label that ends in ":"
SPLIT_COUNT = 0.85      # for a number and the words beside it, as in "3 Pending"
SPLIT_ANY = 0.72        # and anywhere else


def split_weights(words, errors):
    """A weight per word if the line has a bold and a regular part, or None.

    `errors` holds each word's error per weight, fitted and drawn alone. The
    line is cut in two at each gap, each part takes its best weight, and the
    cut that lowers the area-weighted error most is kept if it lowers it
    enough. One word's weight is uncertain, so a cut that designs use, after
    a label or beside a number, needs less evidence than any other.
    """
    area = np.array([(w.ink[2] - w.ink[0] + 6) * (w.ink[3] - w.ink[1] + 6) for w in words], float)
    cost = errors * area[:, None]
    whole = max(float(cost.sum(axis=0).min()), 1e-6)
    best = None
    for k in range(1, len(words)):
        left, right = cost[:k].sum(axis=0), cost[k:].sum(axis=0)
        a, b = lightest(left), lightest(right)
        gain = float(left.min() + right.min()) / whole
        if words[k - 1].text.endswith(":"):
            limit = SPLIT_LABEL if a > b else 0
        elif (k == 1 and NUMBER.match(words[0].text)) or (k == len(words) - 1 and NUMBER.match(words[-1].text)):
            limit = SPLIT_COUNT
        else:
            limit = SPLIT_ANY
        if abs(a - b) >= SPLIT_STEP and gain <= limit and (best is None or gain / limit < best[0]):
            best = (gain / limit, [a] * k + [b] * (len(words) - k))
    return best[1] if best else None


def word_spans(words, fit, weights, metrics):
    """What a line needs to set each word on its own ink box at any size.

    Per word: the design's ink centre from the fitted pen origin, its ink
    width, and the font's left overhang and ink width in % of the em. The
    words are placed from these when the page is written (emit.word_places),
    so refinement can change size and spacing without moving words off
    their boxes or into each other.
    """
    out = []
    for w, m in zip(words, metrics.get([(w.text, v) for w, v in zip(words, weights)])):
        out.append(((w.ink[0] + w.ink[2]) / 2 - fit["x"], w.ink[2] - w.ink[0] + INK_BIAS,
                    m[0], m[0] + m[1], len(w.text)))
    return out


def local_errors(render, source, texts, pad=2):
    h, w = source.shape[:2]
    out = []
    for t in texts:
        x0, y0, x1, y1 = t.box
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        a = render[y0:y1, x0:x1].astype(np.int16)
        b = source[y0:y1, x0:x1].astype(np.int16)
        out.append(float(np.abs(a - b).mean()))
    return np.array(out)


def refine(browser, make_html, source, texts, metrics):
    """Per-line local search over position, size and spacing, all lines at once.

    Weight is not searched here. Unsmoothed page error favours the lightest
    weight wherever strokes do not line up (see composite_error), so the
    weights stay as fit_lines chose them.
    """
    def geometry(t):
        return dict(x=t.x, baseline=t.baseline, size=t.size, letter=t.letter, ascent=t.ascent)

    def restore(t, g):
        for k, val in g.items():
            setattr(t, k, val)

    def apply(t, v):
        dx, dy, scale, dl = v
        t.x += dx
        t.baseline += dy
        if scale != 1:
            t.size *= scale
            t.ascent = round(metrics(t.text, t.weight)[5] * t.size / 100)
        t.letter += dl

    base = local_errors(browser.render(make_html(texts)), source, texts)
    rounds = [
        [(dx, dy, 1, 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy],
        [(0, 0, s, 0) for s in (0.96, 0.98, 1.02, 1.04)] + [(0, 0, 1, d) for d in (-0.3, 0.3)],
        [(dx, 0, 1, 0) for dx in (-0.5, 0.5)],
    ]
    history = [float(base.mean()) if len(base) else 0.0]
    for variants in rounds:
        best = base.copy()
        choice = [None] * len(texts)
        for v in variants:
            kept = [geometry(t) for t in texts]
            for t in texts:
                apply(t, v)
            errs = local_errors(browser.render(make_html(texts)), source, texts)
            for t, g in zip(texts, kept):
                restore(t, g)
            better = errs < best - 0.05
            for i in np.nonzero(better)[0]:
                best[i], choice[i] = errs[i], v
        for t, v in zip(texts, choice):
            if v is not None:
                apply(t, v)
        base = local_errors(browser.render(make_html(texts)), source, texts)
        history.append(float(base.mean()) if len(base) else 0.0)
    return texts, history


NUDGE_DX = tuple(np.round(np.arange(-1.5, 1.5001, 0.125), 3))  # Chrome places text in x by 1/8 px or finer
NUDGE_DY = (-1, 0, 1)          # and snaps it to whole pixels in y, even under transforms
NUDGE_SCALE = (0.97, 0.98, 0.99, 1.01, 1.02, 1.03)
NUDGE_LIMITS = (2.0, 2, 0.05)  # most |dx| px, |dy| px and |scale - 1| a word may collect
NUDGE_PAD = 4                  # px around a word's design ink box searched for its glyphs
NUDGE_GAIN = 0.01              # least relative error drop for a proposal
HIDE_TEXT = ".t,.t *{color:transparent!important}"
HIDE_EVEN = ".w:nth-child(even){color:transparent!important}"   # leaves words 1, 3, 5...
HIDE_ODD = ".w:nth-child(odd){color:transparent!important}"     # leaves words 2, 4, 6...


def with_css(html, css):
    return html.replace("</head>", f"<style>{css}</style>\n</head>", 1)


def warp(a, dx, dy, scale, cx, cy):
    """Move a glyph alpha map by (dx, dy), scaled about (cx, cy)."""
    m = np.float32([[scale, 0, dx + cx * (1 - scale)], [0, scale, dy + cy * (1 - scale)]])
    out = cv2.warpAffine(a, m, (a.shape[1], a.shape[0]), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT)
    return np.clip(out, 0, 1)


def best_nudge(alpha, under, colour, target, cx, cy):
    """The (dx, dy, scale) whose moved glyphs best rebuild the design here.

    The word's glyphs, drawn alone, are moved as an alpha map and composited
    over the page drawn without them. Returns the error now and the best
    move with its error.
    """
    colour = np.asarray(colour, np.float32)

    def error(a):
        a = a[..., None]
        return float(np.abs(under * (1 - a) + colour * a - target).mean())

    now = error(alpha)
    best = (now, (0.0, 0, 1.0))
    for dy in NUDGE_DY:
        for dx in NUDGE_DX:
            if dx or dy:
                e = error(warp(alpha, dx, dy, 1.0, cx, cy))
                if e < best[0]:
                    best = (e, (float(dx), dy, 1.0))
    _, (bx, by, _) = best
    for scale in NUDGE_SCALE:
        for dx in (bx - 0.125, bx, bx + 0.125):
            e = error(warp(alpha, dx, by, scale, cx, cy))
            if e < best[0]:
                best = (e, (float(dx), by, scale))
    return now, best[1], best[0]


def nudge_words(browser, make_html, source, texts, rounds=2):
    """Per-word analysis by synthesis: sub-pixel x, whole-pixel y and size.

    The design's lettering is not a real font, so even a well fitted line
    leaves words a fraction of a pixel off or a few percent large or small.
    Each round renders the page three more times: without text, with only
    the odd words of every line and with only the even ones, so each word's
    glyphs can be cut out without its neighbours'. Every word's glyphs are
    then moved and scaled as an alpha map over the page without them
    (best_nudge), and the best move is proposed. All proposals are applied
    at once and the page is rendered again; a word keeps its move only if
    its own neighbourhood got closer to the design in that real render.
    """
    h, w = source.shape[:2]
    src = source.astype(np.float32)
    jobs = []
    for t in texts:
        if not t.nudges:
            t.nudges = [(0.0, 0, 1.0)] * len(t.words)
        colours = [c for text, c in t.runs for _ in text.split(" ")]
        for i, (word, colour) in enumerate(zip(t.words, colours)):
            x0, y0, x1, y1 = word.ink
            box = (max(0, x0 - NUDGE_PAD), max(0, y0 - NUDGE_PAD),
                   min(w, x1 + NUDGE_PAD), min(h, y1 + NUDGE_PAD))
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                jobs.append((t, i, box, np.asarray(colour, np.float32)))

    def local(frame, box):
        x0, y0, x1, y1 = box
        return float(np.abs(frame[y0:y1, x0:x1].astype(np.float32) - src[y0:y1, x0:x1]).mean())

    def mean_local(frame):
        return float(np.mean([local(frame, b) for _, _, b, _ in jobs])) if jobs else 0.0

    full = browser.render(make_html(texts))
    history, kept = [mean_local(full)], set()
    for _ in range(rounds):
        html = make_html(texts)
        bare = browser.render(with_css(html, HIDE_TEXT)).astype(np.float32)
        odd = browser.render(with_css(html, HIDE_EVEN)).astype(np.float32)
        even = browser.render(with_css(html, HIDE_ODD)).astype(np.float32)
        proposals = []
        for t, i, box, colour in jobs:
            x0, y0, x1, y1 = box
            shown, under = (odd, even) if i % 2 == 0 else (even, odd)
            back = bare[y0:y1, x0:x1]
            span = colour - back
            den = (span * span).sum(axis=2)
            alpha = ((shown[y0:y1, x0:x1] - back) * span).sum(axis=2) / np.maximum(den, 1.0)
            alpha = np.where(den >= 100, np.clip(alpha, 0, 1), 0).astype(np.float32)
            if alpha.sum() < 1:
                continue
            ys, xs = np.nonzero(alpha > 0.05)
            cx = float((xs * alpha[ys, xs]).sum() / alpha[ys, xs].sum())
            cy = round(t.baseline) + t.nudges[i][1] - y0
            now, move, err = best_nudge(alpha, under[y0:y1, x0:x1], colour, src[y0:y1, x0:x1],
                                        cx, cy)
            if err < now * (1 - NUDGE_GAIN) and move != (0.0, 0, 1.0):
                dx0, dy0, s0 = t.nudges[i]
                dx, dy, s = dx0 + move[0], dy0 + move[1], s0 * move[2]
                if (abs(dx) <= NUDGE_LIMITS[0] and abs(dy) <= NUDGE_LIMITS[1]
                        and abs(s - 1) <= NUDGE_LIMITS[2]):
                    proposals.append((t, i, box, t.nudges[i], (dx, dy, s)))
        if not proposals:
            break
        for t, i, _, _, new in proposals:
            t.nudges[i] = new
        after = browser.render(make_html(texts))
        reverted = 0
        for t, i, box, old, _ in proposals:
            if local(after, box) < local(full, box):
                kept.add((id(t), i))
            else:
                t.nudges[i] = old
                reverted += 1
        full = browser.render(make_html(texts)) if reverted else after
        history.append(mean_local(full))
    return texts, history, len(kept)
