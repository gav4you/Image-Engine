"""Rebuild the design's lettering as the page's own web font.

An image model drew the reference's text: Lato-like, but not Lato, and not
any real font. Every letter it drew is a sample of the typeface it had in
mind. Once the text is placed, the page's characters are read back from the
browser (pen position, baseline, size, weight), and the picture's ink
coverage around each one (alpha against the plate, which holds the page
without its text) is averaged per character and weight on a grid in font
units. Each sample is first registered to the running average (sub-pixel
shifts), and samples that still disagree are dropped (misreads, covered
letters). An average with enough agreeing samples is traced at half
coverage into an outline that replaces the IESans one. Only the parts that
overlap the IESans glyph are kept, because ink lying wholly beside it is a
neighbour's. Kerning and every other glyph stay, so the layout does not
move, and the text stays live DOM text in an embedded font.

Before that, `learn_widths` finds how wide the design draws each character
against IESans, from the ink widths of all the words, and `fitted_fonts`
sets the glyphs that wide. The picture's "M" is about a tenth narrower:
at IESans's width it pushed the next letter, and in "My Courses" the next
word, to the right, and its template held a sliver of the next letter.

The rebuilt fonts are modified versions of IESans (derived from Lato 2.015)
under the SIL Open Font License; they keep its copyright notice and licence.
"""
import functools
import io
import string
from collections import defaultdict
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from fontTools import subset
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.basePen import decomposeQuadraticSegment
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import ttProgram
from PIL import Image, ImageDraw, ImageFont

import emit

CELL = 16          # font units per template cell (IESans has 2000 per em)
COARSE = 32        # font units per cell while registering samples
MARGIN = 300       # font units of template around the IESans glyph's box
SHIFT_X = (1.0, 0.04)   # px, and share of the text size, whichever is more; registration
                   # search, at 1/8 px (coarser for large text)
SHIFT_Y = 0.5      # px; at 1/4 px (Chrome snaps text to whole pixels vertically)
MIN_SAMPLES = 1    # samples a character needs before its outline is replaced
MIN_MASS = 1.0     # and their weight, in 12px-sample units (size/12 squared)
MIN_OWN = 0.5      # and in a line's own lettering, where nothing else is averaged in
OWN_DIGIT = 16     # px; text size from which a line has digits of its own
PLAIN_DIGIT = 0.008    # how much more like a smaller line's digits IESans's must be than the page's
SMALL = (0.6, 0.93)  # a small capital's height against a capital's
SMALLEST = 8       # px; how high a first letter must be for that
SMALLER = "\0"      # after a character: its small capital
APOSTROPHES = "'\u2019"
SHORTER = 0.85     # and there, how much of the letter's height it must have
PIXEL = 0.5        # px; blur of a drawn glyph: the pixel grid, and reading between pixels
SHARPEN = 3        # rounds of undoing it
LEVELS = (0.5, 0.4, 0.3, 0.22) # coverage traced as the outline: the first that gives a sound letter
OUTLIER = 2.5      # samples whose registered error exceeds this many medians are dropped
SHARE = 0.25       # a kept part must lie this much on the IESans glyph laid on the template
SPECK = 0.08       # and be at least this large against the glyph's largest part
FAR = 14           # cells at 2x: and may not reach further from it than this
DRIFT_Y = (1.5, 0.04)   # px, and share of the text size, whichever is more: how far a drawn
                   # glyph may lie above or below its baseline
RESCALE = (0.8, 0.9, 1.0, 1.1, 1.2)   # sizes at which a glyph that fails is compared once more
HANGS = "J"        # letters that some typefaces let hang below the baseline, and IESans does not,
HANG = 36          # and how many cells at 2x further than FAR they may
OPEN = {"4": 0, "g": 1}   # characters whose holes may be open, and how many they keep
MIN_IOU = 0.35     # overlap a traced glyph needs with the IESans glyph laid on it
MIN_NEAR = 0.85    # share of the IESans glyph that must have the traced glyph's ink near it
DIGITS = "0123456789"
ALNUM = DIGITS + string.ascii_letters
# Letters that differ only in height, or hardly at all, count as one. A digit never
# counts as a letter: a "0" read as "O" must show.
KIND = {c: pair[0] for pair in ("Cc", "Oo", "Ss", "Vv", "Ww", "Xx", "Zz", "Uu", "Pp", "Kk", "Iil", "Jj") for c in pair}
FIGURE = 24        # cells; height of a letter that is compared with others
WHOLE = 28         # px; letters of this size have gaps between them
CLEARLY = 0.8      # a letter is another one when that is nearer than this share of the way to its own
TWINS = 2          # letters like it that may be the same misreading
ALIKE = 0.08       # and then the other letter must be this near, or it is only a rare typeface
DISAGREE = 0.02    # median registered error above which two or three samples disagree
UNLIKE = 0.16      # difference of the shared letters above which two groups of lines are in different typefaces
LONE = 0.25        # and above which one line alone is: its letters may only sit unevenly
LARGE = 28         # px; except in a line this large, where a pixel's shift means little
EXEMPLARS = 10     # lines of a group that a line too short to tell is compared with
SHARED = 3         # and how many letters they must share to tell
LONGEST = 100      # lines of a weight that are all compared with each other
FINE = 4           # places per pixel at which a letter is looked for (`place`)
REACH = 0.45       # em; how far from its pen
STRETCH = 0.2      # share of a letter's ink that a gap a tenth of an em off must win
ASIDE = 0.02       # and the same for the word's first letter
WIDER = (1.0, 0.65, 0.75, 0.87, 1.15, 1.3, 1.5)   # widths of a letter that are tried, the last for these only
ROUND = "CDGOQ"
WIDER_COST = 0.15  # and what another one than the font's must win, as a share of its ink
CLAIM = 0.05       # em; what a letter may claim beyond the place where it touches the next
BLANK = 0.35       # px of ink; a column with less is a gap between letters
FULL_CONTRAST = 80.0   # ink-to-plate distance (RGB) at which a pixel counts fully

POSITIONS_JS = r"""
() => {
  const out = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const el = node.parentElement;
    if (!el || !el.closest('.t') || !node.textContent.trim()) continue;
    const cs = getComputedStyle(el);
    const marker = document.createElement('span');
    marker.style.cssText = 'display:inline-block;width:0;height:0;vertical-align:baseline';
    node.after(marker);
    const baseline = marker.getBoundingClientRect().top;
    marker.remove();
    const text = node.textContent;
    const range = document.createRange();
    const chars = [];
    for (let i = 0; i < text.length; i++) {
      range.setStart(node, i); range.setEnd(node, i + 1);
      const r = range.getBoundingClientRect();
      chars.push([text[i], r.left, r.right]);
    }
    const rgb = cs.color.match(/[\d.]+/g).slice(0, 3).map(Number);
    const t = el.closest('.t'), box = t.getBoundingClientRect();
    const line = [box.left, box.top, parseFloat(getComputedStyle(t).fontSize)];
    out.push({line: line, size: parseFloat(cs.fontSize), weight: parseInt(cs.fontWeight, 10),
              color: rgb, baseline: baseline, chars: chars});
  }
  return out;
}
"""


@dataclass
class Sample:
    """One drawn character: where the page draws it and which pixels it may claim."""
    char: str
    weight: int
    size: float
    pen: float          # page x of the glyph origin
    baseline: float     # page y of the baseline
    colour: tuple
    lo: float           # page x range this character may claim
    hi: float
    line: tuple = ()            # its line: left, top and text size
    word: int = 0               # its word, counted over the page
    doubtful: bool = False      # looks like another letter (`misread`)
    moved: float = 0.0          # px from the page's pen to where the picture has it (`place`)
    wide: float = 1.0           # and its width there against the font's
    apart: bool = False         # no ink joins it to its neighbours
    small: float = 1.0          # a small capital's size against its line's; `size` is its own
    shift: tuple = (0.0, 0.0)   # registration, px: picture glyph sits here relative to the template
    error: float = 0.0


@dataclass
class Template:
    char: str
    weight: int
    coverage: np.ndarray    # mean alpha per cell
    support: np.ndarray     # relative sample weight per cell
    origin: tuple           # font units (u of the first column centre, v of the first row centre)
    samples: int
    mass: float
    dropped: int = 0
    spread: float = 0.0     # median registered error of the samples kept
    size: float = 0.0       # px, the smallest sample kept
    singles: list = field(default_factory=list)   # one Template per sample, where two or three disagree
    plain: np.ndarray = None   # the coverage before `sharpen`
    wide: float = 1.0       # the letter's width against the font's
    apart: bool = False     # all of its samples stand alone in their columns


def positions(browser):
    """Characters of the loaded page's live text with their pen positions."""
    out, word = [], 0
    for node in browser.evaluate(POSITIONS_JS):
        chars = node["chars"]
        size = node["size"]
        word += 1
        for i, (ch, left, right) in enumerate(chars):
            if ch.isspace():
                word += 1
                continue
            width = max(right - left, 0.2 * size)
            # Claim from halfway to the previous glyph to a little past the
            # advance; the outer ends of a word get a wider margin.
            lo = left - 0.25 * width if i == 0 else (left + chars[i - 1][2]) / 2 - 0.15 * width
            hi = right + (0.25 if i + 1 == len(chars) else 0.15) * width
            out.append(Sample(ch, node["weight"], size, left, node["baseline"],
                              tuple(map(float, node["color"])), lo, hi, tuple(node["line"]), word))
    return out


@functools.lru_cache(maxsize=4096)
def drawn_glyph(face, char, size):
    """A glyph's coverage on pixel rows and FINE columns a pixel, its first column (px from the pen) and row."""
    pen = ImageFont.truetype(io.BytesIO(face.ttf), size=size * FINE)
    left, up, down, wide = (int(np.ceil(k * size)) for k in (0.4, 1.2, 0.5, 2.0))
    img = Image.new("L", (wide * FINE, (up + down) * FINE), 0)
    ImageDraw.Draw(img).text((left * FINE, up * FINE), char, font=pen, anchor="ls", fill=255)
    ink = (np.asarray(img, np.float32) / 255).reshape(up + down, FINE, -1).mean(axis=1)
    ink = cv2.blur(ink, (FINE, 1), borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    if not len(xs):
        return None
    return ink[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], xs[0] / FINE - left, int(ys[0]) - up


def place(word, maps, face):
    """Per letter of a word: how many px it stands from its pen in the design, and how wide it is there.

    The page spaces a word's letters evenly, and the design doesn't: a
    typeface with wide "i"s puts the others three pixels away. Then a letter is
    looked for on its neighbour, and what is traced there is wrong. So all the
    letters of a word are laid on its ink at once. Of all their places, those
    win that leave the least ink unexplained, where a gap that differs from the
    page's costs something too (STRETCH). It is the shortest path through the
    letters, each at any place within REACH. The width is a share of the
    font's (WIDER).
    """
    alpha, size = maps[word[0].colour][0], word[0].size
    reach = int(np.ceil(REACH * size * FINE))
    steps = np.arange(-reach, reach + 1)
    gains, wides, inks = [], [], []
    for s in word:
        glyph = drawn_glyph(face, s.char, round(s.size, 2))
        if glyph is None:
            gains.append(np.zeros(len(steps)))
            wides.append(np.zeros(len(steps), int))
            continue
        plain, gx, gy = glyph
        h, full, each = len(plain), float((plain ** 2).sum()) / FINE, []
        reached = reach / FINE + 0.2 * size
        x0 = int(np.floor(s.pen + gx - reached)) - 2
        x1 = int(np.ceil(s.pen + gx + plain.shape[1] / FINE + reached)) + 3
        seen = np.zeros((h + 2, x1 - x0), np.float32)       # a pixel higher and lower too
        y = round(s.baseline) + gy - 1
        top, foot = max(y, 0), min(y + h + 2, alpha.shape[0])
        left, right = max(x0, 0), min(x1, alpha.shape[1])
        if top < foot and left < right:
            seen[top - y:foot - y, left - x0:right - x0] = np.clip(alpha[top:foot, left:right], 0, 1)
        seen = cv2.blur(np.repeat(seen, FINE, axis=1), (FINE, 1))
        for wide in WIDER:
            w = max(1, round(plain.shape[1] * wide))
            ink = cv2.resize(plain, (w, h), interpolation=cv2.INTER_AREA if wide < 1 else cv2.INTER_LINEAR)
            at = np.round((s.pen + gx - x0) * FINE + (plain.shape[1] - w) / 2).astype(int) + steps
            # The squared error that drawing the glyph there takes away.
            gain = 2 * cv2.matchTemplate(seen, ink, cv2.TM_CCORR).max(axis=0) / FINE - (ink ** 2).sum() / FINE
            costs = np.inf if wide == WIDER[-1] and s.char not in ROUND else WIDER_COST if wide != 1 else 0
            each.append(gain[np.clip(at, 0, len(gain) - 1)] - costs * full)
        gains.append(np.max(each, axis=0))
        wides.append(np.argmax(each, axis=0))
        inks.append(full)
    if not inks:
        return [(0.0, 1.0)] * len(word)
    tenths = steps / FINE / (0.1 * size)
    cost = STRETCH * np.mean(inks) * (tenths[:, None] - tenths[None, :]) ** 2
    total, back = gains[0] - ASIDE * np.mean(inks) * tenths ** 2, []
    for gain in gains[1:]:
        ways = total[None, :] - cost
        back.append(ways.argmax(axis=1))
        total = ways.max(axis=1) + gain
    path = [int(total.argmax())]
    for came in back[::-1]:
        path.append(int(came[path[-1]]))
    return [(float(steps[i]) / FINE, WIDER[w[i]]) for i, w in zip(path[::-1], wides)]


def columns(alpha, word):
    """The ink in each pixel column of the page, in the rows of a word."""
    size, base = word[0].size, round(word[0].baseline)
    rows = alpha[max(base - round(0.8 * size), 0):max(base + round(0.25 * size), 0)]
    return np.clip(rows, 0, 1).sum(axis=0) if len(rows) else np.zeros(alpha.shape[1], np.float32)


def gap(ink, left, right, after=0.0):
    """Where two letters part, of which one ends near x `left` and the next begins near `right`, and whether a gap does.

    The first of them begins at `after`, and it is at least a pixel wide.
    """
    middle = (left + right) / 2
    first, last = int(max(np.floor(min(left, right) - 1), np.ceil(after + 0.5), 0)), int(min(np.ceil(max(left, right) + 1), len(ink)))
    if last - first < 1:
        return max(middle, after + 1), False
    part = ink[first:last]
    at = np.nonzero(part <= part.min() + 0.1)[0] + first + 0.5
    x = float(at[np.abs(at - middle).argmin()])
    if part.min() > BLANK:
        return x, False
    # The middle of the blank that x lies in.
    a = b = int(x)
    while a > first and ink[a - 1] <= BLANK:
        a -= 1
    while b + 1 < last and ink[b + 1] <= BLANK:
        b += 1
    return (a + b + 1) / 2, True


def after_first(word):
    """The samples of a word's capitals that follow another one, or [] where it holds other letters.

    The same ones as in `build_font`: an apostrophe may stand between the two, but no other sign.
    """
    if any(s.char.isalpha() and not s.char.isupper() for s in word):
        return []
    out = []
    for i, s in enumerate(word[1:], 1):
        before = word[i - 1] if word[i - 1].char not in APOSTROPHES or i < 2 else word[i - 2]
        if s.char.isupper() and before.char.isupper():
            out.append(s)
    return out


def small_capitals(words, maps, faces):
    """Finds the lines whose words go on in smaller capitals after the first letter; gives those letters their size.

    Such a line is taken for one only where every word of it does.
    """
    lines = defaultdict(list)
    for word in words:
        lines[word[0].line, word[0].colour].append(word)
    for group in lines.values():
        shares = []
        for word in group:
            rest, first = after_first(word), word[0]
            if not rest:
                if any(s.char.islower() for s in word):
                    break
                continue
            if not all(s.char.isalpha() or s.char in APOSTROPHES + ".,:" for s in word):
                continue                    # a bracket or a digit is as high as the first letter
            box, size = faces[first.weight].box(first.char), first.size
            wide = (box[2] - box[0]) * size / faces[first.weight].upem if box else 0.6 * size
            base = round(first.baseline)
            left, right = max(int(first.lo), 0), int(np.ceil(word[-1].hi))
            ink = np.clip(maps[first.colour][0][max(base - round(1.1 * size), 0):base, left:right], 0, 1)
            rows = ink.max(axis=1, initial=0)
            foot = np.flatnonzero(rows >= 0.5)[-1:]
            if not len(foot):
                break
            # What stands above a blank row isn't the word's.
            over = np.flatnonzero(rows[:foot[0]] < BLANK)[-1:]
            ink[:over[0] + 1 if len(over) else 0] = 0
            on = np.flatnonzero((ink >= 0.5).any(axis=0))

            def high(part):
                rows = part.max(axis=1, initial=0)
                top = np.flatnonzero(rows >= 0.5)
                return len(rows) - top[0] + (rows[top[0] - 1] if top[0] else 0) if len(top) else 0
            # Its first letter may be wider than the font's, but hardly ever takes up more than half.
            one = high(ink[:, on[0]:on[0] + max(round(0.7 * wide), 1)])
            others = high(ink[:, int(0.45 * on[0] + 0.55 * on[-1]):on[-1] + 1])
            if one < SMALLEST or not SMALL[0] <= others / one <= SMALL[1] or one - others < 1.5:
                break
            shares.append(others / one)
        else:
            if shares:
                share = float(np.median(shares))
                for s in (s for word in group for s in after_first(word)):
                    s.small, s.size = share, s.size * share


def settle(samples, maps, faces):
    """Moves each sample's pen, and the columns it may claim, to where the design has the letter."""
    words = defaultdict(list)
    for s in samples:
        words[s.word].append(s)
    drawn_glyph.cache_clear()               # it holds the faces of the last page
    small_capitals(list(words.values()), maps, faces)
    for word in words.values():
        if len(word) == 1:                  # its ink box has placed it
            continue
        face, ends = faces[word[0].weight], []
        for s, (dx, wide) in zip(word, place(word, maps, face)):
            s.moved, s.pen, s.wide = dx, s.pen + dx, wide
            x0, _, x1, _ = face.box(s.char) or (0, 0, face.upem / 5, 0)
            k = s.size / face.upem
            middle, half = s.pen + k * (x0 + x1) / 2, k * wide * (x1 - x0) / 2
            ends.append((middle - half, middle + half))
        size = word[0].size
        ink = columns(maps[word[0].colour][0], word)
        cuts = [(ends[0][0] - 0.25 * size, True)]
        for (_, left), (right, _) in zip(ends, ends[1:]):
            cuts.append(gap(ink, left, right, cuts[-1][0]))
        cuts.append((ends[-1][1] + 0.25 * size, True))
        for s, (lo, alone), (hi, too) in zip(word, cuts, cuts[1:]):
            s.apart = alone and too
            slack = 0 if s.apart else CLAIM * size
            s.lo, s.hi = lo - (0 if alone else slack), hi + (0 if too else slack)
    return samples


def alpha_map(source, plate, colour):
    """Ink coverage per pixel, (source - plate) projected on (ink - plate), and contrast."""
    d = np.asarray(colour, np.float32)[None, None, :] - plate
    den = (d * d).sum(axis=2)
    a = ((source - plate) * d).sum(axis=2) / np.maximum(den, 1.0)
    return np.clip(a, -0.25, 1.25).astype(np.float32), np.sqrt(den).astype(np.float32)


class Face:
    """One IESans weight (or the fitted `data` for it): outlines, metrics and a FreeType rasteriser."""

    def __init__(self, weight, data=None):
        self.weight = weight
        self.data = data or (emit.FONTS / f"IESans-{weight}.woff2").read_bytes()
        self.font = TTFont(io.BytesIO(self.data), recalcTimestamp=False)
        self.upem = self.font["head"].unitsPerEm
        self.cmap = self.font.getBestCmap()
        flat = io.BytesIO()
        plain = TTFont(io.BytesIO(self.data), recalcTimestamp=False)
        plain.flavor = None
        plain.save(flat)
        self.ttf = flat.getvalue()
        self.pils = {}

    def box(self, char):
        """Font-unit bounds (xMin, yMin, xMax, yMax) of a character's glyph, or None."""
        name = self.cmap.get(ord(char))
        if name is None:
            return None
        g = self.font["glyf"][name]
        g.recalcBounds(self.font["glyf"])
        if not hasattr(g, "xMin") or g.numberOfContours == 0:
            return None
        return g.xMin, g.yMin, g.xMax, g.yMax

    def coverage(self, char, origin, shape, cell=CELL):
        """The IESans glyph drawn on a template grid of `cell` font units (0..1)."""
        if cell not in self.pils:
            self.pils[cell] = ImageFont.truetype(io.BytesIO(self.ttf), size=self.upem / cell)
        u0, v0 = origin
        img = Image.new("L", (shape[1], shape[0]), 0)
        anchor = ((cell / 2 - u0) / cell, (v0 + cell / 2) / cell)
        ImageDraw.Draw(img).text(anchor, char, font=self.pils[cell], anchor="ls", fill=255)
        return np.asarray(img, np.float32) / 255.0


def grid(box, cell):
    """Cell centres of a template window around a glyph box, in font units (v up)."""
    x0, y0, x1, y1 = box
    us = np.arange(x0 - MARGIN + cell / 2, x1 + MARGIN, cell, dtype=np.float32)
    vs = np.arange(y1 + MARGIN - cell / 2, y0 - MARGIN, -cell, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    return uu, vv, (float(us[0]), float(vs[0]))


def look(sample, maps, uu, vv, upem, sx=0.0, sy=0.0, alpha_only=False):
    """The sample's alpha (and weight) on a template grid, read sx, sy px away.

    The weight is the pixel's contrast, and zero outside the page columns
    the character may claim.
    """
    alpha, contrast = maps
    k = sample.size / upem
    # Read between pixels along a curve: straight steps leave notches in a traced letter.
    x = ((sample.pen + float(sx) - 0.5) + uu * k).astype(np.float32)
    y = ((sample.baseline + float(sy) - 0.5) - vv * k).astype(np.float32)
    a = cv2.remap(alpha, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if alpha_only:
        return a
    c = cv2.remap(contrast, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = (x + 0.5 >= sample.lo) & (x + 0.5 <= sample.hi)
    w = np.where(inside, np.clip(c / FULL_CONTRAST, 0.0, 1.0), 0.0).astype(np.float32)
    return a, w


def weight_of(sample):
    return (sample.size / 12.0) ** 2


def register(samples, maps, uu, vv, upem, rounds=2):
    """Align each sample to the running mean; return the samples that agree."""
    looks = [look(s, maps[s.colour], uu, vv, upem) for s in samples]
    acc = sum(a * w * weight_of(s) for (a, w), s in zip(looks, samples))
    tot = sum(w * weight_of(s) for (_, w), s in zip(looks, samples))
    mean = acc / np.maximum(tot, 1e-6)
    ys = np.arange(-SHIFT_Y, SHIFT_Y + 1e-6, 0.25)
    for _ in range(rounds):
        for s, (_, w) in zip(samples, looks):
            m = maps[s.colour]
            wide = max(1.0, SHIFT_X[1] * s.size / SHIFT_X[0])
            norm = max(float(w.sum()), 1e-6)
            best = None
            for sy in ys:
                for sx in wide * np.linspace(-SHIFT_X[0], SHIFT_X[0], 9):
                    a = look(s, m, uu, vv, upem, sx, sy, alpha_only=True)
                    e = float((w * (a - mean) ** 2).sum()) / norm
                    if best is None or e < best[0]:
                        best = (e, sx, sy)
            for sx in (best[1] - 0.125 * wide, best[1] + 0.125 * wide):
                a = look(s, m, uu, vv, upem, sx, best[2], alpha_only=True)
                e = float((w * (a - mean) ** 2).sum()) / norm
                if e < best[0]:
                    best = (e, sx, best[2])
            s.error, s.shift = best[0], (best[1], best[2])
        # Keep the average where the samples put it: re-centre the shifts.
        mx = np.mean([s.shift[0] for s in samples])
        my = np.mean([s.shift[1] for s in samples])
        for s in samples:
            s.shift = (s.shift[0] - mx, s.shift[1] - my)
        acc = 0.0
        tot = 0.0
        for s in samples:
            a, w = look(s, maps[s.colour], uu, vv, upem, *s.shift)
            acc = acc + a * w * weight_of(s)
            tot = tot + w * weight_of(s)
        mean = acc / np.maximum(tot, 1e-6)
    if len(samples) >= 4:
        limit = OUTLIER * float(np.median([s.error for s in samples]))
        return [s for s in samples if s.error <= max(limit, 1e-4)]
    return samples


def sharpen(coverage, support, sigma, rounds=SHARPEN):
    """Undo the blur of the pixel grid, so that thin strokes keep their width.

    Half coverage marks the edge of a stroke wider than a pixel. A thinner
    one never gets there: the bar of a small serif "e" broke up, and an "e"
    read as "c". So what drawing the estimate with `sigma` cells of blur
    fails to explain is added back to it, a few times.
    """
    real = np.clip(coverage, 0.0, 1.0).astype(np.float32) * (support > 0.05)
    guess = real
    for _ in range(rounds):
        guess = np.clip(guess + real - cv2.GaussianBlur(guess, (0, 0), sigma), 0.0, 1.0)
    return guess


def templates(samples, maps, faces):
    """Average each (character, weight) group into a template."""
    groups = defaultdict(list)
    for s in samples:
        groups[(s.char, s.weight)].append(s)
    out = []
    for (char, weight), group in groups.items():
        face = faces[weight]
        box = face.box(char)
        if box is None:
            continue
        uu, vv, _ = grid(box, COARSE)
        kept = register(group, maps, uu, vv, face.upem)
        uu, vv, origin = grid(box, CELL)

        def average(kept, dropped=0):
            acc = np.zeros(uu.shape, np.float64)
            tot = np.zeros(uu.shape, np.float64)
            for s in kept:
                a, w = look(s, maps[s.colour], uu, vv, face.upem, *s.shift)
                acc += a * w * weight_of(s)
                tot += w * weight_of(s)
            support = tot / max(float(tot.max()), 1e-6)
            size = np.average([s.size for s in kept], weights=[weight_of(s) for s in kept])
            plain = acc / np.maximum(tot, 1e-6)
            coverage = sharpen(plain, support, PIXEL * face.upem / size / CELL)
            return Template(char, weight, coverage, support, origin, len(kept),
                            sum(map(weight_of, kept)), dropped,
                            float(np.median([s.error for s in kept])) if len(kept) > 1 else 0.0,
                            min(s.size for s in kept), plain=plain,
                            wide=float(np.median([s.wide for s in kept])), apart=all(s.apart for s in kept))

        mean = average(kept, len(group) - len(kept))
        if 1 < len(kept) < 4 and mean.spread > DISAGREE:
            for s in kept:
                s.shift = (0.0, 0.0)
            mean.singles = [average([s]) for s in sorted(kept, key=lambda s: -s.size)]
        out.append(mean)
    return out


def sketch(samples, maps, face):
    """{char: (coverage, seen, smallest size)}: a line's characters, averaged as they lie, on a coarse grid."""
    groups = defaultdict(list)
    for s in samples:
        if face.box(s.char) is not None:
            groups[s.char].append(s)
    out = {}
    for char, group in groups.items():
        uu, vv, _ = grid(face.box(char), COARSE)
        looks = [look(s, maps[s.colour], uu, vv, face.upem) for s in group]
        tot = sum(w for _, w in looks)
        mean = sum(a * w for a, w in looks) / np.maximum(tot, 1e-6)
        out[char] = (np.clip(mean, 0, 1).astype(np.float32), tot > 0.05 * tot.max(), min(s.size for s in group))
    return out


def unlike(a, b, upem):
    """{char: how differently two lines draw it}: 0 is the same, 1 nothing in common.

    The larger lettering is blurred to the sharpness of the smaller, and
    small shifts don't count.
    """
    out = {}
    for char in a.keys() & b.keys():
        (big, seen, size), (small, seen2, size2) = sorted((a[char], b[char]), key=lambda t: -t[2])
        if size > 1.1 * size2:
            sigma = 0.5 * upem * (size2 ** -2 - size ** -2) ** 0.5 / COARSE
            big = cv2.GaussianBlur(big, (0, 0), max(sigma, 0.1))
        both = (seen & seen2).astype(np.float32)
        h, w = small.shape
        padded = np.pad(small, ((1, 1), (3, 3)))
        # All the shifts at once: `small` moved by up to 1 cell down and 3 across.
        moved = np.lib.stride_tricks.sliding_window_view(padded, (h, w)).reshape(-1, h, w)
        ink = (both * np.maximum(big, moved) ** 2).sum(axis=(1, 2))
        off = (both * (big - moved) ** 2).sum(axis=(1, 2))
        out[char] = float((off / np.maximum(ink, 1e-6)).min())
    return out


def kinds_of(sketches, upem):
    """Groups of lines in one typeface: a group number per sketch, 0 for the one with the most letters.

    The two groups that draw their shared letters most alike are joined, again
    and again, until the nearest two are UNLIKE. Comparing groups and not
    lines pools the evidence: a menu's "HOME" and "JOIN" share one letter,
    but each shares some with "THE JOURNEY". Groups that share fewer than
    SHARED letters with all others can't be told apart, and go to the nearest.
    So does a line alone that isn't clearly different (LONE): where a line's
    letters stand unevenly, they look different and are not, and with no other
    line to even them out they would be traced where they don't belong.
    """
    order = sorted(range(len(sketches)), key=lambda i: -len(sketches[i]))
    # Comparing every pair is slow on a page of a hundred lines, and the
    # longest lines show what typefaces there are; the others are placed after.
    first, rest = order[:LONGEST], order[LONGEST:]
    alike = {}

    def pair(i, j):
        key = (min(i, j), max(i, j))
        if key not in alike:
            alike[key] = unlike(sketches[i], sketches[j], upem)
        return alike[key]

    def distance(a, b):
        found = [(c, e) for i in a for j in b for c, e in pair(i, j).items()]
        if not found:
            return 1.0, 0
        return float(np.median([e for _, e in found])), len({c for c, _ in found})

    groups = [[i] for i in first]
    near = {}
    while len(groups) > 1:
        for x, a in enumerate(groups):
            for b in groups[x + 1:]:
                if (key := (a[0], b[0])) not in near:
                    near[key] = distance(a, b)
        (x, y), (d, n) = min(near.items(), key=lambda kv: (kv[1][1] < SHARED, kv[1][0]))
        if d > UNLIKE or n < SHARED:
            break
        a = next(g for g in groups if g[0] == x)
        b = next(g for g in groups if g[0] == y)
        a += b
        groups.remove(b)
        near = {k: v for k, v in near.items() if x not in k and y not in k}
    def sure(g):
        small = max((size for *_, size in sketches[g[0]].values()), default=0) < LARGE
        return LONE if len(g) == 1 and small else 0.0

    groups.sort(key=lambda g: -len({c for i in g for c in sketches[i]}))
    kept = []
    late = [[i] for i in rest]
    for g in groups:
        told = [distance(k, g) for k in kept]
        if not kept or (len(kept) < 10 and all(n >= SHARED and d > sure(g) for d, n in told)):
            kept.append(g)
        else:
            late.append(g)
    for g in late:
        best = min(kept, key=lambda k: (lambda d: (d[1] == 0, d[0]))(distance(k[:EXEMPLARS], g)))
        best += g
    out = [0] * len(sketches)
    for k, g in enumerate(kept):
        for i in g:
            out[i] = k
    return out


def tell_apart(browser, html, source, plate, texts, fitted):
    """Give the lines of each typeface on the page a face of their own.

    A heading, a menu and the text under them can be set in different
    typefaces at the same weight. Averaged together, their letters come out as
    neither, or one's letters turn up in the other's words. Lines of one
    weight are grouped by how they draw the letters they share (`kinds_of`).
    Changes the weights of `texts` (see emit.face_weight) and returns `fitted`
    with the new faces, and how many there are. A line is told from the
    others by its place, not by its text size: a menu's word can have the
    very size of a line in another typeface.
    """
    browser.fresh()
    browser.load(html)
    lines = defaultdict(list)
    for s in positions(browser):
        lines[(s.weight, s.line)].append(s)
    src, plt = np.asarray(source, np.float32), np.asarray(plate, np.float32)
    maps = {c: alpha_map(src, plt, c) for c in {s.colour for group in lines.values() for s in group}}
    fitted, renamed = dict(fitted), {}
    for weight in sorted({w for w, _ in lines}):
        data = fitted.get(weight) or (emit.FONTS / f"IESans-{weight}.woff2").read_bytes()
        face = Face(weight, data)
        keys = [k for k in lines if k[0] == weight]
        settle([s for k in keys for s in lines[k]], maps, {weight: face})
        for key, kind in zip(keys, kinds_of([sketch(lines[k], maps, face) for k in keys], face.upem)):
            if kind:
                renamed[key] = emit.face_weight(weight, 0, kind)
                fitted[renamed[key]] = data
    for t in texts:
        own = line_of(t, {line for _, line in lines})
        t.weights = [renamed.get((w, own), w) for w in t.weights]
        t.weight = renamed.get((t.weight, own), t.weight)
    return fitted, len(set(renamed.values()))


def line_of(t, lines):
    """The one of `lines` (Sample.line) that is the text `t`."""
    return min(lines, default=(), key=lambda line: sum(
        abs(a - b) for a, b in zip(line, (t.x, t.baseline - t.ascent, t.size))))


def aligned(region, coverage, reach):
    """`region` (the IESans glyph) moved by whole cells, up to `reach`, onto the template's ink.

    A character drawn once or twice keeps the picture's offset from the
    page's pen, which can be a pixel or two when the word's letters drift.
    The neighbour tests in `glyph_mask` must look around the glyph where it
    is, not where IESans would draw it. Returns the moved region and how many
    cells down it went.
    """
    ink = np.clip(coverage, 0.0, 1.0).astype(np.float32)
    padded = cv2.copyMakeBorder(ink, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0)
    score = cv2.matchTemplate(padded, region.astype(np.float32), cv2.TM_CCORR_NORMED)
    dy, dx = np.unravel_index(int(np.argmax(score)), score.shape)
    move = np.float32([[1, 0, dx - reach], [0, 1, dy - reach]])
    return cv2.warpAffine(region.astype(np.float32), move, (region.shape[1], region.shape[0])), dy - reach


def glyph_mask(t, region, up=2, level=LEVELS[0], trim=True):
    """The template's ink at `level` that belongs to the glyph on `region`, `up` times finer.

    What lies more than FAR cells outside the box around `region` (the IESans
    glyph) is cut first, which trims strokes of a touching neighbour. Inside
    that box the letter may differ from IESans's, like a round "a" without
    its hook. Then a part with less than SHARE of its area on `region`
    is a neighbour's ink, often a sliver the claim window cut off, and is
    dropped, as are specks under SPECK of the largest part.
    Returns the mask and `region` at the same scale. Without `trim` nothing
    is cut, so a "4" keeps its hole beside the narrow box of a "1".
    """
    big = cv2.resize(t.coverage.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    sup = cv2.resize(t.support.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    mask = ((big >= level) & (sup > 0.05)).astype(np.uint8)
    reg = cv2.resize(region.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR) > 0.5
    ys, xs = np.nonzero(reg)
    near = np.zeros_like(mask)
    if len(ys):
        below = FAR + (HANG if t.char in HANGS else 0)
        # Beside a letter that stands alone there is no neighbour's ink, but the long feet of some typefaces.
        aside = near.shape[1] if t.apart else FAR
        near[max(ys.min() - FAR, 0):ys.max() + below + 1, max(xs.min() - aside, 0):xs.max() + aside + 1] = 1
    if trim:
        mask &= near
    n, lab = cv2.connectedComponents(mask, connectivity=8)
    area = np.bincount(lab.ravel(), minlength=n)
    on = np.bincount(lab[reg].ravel(), minlength=n)
    keep = on >= SHARE * area
    keep[0] = False
    if keep.any():
        keep &= area >= SPECK * area[keep].max()
    return keep[lab], reg


def sound(mask, reg, char=""):
    """Whether a traced glyph is the IESans glyph's character, restyled, and not a broken one.

    It must overlap the IESans glyph (intersection over union of at least
    MIN_IOU) and have as many separate parts: a stroke that fell under the
    traced coverage splits a letter, and a neighbour's stroke adds a part. It
    must keep the holes too: the thin bar of a serif "e" goes first, and
    leaves a "c". A hole more is a style, as in the serif "g"; so are the holes
    that some typefaces leave open (OPEN), like the "4". And little
    of the IESans glyph may lie FAR from its ink, or a "T" has lost its bar.
    """
    union = int((mask | reg).sum())
    if union == 0 or int((mask & reg).sum()) < MIN_IOU * union:
        return False

    def parts(m):
        return cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1

    def holes(m):
        return cv2.connectedComponents(1 - np.pad(m, 1).astype(np.uint8), connectivity=4)[0] - 2

    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FAR + 1, 2 * FAR + 1))
    near = cv2.dilate(mask.astype(np.uint8), disc) > 0
    return (parts(mask) == parts(reg) and holes(mask) >= min(holes(reg), OPEN.get(char, 9))
            and int((reg & near).sum()) >= MIN_NEAR * int(reg.sum()))


def hole_heights(mask):
    """Where a glyph's holes sit, lowest first: 0 is the foot of its ink, 1 its top."""
    ys = np.nonzero(mask.any(axis=1))[0]
    if not len(ys):
        return []
    n, labels, stats, centres = cv2.connectedComponentsWithStats(1 - np.pad(mask, 1).astype(np.uint8), connectivity=4)
    # Label 0 is the ink; the padded corner belongs to the paper around the glyph.
    # A speck where two strokes meet is no hole.
    speck = 0.01 * mask.sum()
    return sorted((ys[-1] + 1.5 - centres[i][1] + 0.5) / len(ys) for i in range(1, n)
                  if i != labels[0, 0] and stats[i][cv2.CC_STAT_AREA] > speck)


HOLES = {"0": (0.42, 0.58), "4": (0.3, 0.65), "6": (0.15, 0.4), "9": (0.6, 0.85)}   # where a digit's one hole sits


def another_digit(char, mask):
    """Whether the holes of a traced digit are those of another digit.

    This holds in every typeface: an "8" has two, a "6" has one low down, a
    "9" one high up, a "0" one in the middle, and a "5" has none. A "4", whose
    hole can be open, stands on a foot right of its middle. Above its waist a
    "2" or "3" has its ink on the right, and a "5" on the left.
    """
    holes = hole_heights(mask)
    if char in "2345" and mask.any():
        ys, xs = np.nonzero(mask)
        down = (ys - ys.min()) / max(ys.max() - ys.min(), 1)
        across = (xs - xs.min()) / max(xs.max() - xs.min(), 1)
        band = down > 0.92 if char == "4" else (down > 0.25) & (down < 0.38)
        lies = across[band].mean() if band.any() else 0.5
        if lies > 0.45 if char == "5" else lies < 0.55:
            return True
    if char in HOLES:
        low, high = HOLES[char]
        return not (len(holes) == 1 and low < holes[0] < high or char == "4" and not holes)
    return char in DIGITS and len(holes) != (2 if char == "8" else 0)


def turned_into(char, mask, region, face, origin):
    """The digit that the traced `mask` looks more like than the digit `char`, or None.

    An average over samples that lie wrong can come out as a sound character,
    but not the right one. A page that shows a wrong number is worse than one
    that shows it in plain IESans. Letters are left to `sound`: typefaces draw
    them too differently (a narrow "O" is nearest to IESans's "D").

    Only digits with their holes at the same heights count. Many typefaces
    draw a rounder "6" and "9" than IESans, which overlap its "0" and "8" best,
    but one hole in the lower half is a "6" in all of them.
    """
    if char not in DIGITS:
        return None

    def overlap(reg):
        reg = cv2.resize(reg.astype(np.float32), mask.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
        return int((mask & reg).sum()) / max(int((mask | reg).sum()), 1)

    holes = hole_heights(mask)
    ink = cv2.resize(mask.astype(np.float32), region.shape[::-1], interpolation=cv2.INTER_AREA)
    scores = {}
    for c in DIGITS.replace(char, ""):
        other = face.coverage(c, origin, region.shape)
        theirs = hole_heights(other > 0.5)
        if len(theirs) == len(holes) and all(abs(a - b) < 0.12 for a, b in zip(holes, theirs)):
            scores[c] = overlap(aligned(other, ink, MARGIN // CELL)[0])
    if not scores:
        return None
    best = max(scores, key=scores.get)
    return best if scores[best] > overlap(region) + 0.05 else None


def thinned(t, mask, up=2):
    """`mask` made thinner until it holds as much ink as the picture does there.

    A letter with a thin stroke is traced at a lower coverage to keep that
    stroke, and all its other strokes come out too wide with it: at 0.3 by
    about 40%, so the "W" of a line looked bold beside its "H". Blur moves ink
    but doesn't add any, so the sum of the coverage says how much belongs to
    the letter. Thinning stops before the letter would break up.
    """
    if t.plain is None:
        return mask
    near = cv2.dilate(mask.astype(np.uint8), np.ones((4 * up + 1, 4 * up + 1), np.uint8)) > 0
    ink = cv2.resize(t.plain.astype(np.float32), mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
    want = float(np.clip(ink, 0, 1)[near].sum())
    whole = np.pad(mask, 1).astype(np.uint8)
    depth = cv2.distanceTransform(whole, cv2.DIST_L2, 5)
    shape = pieces(mask)
    best = mask
    for d in np.arange(0.5, depth.max(), 0.5):
        thin = (depth > d).astype(np.uint8)
        # Strokes too narrow to lose that much stay as they are, joined to the rest.
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(d + 1.5) + 1,) * 2)
        lost = whole & (1 - cv2.dilate(thin, disc))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(lost, connectivity=8)
        lost = np.isin(labels, [i for i in range(1, n) if stats[i, 4] >= 4 * up * up]).astype(np.uint8)
        thin |= cv2.dilate(lost, disc) & whole
        thin = thin[1:-1, 1:-1] > 0
        if thin.sum() < want:
            break
        if pieces(thin) == shape:
            best = thin
    return best


def pieces(mask):
    """How many separate parts and how many holes a glyph has."""
    return (cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1,
            cv2.connectedComponents(1 - np.pad(mask, 1).astype(np.uint8), connectivity=4)[0] - 2)


def trace(t, region, up=2, eps=0.6, level=LEVELS[0]):
    """Outline of a template at `level` coverage, as font-unit contours (TrueType winding).

    Only ink that belongs to the glyph lying on `region` is traced (see
    `glyph_mask`).
    """
    mask = thinned(t, glyph_mask(t, region, up, level)[0], up)
    contours, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    step = CELL / up
    u0 = t.origin[0] - CELL / 2 + step / 2
    v0 = t.origin[1] + CELL / 2 - step / 2
    out = []
    for i, c in enumerate(contours):
        if cv2.contourArea(c) < 6:
            continue
        c = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(np.float64)
        if len(c) < 3:
            continue
        pts = np.stack([u0 + c[:, 0] * step, v0 - c[:, 1] * step], axis=1)
        area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
        hole = hier[0][i][3] >= 0
        # TrueType fills clockwise outer contours (y up) and anticlockwise holes.
        if (area > 0) != hole:
            pts = pts[::-1]
        out.append(pts)
    return out


def rescaled(region, coverage, reach):
    """`region` made smaller or larger by up to a fifth, as it lies best on the ink. See `aligned`.

    A serif typeface has shorter capitals than IESans, and its "N" fails the
    checks at IESans's size though it is a perfect "N".
    """
    ink = np.clip(coverage, 0.0, 1.0).astype(np.float32)
    ys, xs = np.nonzero(region > 0.5)
    if not len(ys):
        return region, 0
    h, w = region.shape
    best = None
    for sy in RESCALE:
        for sx in RESCALE:
            # About the middle of its foot, which stays on the baseline.
            cx, foot = (xs.min() + xs.max()) / 2, ys.max()
            grown = cv2.warpAffine(region.astype(np.float32), np.float32([[sx, 0, cx * (1 - sx)], [0, sy, foot * (1 - sy)]]),
                                   (w, h))
            moved, down = aligned(grown, ink, reach)
            score = float((moved * ink).sum()) / max(float(np.sqrt((moved ** 2).sum() * (ink ** 2).sum())), 1e-6)
            if best is None or score > best[0]:
                best = score, moved, down
    return best[1:]


def outline(t, face, drift=0.0):
    """The traced contours of a template, or None where they aren't a sound glyph of its character.

    Sharpening also brings out noise, which can split off as a part of its
    own, so a template that fails is tried once more without it. `drift` is
    how many cells down the face's letters lie as a rule (`drift_of`).
    """
    stock = face.coverage(t.char, t.origin, t.coverage.shape)
    if t.wide != 1:
        x0, _, x1, _ = face.box(t.char)
        middle = ((x0 + x1) / 2 - t.origin[0]) / CELL
        stock = cv2.warpAffine(stock, np.float32([[t.wide, 0, middle * (1 - t.wide)], [0, 1, 0]]), stock.shape[::-1])
    # Resized, a "9" can lie on a "6". A wrong digit is worse than a plain one.
    for lay in (aligned,) if t.char in DIGITS else (aligned, rescaled):
        for coverage in (t.coverage, t.plain):
            if coverage is not None:
                one = replace(t, coverage=coverage)
                found = traced(one, face, stock, *lay(stock, coverage, MARGIN // CELL), drift)
                if found:
                    return found
    return None


def foot(mask, stock):
    """How many cells the `mask` of a template ends below IESans's glyph `stock`."""
    mine, theirs = np.nonzero(mask.any(axis=1))[0], np.nonzero((stock > 0.5).any(axis=1))[0]
    return (mine[-1] + 1) / 2 - (theirs[-1] + 1) if len(mine) and len(theirs) else np.inf


def drift_of(found, face, least=5):
    """How many cells below the page's letters the design's lie, over all of a face's templates.

    A line's baseline comes from its ink, so a "J" that hangs below it puts
    the whole of "JOURNEY" too low. Then all its letters end the same way off,
    and none of them has found another letter's ink.
    """
    feet = []
    for t in found:
        if t.char.isalnum() and t.char not in HANGS:
            stock = face.coverage(t.char, t.origin, t.coverage.shape)
            feet.append(foot(glyph_mask(t, aligned(stock, t.coverage, MARGIN // CELL)[0])[0], stock))
    middle = float(np.median(feet)) if len(feet) >= least else 0.0
    return middle if np.mean([abs(d - middle) <= 3 for d in feet] or [0]) >= 0.6 else 0.0


def off_baseline(t, face, stock, mask, down, drift):
    """Whether the traced `mask` stands too far above or below where the character belongs.

    Text sits on its baseline to within a pixel or so. A character that fits
    best further away has found another letter's ink: a comma, say, the stem
    of the letter before it. A typeface with shorter capitals than IESans's
    fits best further away too, but its letters still end where IESans's do.
    """
    px = CELL * t.size / face.upem
    limit = max(DRIFT_Y[0], DRIFT_Y[1] * t.size)
    if abs(down) * px <= limit:
        return False
    ends = foot(mask, stock) - drift
    return (abs(ends) if t.char not in HANGS else -ends) * px > limit


def traced(t, face, stock, region, down, drift):
    for level in LEVELS:
        mask, reg = glyph_mask(t, region, level=level)
        if (not sound(mask, reg, t.char) or off_baseline(t, face, stock, mask, down, drift)
                or another_digit(t.char, mask)
                or another_digit(t.char, glyph_mask(t, region, level=level, trim=False)[0])
                or turned_into(t.char, mask, region, face, t.origin)):
            continue
        contours = trace(t, region, level=level)
        mine, theirs = contour_area(contours), float(region.sum()) * CELL * CELL
        # A traced glyph far lighter or heavier than IESans's is broken, not a style.
        if contours and theirs > 0 and 0.35 <= -mine / theirs <= 2.0:
            return contours
    return None


def contour_area(contours):
    return sum(0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
               for p in contours)


def kerning(font, left, right):
    """How much `font` moves the glyph `right` when it follows `left`, in font units."""
    for lookup in font["GPOS"].table.LookupList.Lookup if "GPOS" in font else ():
        for sub in lookup.SubTable:
            sub = getattr(sub, "ExtSubTable", sub)
            if sub.LookupType != 2 or left not in sub.Coverage.glyphs:
                continue
            if sub.Format == 1:
                records = sub.PairSet[sub.Coverage.glyphs.index(left)].PairValueRecord
                value = next((r.Value1 for r in records if r.SecondGlyph == right), None)
                if value is None:
                    continue
            else:
                first, second = sub.ClassDef1.classDefs.get(left, 0), sub.ClassDef2.classDefs.get(right, 0)
                value = sub.Class1Record[first].Class2Record[second].Value1
            return getattr(value, "XAdvance", 0) or 0
    return 0


def scaled_glyph(font, name, share):
    """Adds a copy of a glyph at a share of its size to `font`, as a small capital; returns its name."""
    glyf, new, pen = font["glyf"], f"{name}.small", TTGlyphPen(None)
    whole = DecomposingRecordingPen(font.getGlyphSet())      # an accented letter is made of two others
    font.getGlyphSet()[name].draw(whole)
    whole.replay(TransformPen(pen, (share, 0, 0, share, 0, 0)))
    font.setGlyphOrder(font.getGlyphOrder() + [new])
    glyf[new] = pen.glyph()
    glyf[new].recalcBounds(glyf)
    font["hmtx"][new] = (round(font["hmtx"][name][0] * share), getattr(glyf[new], "xMin", 0))
    return new


def build_font(face, outlines, only=None, gaps=None, advances=None, small=1.0):
    """IESans with the given outlines (char -> contours), hinting removed, renamed.

    With `only`, the font holds just those characters. `gaps` moves the second
    character of each pair that much further from the first. `advances` holds
    the characters that take up another width than the face's. With `small`,
    capitals after a word's first letter are drawn at that share of their size;
    in the pairs, such a one is written with SMALLER after it.
    """
    font = TTFont(io.BytesIO(face.data), recalcTimestamp=False)
    glyf = font["glyf"]
    for char, contours in outlines.items():
        name = face.cmap[ord(char)]
        pen = TTGlyphPen(None)
        for pts in contours:
            p = [(int(round(x)), int(round(y))) for x, y in pts]
            pen.moveTo(p[0])
            for q in p[1:]:
                pen.lineTo(q)
            pen.closePath()
        g = pen.glyph()
        glyf[name] = g
        g.recalcBounds(glyf)
        font["hmtx"][name] = ((advances or {}).get(char, font["hmtx"][name][0]), g.xMin)
    if only:
        only = {c for c in only if ord(c) in face.cmap}
        options = subset.Options()
        options.name_IDs = options.name_languages = ["*"]
        options.notdef_outline = True
        options.hinting = False
        cut = subset.Subsetter(options)
        cut.populate(unicodes=map(ord, only))
        cut.subset(font)
    names = {c: face.cmap[ord(c)] for c in sorted(only or ())}
    pairs = []
    if gaps:
        # All pairs of these characters, since the new table takes the old one's place.
        keys = [*names, *(c + SMALLER for c in names if small < 1 and c.isupper())]
        for a in keys:
            for b in keys:
                value = round(kerning(font, names[a[0]], names[b[0]]) + gaps.get((a, b), 0))
                if value:
                    pairs.append((a, b, value))
    capitals = [c for c in names if c.isupper()] if small < 1 else []
    if capitals:
        for c in capitals:
            names[c + SMALLER] = scaled_glyph(font, names[c], small)
        every = " ".join(names[k] for k in names if k[0].isupper())
        plain, marks = " ".join(names[c] for c in capitals), " ".join(names[c] for c in APOSTROPHES if c in names)
        features = "lookup smaller {" + " ".join(f"sub {names[c]} by {names[c + SMALLER]};" for c in capitals) \
                   + f"}} smaller; feature ccmp {{ sub [{every}] [{plain}]' lookup smaller;" \
                   + (f" sub [{every}] [{marks}] [{plain}]' lookup smaller;" if marks else "") + " } ccmp;"
        addOpenTypeFeaturesFromString(font, features, tables=["GSUB"])
    if pairs:
        rules = " ".join(f"pos {names[a]} {names[b]} {value};" for a, b, value in pairs)
        addOpenTypeFeaturesFromString(font, f"feature kern {{ {rules} }} kern;", tables=["GPOS"])
    return finish(font, face.weight)


def finish(font, weight):
    """A changed IESans as WOFF2 bytes: hinting removed, and renamed as its licence asks."""
    glyf = font["glyf"]
    # Changed outlines carry no hints; drop the rest so nothing hints half a font.
    for tag in ("fpgm", "prep", "cvt ", "gasp"):
        if tag in font:
            del font[tag]
    empty = ttProgram.Program()
    empty.fromBytecode(b"")
    for name in font.getGlyphOrder():
        if hasattr(glyf[name], "program"):
            glyf[name].program = empty
    for record in font["name"].names:
        if record.nameID in (1, 16):
            record.string = "IEPage"
        elif record.nameID == 4:
            record.string = f"IEPage {weight}"
        elif record.nameID == 6:
            record.string = f"IEPage-{weight}"
        elif record.nameID == 3:
            record.string = f"IEPage-{weight}-rebuilt-from-design-IESans-Lato-2.015"
    buf = io.BytesIO()
    font.flavor = "woff2"
    font.save(buf)
    return buf.getvalue()


WIDTH_SD = 0.05      # how far a character's width usually is from IESans's, as a share of it
LINE_SD = 0.012      # em; how far a line's letter spacing usually is from the page's
WIDTH_NOISE = (0.7, 0.01)   # px, and share of the width: error of a word's measured ink width
WIDTH_RANGE = 0.2    # most a character's width may change
WIDTH_LEAST = 0.02   # smaller changes are left alone
WIDTH_COUNT = 3      # times a character must occur


def learn_widths(texts, metrics):
    """{character: width in the design / width in IESans} from the words' ink widths.

    A word's ink is as wide as its characters' advances (less the outer side
    bearings) plus letter spacing. The widths, the page's letter spacing and
    each line's deviation from it are solved together by least squares over
    all words, with the usual spread of each as a prior, so a character seen
    in few words stays near IESans. Words that fit badly (a misread, a size
    that is off) count less. One ratio serves all weights.
    """
    rows = []
    for i, t in enumerate(texts):
        weights = t.weights or [t.weight] * len(t.words)
        for w, v, m in zip(t.words, weights, metrics.get([(w.text, v) for w, v in zip(t.words, weights)])):
            if len(w.text) > 1:
                rows.append((i, w, t, v, (m[0] + m[1]) * t.size / 100))
    chars = sorted({c for _, w, *_ in rows for c in w.text})
    if not rows:
        return {}
    column = {c: k for k, c in enumerate(chars)}
    n = len(chars)
    a = np.zeros((len(rows), n + 1 + len(texts)))
    y = np.zeros(len(rows))
    for r, (i, w, t, v, drawn) in enumerate(rows):
        noise = WIDTH_NOISE[0] + WIDTH_NOISE[1] * drawn
        for c, m in zip(w.text, metrics.get([(c, v) for c in w.text])):
            a[r, column[c]] += m[4] * t.size / 100 / noise
        a[r, n] = a[r, n + 1 + i] = (len(w.text) - 1) * t.size / noise
        y[r] = (w.ink[2] - w.ink[0] - drawn) / noise
    prior = np.diag(np.concatenate([np.full(n, 1 / WIDTH_SD), [0.1], np.full(len(texts), 1 / LINE_SD)]))
    trust = np.ones(len(rows))
    for _ in range(8):
        x = np.linalg.lstsq(np.vstack([a * trust[:, None], prior]),
                            np.concatenate([y * trust, np.zeros(len(prior))]), rcond=None)[0]
        trust = np.sqrt(np.minimum(1, 1.5 / np.maximum(np.abs(y - a @ x), 1e-6)))
    out = {}
    for c in chars:
        change = float(np.clip(x[column[c]], -WIDTH_RANGE, WIDTH_RANGE))
        if abs(change) >= WIDTH_LEAST and sum(w.text.count(c) for _, w, *_ in rows) >= WIDTH_COUNT:
            out[c] = 1 + change
    return out


def fitted_fonts(weights, widths, narrow=()):
    """{font weight: woff2 bytes} of IESans with each character of `widths` drawn that much wider.

    `narrow` lists the narrow faces to make as well (indices in emit.NARROW).
    """
    out = {}
    for weight, k in [(w, k) for k in sorted({0, *narrow}) for w in weights]:
        face = Face(weight)
        if k:
            widths_k = {chr(c): widths.get(chr(c), 1.0) * emit.NARROW[k] for c in face.cmap}
        elif widths:
            widths_k = widths
        else:
            continue
        font = TTFont(io.BytesIO(face.data), recalcTimestamp=False)
        glyphs, new = font.getGlyphSet(), {}
        for char, ratio in widths_k.items():
            name = face.cmap.get(ord(char))
            if name is None or face.box(char) is None:
                continue
            drawn = DecomposingRecordingPen(glyphs)
            glyphs[name].draw(drawn)
            pen = TTGlyphPen(None)
            drawn.replay(TransformPen(pen, (ratio, 0, 0, 1, 0, 0)))
            new[name] = pen.glyph(), int(round(font["hmtx"][name][0] * ratio))
        for name, (glyph, advance) in new.items():
            font["glyf"][name] = glyph
            glyph.recalcBounds(font["glyf"])
            font["hmtx"][name] = (advance, glyph.xMin)
        out[emit.face_weight(weight, k)] = finish(font, weight)
    return out


def figure(sample, maps):
    """A drawn letter alone, FIGURE cells high in the middle of a square, or None.

    In a heading the page's place for a letter can be half a letter off, so a
    letter of WHOLE px is taken whole, where its ink ends. Smaller ones often
    touch, and are cut at their places.
    """
    alpha, large = maps[sample.colour][0], sample.size >= WHOLE
    aside = 0.7 * sample.size if large else 2
    ys = np.arange(int(sample.baseline - 1.15 * sample.size), int(sample.baseline + 0.45 * sample.size) + 1)
    xs = np.arange(int(sample.lo - aside), int(sample.hi + aside) + 1)
    ys, xs = ys[(ys >= 0) & (ys < alpha.shape[0])], xs[(xs >= 0) & (xs < alpha.shape[1])]
    if not len(ys) or not len(xs):
        return None
    ink = np.clip(alpha[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], 0, 1).astype(np.float32)
    ink[ink < 0.15] = 0
    inside = (xs + 1 > sample.lo) & (xs < sample.hi)

    def pieces_of(ink):
        n, labels, stats, middles = cv2.connectedComponentsWithStats((ink > 0.3).astype(np.uint8), connectivity=8)
        stats[0] = 0
        return labels, stats, middles[:, 0]
    width, keep = sample.hi - sample.lo, np.zeros(1, bool)
    if large:
        labels, stats, _ = pieces_of(ink)
        mine = np.bincount(labels[:, inside].ravel(), minlength=len(stats)) / np.maximum(stats[:, 4], 1)
        # What runs off the top or the bottom belongs to the lines above and below.
        others = (stats[:, 1] == 0) | (stats[:, 1] + stats[:, 3] == len(ys))
        keep = (mine >= 0.5) & ~others & (stats[:, 2] <= 1.5 * width + 2)
    if not keep.any():
        ink[:, ~inside] = 0
        labels, stats, middles = pieces_of(ink)
        keep = np.abs(middles + xs[0] - (sample.lo + sample.hi) / 2) < 0.375 * width
    keep[0] = False
    # Without specks.
    keep &= stats[:, 4] >= 0.1 * stats[:, 4].max(initial=1, where=keep if large else stats[:, 4] > 0)
    if not keep.any():
        return None
    return fitted_figure(ink * cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8)))


def fitted_figure(ink):
    ys, xs = np.nonzero((ink > 0.3).any(axis=1))[0], np.nonzero((ink > 0.15).any(axis=0))[0]
    if len(ys) < 4 or not len(xs):
        return None
    ink = ink[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
    wide = max(1, min(FIGURE, round(ink.shape[1] * FIGURE / ink.shape[0])))
    out, left = np.zeros((FIGURE, FIGURE), np.float32), (FIGURE - wide) // 2
    out[:, left:left + wide] = cv2.resize(ink, (wide, FIGURE),
                                          interpolation=cv2.INTER_AREA if len(ink) > FIGURE else cv2.INTER_LINEAR)
    return cv2.GaussianBlur(out, (0, 0), 1.0)


@functools.lru_cache
def plain_figures():
    """IESans's own letters and digits, as (their kinds, their figures)."""
    kinds, figures = [], []
    for weight in (400, 700):
        face = Face(weight)
        for size in (15, 30):
            pen = ImageFont.truetype(io.BytesIO(face.ttf), size)
            for char in ALNUM:
                img = Image.new("L", (80, 80), 0)
                ImageDraw.Draw(img).text((15, 15), char, font=pen, fill=255)
                kinds.append(KIND.get(char, char))
                figures.append(fitted_figure(np.asarray(img, np.float32) / 255))
    return np.array(kinds), np.stack(figures)


def apart(figure, others):
    """How different `figure` is from each of `others`, whatever its weight and a cell of place."""
    powers = figure[None] ** np.linspace(0.6, 1.6, 9, dtype=np.float32)[:, None, None]
    pick = np.abs(powers.sum((1, 2))[None] - others.sum((1, 2))[:, None]).argmin(axis=1)
    return np.min([np.abs(others - np.roll(powers, (dy, dx), (1, 2))[pick]).mean((1, 2))
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)


def misread(samples, maps):
    """Positions in `samples` of letters whose ink looks more like another letter than like themselves.

    A letter traced from the picture looks right even where the text says
    another one: read an "e" as "c" and the page's "c" is drawn as an "e", so
    nobody sees that the text is wrong. So each letter is held against all others
    on the page and against IESans's. The same misreading often comes twice,
    and then each speaks for the other, so up to TWINS such witnesses
    are set aside while the page has as many others of that letter.
    """
    at, figures = [], []
    for i, s in enumerate(samples):
        if s.char in ALNUM and (f := figure(s, maps)) is not None:
            at.append(i)
            figures.append(f)
    if not at:
        return set()
    kinds = np.array([KIND.get(samples[i].char, samples[i].char) for i in at])
    plain_kinds, plain = plain_figures()
    every, names = np.concatenate([np.stack(figures), plain]), np.concatenate([kinds, plain_kinds])
    flat = every.reshape(len(every), -1)
    flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    page, out = len(at), set()
    for i in range(page):
        near = flat @ flat[i]
        near[i] = -2
        same = names == names[i]
        nearest = [np.argsort(-np.where(which, near, -2))[:16] for which in (same, ~same)]
        own, other = (n[(near[n] > -2) & which[n]] for n, which in zip(nearest, (same, ~same)))
        like, far = apart(every[i], every[own]), apart(every[i], every[other]).min()
        speak = own[like * CLEARLY <= far]
        if not len(speak) or (len(speak) <= TWINS and speak.max() < page and far < ALIKE
                              and same[:page].sum() - 1 - len(speak) > len(speak)):
            out.add(at[i])
    return out


def rebuild(browser, html, source, plate, fitted=None, texts=()):
    """Fonts for the page's weights with its lettering traced from the design.

    Lines of one face still differ: an image model draws one a little bolder
    or wider than the next, and a big heading's letters outweigh all others in
    the average. So each of `texts` whose letters lie better in a font of its
    own gets one (`own_letters`), under the key (family, weight); its other
    letters are the page's.

    Returns ({weight: woff2 bytes}, report). Weights with nothing to replace
    are left out, and the page keeps its font for them. `fitted` holds the fonts
    the page is drawn in where they are not IESans itself (`fitted_fonts`).
    """
    fitted = fitted or {}
    browser.fresh()
    browser.load(html)
    samples = positions(browser)
    src = np.asarray(source, np.float32)
    plt = np.asarray(plate, np.float32)
    maps = {}
    for s in samples:
        if s.colour not in maps:
            maps[s.colour] = alpha_map(src, plt, s.colour)
    faces = {w: Face(w, fitted.get(w)) for w in sorted({s.weight for s in samples})}
    settle(samples, maps, faces)
    doubtful = misread(samples, maps)
    whole = defaultdict(str)
    for s in samples:
        whole[s.word] += s.char
    told = [f"{samples[i].char} in {whole[samples[i].word]}" for i in sorted(doubtful)]
    found = templates([s for i, s in enumerate(samples) if i not in doubtful], maps, faces)
    outlines = defaultdict(dict)
    report = {"samples": len(samples), "dropped_samples": sum(t.dropped for t in found),
              "replaced": {}, "rejected": [], "looks_like_another": told}
    found = [t for t in found if t.samples >= MIN_SAMPLES and t.mass >= MIN_MASS]
    drift = {w: drift_of([t for t in found if t.weight == w], face) for w, face in faces.items()}
    for t in found:
        # Two or three samples that disagree (a misread, or a letter far
        # from its pen) average into a double image, and are too few for
        # the outlier test in `register` to pick out the odd one. Then the
        # first of them that is a sound letter by itself stands for all. Not
        # for a digit: one of the samples may show another number.
        some = [] if t.singles and t.char in DIGITS else t.singles or [t]
        drawn = (outline(one, faces[t.weight], drift[t.weight]) for one in some)
        contours = next(filter(None, drawn), None)
        if contours:
            outlines[t.weight][t.char] = contours
        else:
            report["rejected"].append(f"{t.char}{t.weight}")
    fonts = {}
    for weight, chars in outlines.items():
        fonts[weight] = build_font(faces[weight], chars)
        report["replaced"][str(weight)] = "".join(sorted(chars))
    lines = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(samples if texts else ()):
        lines[s.line, s.colour][s.weight].append(s)
        s.doubtful = i in doubtful
    names, moves, report["own_letters"] = {}, {}, {}
    # A line's words in another colour have letters of their own: code in a sentence is in another typeface.
    for (line, colour), by_weight in lines.items():
        traced_here = {}
        for weight, group in by_weight.items():
            own, gaps, starts, advances = own_letters(group, maps, faces[weight], outlines[weight], drift[weight])
            moves.update({(line, word): x for word, x in starts.items()})
            traced_here[weight] = group, own, gaps, advances
        # All weights of the line or none: a browser draws a weight that a
        # family lacks in one that it has.
        small = min(s.small for group in by_weight.values() for s in group)
        if small < 1 or any(own or gaps for _, own, gaps, _ in traced_here.values()):
            family = names[line, colour] = f"L{len(names) + 1}"
            for weight, (group, own, gaps, advances) in traced_here.items():
                page = Face(weight, fonts[weight]) if weight in fonts else faces[weight]
                fonts[family, weight] = build_font(page, own, {s.char for s in group}, gaps, advances, small)
                report["own_letters"][f"{family} {weight}"] = "".join(sorted(own))
    for t in texts:
        line = line_of(t, {line for line, _ in lines})
        words = {s.word: s.colour for (at, _), groups in lines.items() if at == line
                 for group in groups.values() for s in group}
        t.family = names.get((line, tuple(float(round(v)) for v in t.runs[0][1])), "")
        if t.spans and len(words) == len(t.words):
            t.families = [names.get((line, words[w]), "") for w in sorted(words)]
            t.nudges = [(dx + moves.get((line, word), 0.0), dy, k)
                        for word, (dx, dy, k) in zip(sorted(words), t.nudges or [(0.0, 0, 1.0)] * len(words))]
    return fonts, report


def alone(t, samples, maps, face, drift):
    """The contours of the one of a letter's `samples` that most of them match, or None.

    Those that match get the shifts that lay them on it.

    The mean of samples that disagree would be drawn double. Often they are
    the same shape, only further from their pens than `register` looks. In
    small capitals, one of them can be the larger letter that starts a word.
    """
    uu, vv, _ = grid(face.box(t.char), COARSE)
    order = sorted(samples, key=lambda s: -s.size)         # as in `templates`
    for one, lead in zip(t.singles, order):
        contours = outline(one, face, drift)
        if not contours:
            continue
        shifts = {}
        want, _ = look(lead, maps[lead.colour], uu, vv, face.upem)
        for s in order:
            reach = 2 * max(SHIFT_X[0], SHIFT_X[1] * s.size)
            tries = []
            for sx in np.linspace(-reach, reach, 33) if s is not lead else (0.0,):
                for sy in np.arange(-SHIFT_Y, SHIFT_Y + 1e-6, 0.25):
                    a, w = look(replace(s, lo=s.lo + sx, hi=s.hi + sx), maps[s.colour], uu, vv, face.upem, sx, sy)
                    tries.append((float((w * (a - want) ** 2).sum()) / max(float(w.sum()), 1e-6), float(sx)))
            error, sx = min(tries) if s is not lead else (0.0, 0.0)
            # Two samples are up to four times as far from each other as from their mean.
            if error <= 3 * DISAGREE and abs(sx) < reach:
                shifts[id(s)] = (sx, 0.0)
        if 2 * len(shifts) > len(order):
            for s in order:
                s.shift = shifts.get(id(s), (0.0, 0.0))
            return contours
    return None


def stock_contours(face, char):
    """The contours of the face's own glyph, its curves in short straight steps."""
    glyphs = face.font.getGlyphSet()
    pen = DecomposingRecordingPen(glyphs)
    glyphs[face.cmap[ord(char)]].draw(pen)
    out = []
    for name, points in pen.value:
        if name == "moveTo":
            out.append([points[0]])
        elif name == "lineTo":
            out[-1].append(points[0])
        elif name == "qCurveTo":
            for middle, end in decomposeQuadraticSegment(points):
                start = np.array(out[-1][-1], float)
                out[-1] += [tuple((1 - k) ** 2 * start + 2 * k * (1 - k) * np.array(middle) + k * k * np.array(end))
                            for k in (0.25, 0.5, 0.75, 1.0)]
    return [np.array(points, float) for points in out]


def likeness(contours, t, face):
    """How well a glyph lies on a template's ink, blurred as the picture is: 1 is the same."""
    ink, up = np.clip(t.coverage if t.plain is None else t.plain, 0, 1).astype(np.float32), 4
    drawn = np.zeros((ink.shape[0] * up, ink.shape[1] * up), np.uint8)
    at = np.array([t.origin[0] - CELL / 2, t.origin[1] + CELL / 2])
    cv2.fillPoly(drawn, [np.round((p - at) * (1, -1) / CELL * up).astype(np.int32) for p in contours], 255)
    drawn = cv2.resize(drawn, ink.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    drawn = cv2.GaussianBlur(aligned(drawn, ink, MARGIN // CELL)[0], (0, 0), PIXEL * face.upem / t.size / CELL)
    return float((drawn * ink).sum()) / max(float(np.sqrt((drawn ** 2).sum() * (ink ** 2).sum())), 1e-6)


def plain_digits(found, own, shared, face):
    """IESans's contours for a small line's digits, where they are more like its ink than the page's digits.

    Small digits aren't traced, and the page's can come from a heading in
    another typeface: "Only 234 Bottles" had the serif digits of a "234"
    above it. Both kinds are the right digits, so none can turn into another.
    """
    here = [t for t in found if t.char in DIGITS and t.char in shared and t.char not in own]
    stock = {t.char: stock_contours(face, t.char) for t in here}
    if here and np.mean([likeness(stock[t.char], t, face) - likeness(shared[t.char], t, face)
                         for t in here]) > PLAIN_DIGIT:
        return stock
    return {}


def height(contours):
    ys = np.concatenate([p[:, 1] for p in contours])
    return float(ys.max() - ys.min())


def own_letters(samples, maps, face, shared, drift):
    """One line's own lettering: ({character: contours}, {pair: font units closer or wider}, {word: px},
    {character: advance}).

    `shared` holds the outlines that the face has for all of its lines; a
    letter that can't be traced here keeps that one. The design's letters don't
    stand where a font puts them either, so each pair gets the gap it has in
    this line, and each word starts where its first letter does.
    """
    copies = [replace(s) for s in samples]
    own, high = {}, {}          # its height against the face's letter, and against IESans's
    found = templates([c for c in copies if not c.doubtful], maps, {face.weight: face})
    # A "J" that hangs below its line makes the whole line's size too large and its baseline too low.
    drift = drift_of(found, face) or drift
    for t in found:
        # The flag of a small "1" can get lost, and then it is an "l".
        if t.mass < MIN_OWN or (t.char in DIGITS and (t.singles or t.size < OWN_DIGIT)):
            continue
        if t.singles:
            contours = alone(t, [c for c in copies if c.char == t.char and not c.doubtful], maps, face, drift)
        else:
            contours = outline(t, face, drift)
        if not contours and not t.singles and t.char.isalpha():
            # One of the line's words can stand higher than the others.
            for word in {c.word for c in copies if c.char == t.char}:
                near = {c.char for c in copies if c.word == word and c.char.isalpha()}
                its = drift_of([o for o in found if o.char in near], face, least=3)
                contours = contours or (outline(t, face, its) if its else None)
        # A small letter can lose a faint part, and a "y" without its tail is a "v".
        if contours:
            plain = np.subtract(*face.box(t.char)[3::-2])
            usual = shared.get(t.char)
            own[t.char] = contours
            high[t.char] = np.array([height(contours) / (height(usual) if usual else plain), height(contours) / plain])
    as_a_rule = np.minimum(np.median(list(high.values()), axis=0), 1.0) if len(high) >= 5 else 1.0
    own = {char: contours for char, contours in own.items() if (high[char] >= SHORTER * as_a_rule).any()}
    own.update(plain_digits(found, own, shared, face))
    k = [s.size / face.upem for s in samples]
    off, ends = [], []
    inner = [0 < i < len(samples) - 1 and samples[i - 1].word == s.word == samples[i + 1].word
             for i, s in enumerate(samples)]
    for s, c, scale in zip(samples, copies, k):
        points = own.get(s.char) or shared.get(s.char)
        move = (c if s.char in own else s).shift[0] if points and not s.doubtful else 0.0
        # At the end of the search the letter hasn't been found, only the ink nearest to it.
        off.append(move if s.char in own or abs(move) < 0.9 * max(SHIFT_X[0], SHIFT_X[1] * s.size) else 0.0)
        x0, x1 = ((min(p[:, 0].min() for p in points), max(p[:, 0].max() for p in points)) if points
                  else (face.box(s.char) or (0, 0, 0, 0))[::2])
        ends.append((s.pen + x0 * scale, s.pen + x1 * scale))
        if points and s.apart and s.char not in own and s.char.isalnum() and inner[len(off) - 1]:
            # A letter that stands alone in its columns is drawn inside them. A word's first
            # and last letters have none of their own on the outer side.
            left, right = (e + off[-1] for e in ends[-1])
            if (left < s.lo - 1 or right > s.hi + 1) and right - left <= s.hi - s.lo:
                off[-1] += (s.lo + s.hi - left - right) / 2
    together = [i for i in range(1, len(samples)) if samples[i - 1].word == samples[i].word]
    for _ in range(3):
        for i in together:
            # A narrow letter can find its neighbour's stem instead of its own.
            lap, was = ends[i - 1][1] + off[i - 1] - ends[i][0] - off[i], ends[i - 1][1] - ends[i][0]
            if lap > max(was, 0):
                off[i - 1 if abs(off[i - 1]) > abs(off[i]) else i] = 0.0
    off = [x + s.moved for x, s in zip(off, samples)]
    # A letter wider or narrower than the face's keeps the blank that the face has on both sides
    # of it, or a word ends beside its ink. What that shifts, the gaps and starts put back.
    advances, shifts, wider = {}, defaultdict(float), defaultdict(float)
    for char, contours in own.items():
        x0, _, x1, _ = face.box(char)
        mine = np.concatenate([p[:, 0] for p in contours])
        was = face.font["hmtx"][face.cmap[ord(char)]][0]
        shifts[char] = float(mine.min()) - x0
        advances[char] = max(round(was + mine.max() - mine.min() - (x1 - x0)), 1)
        wider[char] = advances[char] - was
        own[char] = [p - (shifts[char], 0) for p in contours]
    gaps, starts = defaultdict(list), {}
    key = [s.char + SMALLER * (s.small < 1) for s in samples]
    for i, s in enumerate(samples):
        if i in together:
            b, unit = samples[i - 1], k[i] / s.small           # the line's font unit, px
            grown = wider[b.char]
            if b.small < 1:
                was = face.font["hmtx"][face.cmap[ord(b.char)]][0]
                grown = round((was + grown) * b.small) - was
            gaps[key[i - 1], key[i]].append((off[i] - off[i - 1] + shifts[s.char] * k[i] - shifts[b.char] * k[i - 1])
                                            / unit - grown)
        else:
            starts[s.word] = off[i] + shifts[s.char] * k[i]
    return (own, {pair: float(np.mean(v)) for pair, v in gaps.items() if abs(np.mean(v)) >= 1}, starts, advances)
