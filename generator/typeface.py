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
import io
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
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
SHIFT_X = 1.0      # px; registration search, at 1/8 px
SHIFT_Y = 0.5      # px; at 1/4 px (Chrome snaps text to whole pixels vertically)
MIN_SAMPLES = 1    # samples a character needs before its outline is replaced
MIN_MASS = 1.0     # and their weight, in 12px-sample units (size/12 squared)
LEVEL = 0.5        # coverage traced as the outline
OUTLIER = 2.5      # samples whose registered error exceeds this many medians are dropped
SHARE = 0.25       # a kept part must lie this much on the IESans glyph laid on the template
SPECK = 0.05       # and be at least this large against the glyph's largest part
FAR = 14           # cells at 2x: and may not reach further from it than this
DRIFT_Y = 1.5      # px a drawn glyph may lie above or below its baseline
MIN_IOU = 0.4      # overlap a traced glyph needs with the IESans glyph laid on it
DISAGREE = 0.02    # median registered error above which two or three samples disagree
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
    out.push({size: parseFloat(cs.fontSize), weight: parseInt(cs.fontWeight, 10),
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
    outline: list = field(default_factory=list)


def positions(browser):
    """Characters of the loaded page's live text with their pen positions."""
    out = []
    for node in browser.evaluate(POSITIONS_JS):
        chars = node["chars"]
        size = node["size"]
        for i, (ch, left, right) in enumerate(chars):
            if ch.isspace():
                continue
            width = max(right - left, 0.2 * size)
            # Claim from halfway to the previous glyph to a little past the
            # advance; the outer ends of a word get a wider margin.
            lo = left - 0.25 * width if i == 0 else (left + chars[i - 1][2]) / 2 - 0.15 * width
            hi = right + (0.25 if i + 1 == len(chars) else 0.15) * width
            out.append(Sample(ch, node["weight"], size, left, node["baseline"],
                              tuple(node["color"]), lo, hi))
    return out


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
        self.font = TTFont(io.BytesIO(self.data))
        self.upem = self.font["head"].unitsPerEm
        self.cmap = self.font.getBestCmap()
        flat = io.BytesIO()
        plain = TTFont(io.BytesIO(self.data))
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
    x = ((sample.pen + float(sx) - 0.5) + uu * k).astype(np.float32)
    y = ((sample.baseline + float(sy) - 0.5) - vv * k).astype(np.float32)
    a = cv2.remap(alpha, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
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
    xs = np.arange(-SHIFT_X, SHIFT_X + 1e-6, 0.25)
    ys = np.arange(-SHIFT_Y, SHIFT_Y + 1e-6, 0.25)
    for _ in range(rounds):
        for s, (_, w) in zip(samples, looks):
            m = maps[s.colour]
            norm = max(float(w.sum()), 1e-6)
            best = None
            for sy in ys:
                for sx in xs:
                    a = look(s, m, uu, vv, upem, sx, sy, alpha_only=True)
                    e = float((w * (a - mean) ** 2).sum()) / norm
                    if best is None or e < best[0]:
                        best = (e, sx, sy)
            for sx in (best[1] - 0.125, best[1] + 0.125):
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
        acc = np.zeros(uu.shape, np.float64)
        tot = np.zeros(uu.shape, np.float64)
        for s in kept:
            a, w = look(s, maps[s.colour], uu, vv, face.upem, *s.shift)
            acc += a * w * weight_of(s)
            tot += w * weight_of(s)
        out.append(Template(char, weight, acc / np.maximum(tot, 1e-6),
                            tot / max(float(tot.max()), 1e-6), origin, len(kept),
                            sum(map(weight_of, kept)), len(group) - len(kept),
                            float(np.median([s.error for s in kept])),
                            min(s.size for s in kept)))
    return out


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


def glyph_mask(t, region, up=2, level=None):
    """The template's ink at `level` that belongs to the glyph on `region`, `up` times finer.

    A part with less than SHARE of its area on `region` (the IESans glyph)
    is a neighbour's ink, often a sliver the claim window cut off, and is
    dropped, as are specks under SPECK of the largest part. The rest is cut
    FAR cells from `region`, which trims strokes of a touching neighbour.
    Returns the mask and `region` at the same scale.
    """
    level = LEVEL if level is None else level
    big = cv2.resize(t.coverage.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    sup = cv2.resize(t.support.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    mask = ((big >= level) & (sup > 0.05)).astype(np.uint8)
    reg = cv2.resize(region.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR) > 0.5
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FAR + 1, 2 * FAR + 1))
    far = cv2.dilate(reg.astype(np.uint8), disc) > 0
    n, lab = cv2.connectedComponents(mask, connectivity=8)
    area = np.bincount(lab.ravel(), minlength=n)
    on = np.bincount(lab[reg].ravel(), minlength=n)
    keep = on >= SHARE * area
    keep[0] = False
    if keep.any():
        keep &= area >= SPECK * area[keep].max()
    return (keep[lab] & far), reg


def sound(mask, reg):
    """Whether a traced glyph is the IESans glyph's character, restyled, and not a broken one.

    It must overlap the IESans glyph (intersection over union of at least
    MIN_IOU) and have as many separate parts: a stroke that fell under half
    coverage splits a letter, and a neighbour's stroke adds a part.
    """
    union = int((mask | reg).sum())
    if union == 0 or int((mask & reg).sum()) < MIN_IOU * union:
        return False
    parts = lambda m: cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1  # noqa: E731
    return parts(mask) == parts(reg)


def trace(t, region, up=2, eps=0.6, level=None):
    """Outline of a template at half coverage, as font-unit contours (TrueType winding).

    Only ink that belongs to the glyph lying on `region` is traced (see
    `glyph_mask`).
    """
    mask, _ = glyph_mask(t, region, up, level)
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


def contour_area(contours):
    return sum(0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
               for p in contours)


def build_font(face, outlines):
    """IESans with the given outlines (char -> contours), hinting removed, renamed."""
    font = TTFont(io.BytesIO(face.data))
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
        font["hmtx"][name] = (font["hmtx"][name][0], g.xMin)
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


def fitted_fonts(weights, widths):
    """{weight: woff2 bytes} of IESans with each character of `widths` drawn that much wider."""
    if not widths:
        return {}
    out = {}
    for weight in weights:
        face = Face(weight)
        font = TTFont(io.BytesIO(face.data))
        glyphs, new = font.getGlyphSet(), {}
        for char, ratio in widths.items():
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
        out[weight] = finish(font, weight)
    return out


def rebuild(browser, html, source, plate, fitted=None):
    """Fonts for the page's weights with its lettering traced from the design.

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
    found = templates(samples, maps, faces)
    outlines = defaultdict(dict)
    report = {"samples": len(samples), "dropped_samples": sum(t.dropped for t in found),
              "replaced": {}, "rejected": []}
    for t in found:
        if t.samples < MIN_SAMPLES or t.mass < MIN_MASS:
            continue
        face = faces[t.weight]
        region, down = aligned(face.coverage(t.char, t.origin, t.coverage.shape), t.coverage, MARGIN // CELL)
        # Text sits on its baseline to within a pixel or so. A character that
        # fits best further away has found another letter's ink: a comma, say,
        # the stem of the letter before it.
        astray = abs(down) * CELL * t.size / face.upem > DRIFT_Y
        # Two or three samples that disagree (a misread, or a letter far
        # from its pen) average into a double image, and are too few for
        # the outlier test in `register` to pick out the odd one.
        if astray or 1 < t.samples < 4 and t.spread > DISAGREE or not sound(*glyph_mask(t, region)):
            report["rejected"].append(f"{t.char}{t.weight}")
            continue
        contours = trace(t, region)
        mine, theirs = contour_area(contours), float(region.sum()) * CELL * CELL
        # A traced glyph far lighter or heavier than IESans's is broken, not a style.
        if not contours or theirs <= 0 or not 0.5 <= -mine / theirs <= 2.0:
            report["rejected"].append(f"{t.char}{t.weight}")
            continue
        outlines[t.weight][t.char] = contours
    fonts = {}
    for weight, chars in outlines.items():
        fonts[weight] = build_font(faces[weight], chars)
        report["replaced"][str(weight)] = "".join(sorted(chars))
    return fonts, report
