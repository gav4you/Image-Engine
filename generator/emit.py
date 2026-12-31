"""Write the scene (containers, rasters, text) as one self-contained HTML page.

Every element is absolutely positioned inside its innermost container, so the
DOM nests the way the design does: a card holds its icon images, its pills and
its text. Text stays live DOM text in embedded IESans fonts; images are only
used for pictorial regions the containers cannot describe.
"""
import base64
from dataclasses import dataclass, field
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image

from ocr import similar
from segment import radius_css, rgb

FONTS = Path(__file__).resolve().parent / "fonts"


@dataclass
class Raster:
    box: tuple
    image: Image.Image
    parent: object = None
    holder: tuple = None          # (container,) or (None,) where it isn't the innermost one
    paint: str = None             # a CSS background drawn in place of the image
    _uri: str = None

    def data_uri(self):
        if self._uri is None:
            buf = BytesIO()
            self.image.save(buf, "WEBP", lossless=True, quality=100, method=4)
            self._uri = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()
        return self._uri


@dataclass
class Text:
    runs: list                    # [(text, colour)]
    x: float                      # pen origin (left of the first advance)
    baseline: float
    weight: int
    size: float
    letter: float = 0.0
    word: float = 0.0
    ascent: float = 0.0           # layout ascent in px for line-height: normal
    tag: str = "p"
    box: tuple = None             # measured ink box in the design
    row: tuple = None             # and that of the line that this is a part of
    parent: object = None
    words: list = field(default_factory=list)
    spans: list = field(default_factory=list)    # per word, see textfit.word_spans
    nudges: list = field(default_factory=list)   # per word (dx, dy, scale), see textfit.nudge_words
    weights: list = field(default_factory=list)  # per word, where a line mixes them
    em_ascent: float = 0.0        # the font's layout ascent per px of size
    families: list = field(default_factory=list) # per word, where a line mixes typefaces
    rules: list = field(default_factory=list)    # per word, the line under or through it, see rules.Rule
    family: str = ""              # a font of its own, for the letters that IESans's faces don't show well

    @property
    def text(self):
        return " ".join(t for t, _ in self.runs)


def inner(parent, box):
    """Innermost container whose outer box holds box."""
    best = None
    for c in sorted(parent, key=lambda c: c.area):
        x0, y0, x1, y1 = c.box
        if x0 - 1 <= box[0] and y0 - 1 <= box[1] and box[2] <= x1 + 1 and box[3] <= y1 + 1:
            deeper = inner(c.children, box)
            best = deeper or c
            break
    return best


def attach(roots, rasters, texts):
    for c in walk(roots):
        c.rasters, c.texts = [], []
    top_rasters, top_texts = [], []
    for r in rasters:
        r.parent = r.holder[0] if r.holder else inner(sorted(roots, key=lambda c: c.area), r.box)
        (r.parent.rasters if r.parent else top_rasters).append(r)
    for t in texts:
        # A part of a line stays with its line, also where it has a pill of its own, or it is read apart from it.
        t.parent = inner(sorted(roots, key=lambda c: c.area), t.row or t.box)
        (t.parent.texts if t.parent else top_texts).append(t)
    return top_rasters, top_texts


def walk(nodes):
    for c in nodes:
        yield c
        yield from walk(c.children)


def origin(parent):
    if parent is None:
        return 0, 0
    bw = parent.border[0] if parent.border else 0
    left, top = (parent.sides[s][0] if s in parent.sides else bw for s in ("left", "top"))
    return parent.box[0] + left, parent.box[1] + top


def px(v):
    return f"{v:.2f}".rstrip("0").rstrip(".") + "px"


NARROW = (1.0, 0.75, 0.65, 0.55)   # widths of the page's faces against IESans


def face_weight(weight, narrow, typeface=0):
    """The font-weight that names a face: 700 is IESans Bold, 702 the same at NARROW[2] of its width.

    712 is the same again with the lettering of the page's second typeface
    (typeface.tell_apart). CSS allows any whole weight and Chrome takes an
    exact match first, so such a face needs no family of its own.
    """
    return weight + 10 * typeface + narrow


def font_faces(weights, fonts=None):
    """@font-face rules for the IESans weights; `fonts` replaces some with rebuilt ones.

    A rebuilt font (typeface.rebuild) is IESans with this design's lettering
    traced in and the same metrics; it keeps the family name IESans in the
    page's CSS so nothing else changes, while its own name table says IEPage.
    A key (family, weight) in `fonts` is one line's own font (Text.family). It
    holds only that line's characters; IESans stands behind it for any others.
    """
    fonts = fonts or {}
    rules = []
    lines = sorted((k for k in fonts if isinstance(k, tuple)), key=lambda k: (len(k[0]), k))
    for key in [*sorted(set(weights)), *lines]:
        family, w = key if isinstance(key, tuple) else ("IESans", key)
        raw = fonts[key] if key in fonts else (FONTS / f"IESans-{w}.woff2").read_bytes()
        data = base64.b64encode(raw).decode()
        note = "/* this design's lettering, rebuilt by generator/typeface.py */" if key in fonts else ""
        rules.append(f'{note}@font-face{{font-family:"{family}";font-style:normal;'
                     f'font-weight:{w};src:url(data:font/woff2;base64,{data}) format("woff2");}}')
    return "\n".join(rules)


def container_html(c, depth):
    ox, oy = origin(c.parent)
    x0, y0, x1, y1 = c.box
    behind = c.parent.fill.color if c.clear and c.parent and c.parent.fill.kind == "solid" else None
    seen_through = behind is not None and max(abs(a - b) for a, b in zip(behind, c.fill.color)) <= 2
    style = [f"left:{px(x0 - ox)}", f"top:{px(y0 - oy)}", f"width:{px(x1 - x0)}", f"height:{px(y1 - y0)}",
             f"background:{'none' if seen_through else c.fill.css()}"]
    if c.image:
        style[-1] += f" url({c.image}) 0 0/100% 100% no-repeat"
    radius = radius_css(c.radius)
    if radius:
        style.append(f"border-radius:{radius}")
    if c.border:
        style.append(f"border:{c.border[0]}px solid {rgb(c.border[1])}")
    for side, (width, color) in c.sides.items():
        style.append(f"border-{side}:{width}px solid {rgb(color)}")
    shadows = c.shadows()
    if shadows:
        style.append(f"box-shadow:{shadows}")
    pad = "  " * depth
    body = children_html(c.rasters, c.children, c.texts, depth + 1)
    return f'{pad}<div class="c" style="{";".join(style)}">\n{body}{pad}</div>\n'


def raster_html(r, depth):
    ox, oy = origin(r.parent)
    x0, y0, x1, y1 = r.box
    if r.paint:
        return ("  " * depth + f'<div class="r" style="left:{px(x0 - ox)};top:{px(y0 - oy)};'
                f'width:{px(x1 - x0)};height:{px(y1 - y0)};background:{r.paint}"></div>\n')
    return ("  " * depth + f'<img class="r" alt="" src="{r.data_uri()}" style="left:{px(x0 - ox)};'
            f'top:{px(y0 - oy)};width:{px(x1 - x0)};height:{px(y1 - y0)}">\n')


def text_html(t, depth):
    ox, oy = origin(t.parent)
    style = [f"left:{px(t.x - ox)}", f"top:{px(round(t.baseline) - t.ascent - oy)}",
             f"font:{t.weight} {px(t.size)}/normal {t.family and t.family + ','}IESans,sans-serif"]
    if t.spans:
        return words_html(t, style, depth)
    if abs(t.letter) >= 0.01:
        style.append(f"letter-spacing:{px(t.letter)}")
    if abs(t.word) >= 0.01:
        style.append(f"word-spacing:{px(t.word)}")
    base = t.runs[0][1]
    style.append(f"color:{rgb(base)}")
    parts = []
    for i, (text, color) in enumerate(t.runs):
        sep = " " if i else ""
        if color == base:
            parts.append(sep + escape(text))
        else:
            parts.append(f'{sep}<span style="color:{rgb(color)}">{escape(text)}</span>')
    return "  " * depth + f'<{t.tag} class="t" style="{";".join(style)}">{"".join(parts)}</{t.tag}>\n'


WORD_LETTER = 0.04   # em; most a word's letter spacing may differ from its line's
WORD_GAP = 0.25      # em; least ink gap between words, about a space in the line


def word_places(t):
    """Per word: (pen offset from the line's left, letter spacing, size, dy).

    Each word is centred on its ink box in the design. Its letter spacing
    may move a little from the line's towards the design's width, and a
    word that would come nearer its neighbour than a space is moved right,
    so the words still read as words. A word's nudge (textfit.nudge_words)
    then scales it about its centre and moves it by dx and whole-pixel dy.
    """
    out, right = [], None
    nudges = t.nudges or [(0.0, 0, 1.0)] * len(t.spans)
    for (centre, width, over, ink, n), (dx, dy, scale) in zip(t.spans, nudges):
        letter = t.letter
        if n >= 2:
            want = (width - t.size * ink / 100) / (n - 1)
            letter = min(max(want, t.letter - WORD_LETTER * t.size), t.letter + WORD_LETTER * t.size)
        drawn = t.size * ink / 100 + letter * (n - 1)
        left = centre - drawn / 2
        if right is not None:
            left = max(left, right + WORD_GAP * NARROW[t.weight % 10] * t.size)
        right = left + drawn
        left += drawn * (1 - scale) / 2 + dx
        out.append((left + over * t.size * scale / 100, letter * scale, t.size * scale, dy))
    return out


def same_ink(rule, ink):
    """Whether a line has the letters' colour, or is a paler layer of it, as between two pixel rows."""
    bg = rule.background
    d, e = [a - b for a, b in zip(rule.color, bg)], [a - b for a, b in zip(ink, bg)]
    k = sum(a * b for a, b in zip(d, e)) / max(sum(b * b for b in e), 1)
    return similar(rule.color, ink) or (0 < k <= 1 and max(abs(a - k * b) for a, b in zip(d, e)) <= 30)


def ruled_html(rule, text, space, baseline, ink, ascent, reach=None):
    """(the word with its line, what follows it). A line that runs on takes in the space.

    CSS can't say where `line-through` goes, so a struck word's line is an underline raised into the letters.
    It lies behind them, which shows where its colour isn't theirs (`ink`): then it is a strip on top,
    as long as the way to the next word (`reach`) where it runs on.
    """
    if rule.kind == "s" and not same_ink(rule, ink):
        strip = f"position:absolute;left:0;width:{px(reach) if rule.joined and reach else '100%'};" \
                f"top:{ascent + rule.top - baseline}px;height:{rule.bottom - rule.top}px;background:{rgb(rule.color)}"
        return f'<s style="text-decoration:none;position:relative">{text}<i style="{strip}"></i></s>', space
    if rule.joined:
        text, space = text + space, ""
    style = f"text-decoration:underline {rule.bottom - rule.top}px {rgb(rule.color)};" \
            f"text-underline-offset:{rule.top - baseline}px"
    if rule.kind == "s":
        style += ";text-decoration-skip-ink:none"
    return f'<{rule.kind} style="{style}">{text}</{rule.kind}>', space


def words_html(t, style, depth):
    """A line whose words each sit at their own measured place.

    The design's lettering is not a real font, so its word gaps and widths
    drift from any font's. Each word is a span at its own offset; spaces stay
    in the text, so the line copies as one line.
    """
    base = t.runs[0][1]
    style.append(f"color:{rgb(base)}")
    colours = [c for text, c in t.runs for _ in text.split(" ")]
    last = len(t.words) - 1
    em_ascent = t.em_ascent or t.ascent / max(t.size, 1e-6)
    parts = []
    places = word_places(t)
    for i, (w, (dx, letter, size, dy), c) in enumerate(zip(t.words, places, colours)):
        st, down = [f"left:{px(dx)}"], dy
        if abs(size - t.size) >= 0.005:
            # Chrome rounds the ascent of line-height: normal; keep the baseline.
            st.append(f"font-size:{px(size)}")
            dy += t.ascent - round(em_ascent * size)
        if dy:
            st.append(f"top:{dy}px")
        if abs(letter) >= 0.01:
            st.append(f"letter-spacing:{px(letter)}")
        if t.weights and t.weights[i] != t.weight:
            st.append(f"font-weight:{t.weights[i]}")
        if t.families and t.families[i] != t.family:
            st.append(f"font-family:{t.families[i] and t.families[i] + ','}IESans,sans-serif")
        if c != base:
            st.append(f"color:{rgb(c)}")
        text, space = escape(w.text), " " if i < last else ""
        if t.rules and t.rules[i]:
            text, space = ruled_html(t.rules[i], text, space, round(t.baseline) + down, c,
                                     round(em_ascent * size), places[i + 1][0] - dx if i < last else None)
        parts.append(f'<span class="w" style="{";".join(st)}">{text}{space}</span>')
    return "  " * depth + f'<{t.tag} class="t" style="{";".join(style)}">{"".join(parts)}</{t.tag}>\n'


def children_html(rasters, containers, texts, depth):
    out = [raster_html(r, depth) for r in rasters if not r.holder]
    out += [container_html(c, depth) for c in sorted(containers, key=lambda c: -c.area)]
    # A touch-up is clear wherever a box lies on top, but it covers that box's shadow.
    out += [raster_html(r, depth) for r in rasters if r.holder]
    def place(t):                 # parts of one line stay together, from left to right
        left, top = (t.row or t.box)[:2]
        return top, left, t.box[0]
    out += [text_html(t, depth) for t in sorted(texts, key=place)]
    return "".join(out)


def used_weights(texts):
    return sorted({w for t in texts for w in (t.weight, *t.weights)}) or [400]


def document(background, roots, rasters, texts, title="Generated page", weights=None, fonts=None,
             size=(1536, 864)):
    """The whole page; `size` is the design's (width, height) in pixels."""
    top_rasters, top_texts = attach(roots, rasters, texts)
    weights = weights or used_weights(texts)
    css = f"""{font_faces(weights, fonts)}
html,body{{margin:0;padding:0}}
body{{position:relative;width:{size[0]}px;height:{size[1]}px;overflow:hidden;background:{background};
font-family:IESans,sans-serif}}
.c{{position:absolute;box-sizing:border-box}}
.r{{position:absolute;display:block}}
.t{{position:absolute;margin:0;white-space:pre;z-index:1;font-variant-ligatures:none}}
.w{{position:absolute;top:0}}"""
    body = children_html(top_rasters, roots, top_texts, 1)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width={size[0]}">
<meta name="generator" content="Image-Engine generator">
<title>{escape(title)}</title>
<style>
{css}
</style>
</head>
<body>
{body}</body>
</html>
"""
