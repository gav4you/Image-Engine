"""Lines ruled under or through words: found in the design, taken off the letters, drawn as real text styling.

A reader's word box holds the underline of a link and the line through an old
price as if they were part of the letters. They spoilt the word's measured
height and its traced letters, went out of the picture with the text, and were
never drawn again. So once the words show where such lines are, they are taken
off (`take_off`), and in the finished page they come back as `<u>` and `<s>`
(`put_back`).
"""
import re
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

import ocr

INK = 0.5          # share of the word's contrast from which a pixel belongs to a line
SOFT = 0.3         # and from which one beside the line belongs to a letter, whose edge is softer in small print;
SOFT_DIGIT = 0.4   # one digit is so narrow that its blur alone reaches the line's ends
TRACE = 0.1        # and from which a row beside the line still holds a trace of it
UNDER = 0.8        # share of an underlined word's width; descenders interrupt the line
THROUGH = 0.97     # share of a struck word's width
CLEAR = 0.7        # most ink in the rows beside a line through the word, as a share of its width
OPEN = 0.5         # the same for a line under the word, whose letters end above it
THIN = 0.05        # least a line's thickness; a hairline under a large heading is an ornament
THICK = 0.16       # most a line's thickness, as a share of the word's height
REACH = 0.35       # how far under a word's ink its line may lie, as a share of its height
FEET = 0.06        # most of an underline that letters may stand on, as a share of its width, and more per descender
DESCEND = set("gjpqyQJ,;()[]{}|/\\$@_ç§µ")   # characters that go below the line of the letters
BARS = set("4AHEFBPRetf#-–—=+~±€")            # characters with a bar of their own near the middle
PAST = 0.35        # how far a line may run on past its words, as a share of the height


@dataclass
class Rule:
    kind: str          # "u" under the word or "s" through it
    top: int
    bottom: int        # rows [top, bottom) of the picture
    color: tuple
    x: tuple           # columns [left, right)
    background: tuple
    joined: bool = False   # runs on to the next word of the line


def runs(flags):
    """[(start, end)] of the runs of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def feet(word, share, a, b):
    """Whether an underline in rows [a, b) is only the letters' own feet, as in "22" or "LEE".

    Letters stand above their line; what does reach it goes on below it. `share` holds the word's own columns.
    """
    above, below = share[a - 1] >= INK, share[b] >= INK
    near = max(1, round(0.12 * (word.ink[3] - word.ink[1])))
    beyond = np.convolve(below, np.ones(2 * near + 1), "same") > 0.5
    return (above & ~beyond).mean() > FEET * (1 + sum(c in DESCEND for c in word.text))


def sticks_out(share, a, b, soft):
    """Whether a line in rows [a, b) goes on past the word on both sides, as hardly a stroke of its own letters does."""
    letters = np.flatnonzero((np.delete(share, slice(a, b), axis=0) >= soft).any(axis=0))
    return len(letters) > 0 and letters[0] > 0 and letters[-1] < share.shape[1] - 1


def find(word, source):
    """The line under or through a measured word, or None."""
    if not any(c.isalnum() for c in word.text):
        return None
    x0, y0, x1, y1 = word.ink
    high, wide = y1 - y0, x1 - x0
    digit = len(word.text) == 1 and word.text.isdigit() and word.text not in BARS
    if high < 6 or wide < (0.5 if digit else 0.9) * high:
        return None
    ink = np.array(word.color, float) - word.background
    size = float(ink @ ink)
    if size < 30 ** 2:
        return None
    floor = min(len(source), y1 + max(2, round(REACH * high)) + 1)
    share = (source[y0:floor].astype(float) - word.background) @ ink / size   # 1 where it is all ink
    row = (share[:, x0:x1] >= INK).mean(axis=1)
    best = None
    for a, b in runs(row >= UNDER):
        if not THIN * high <= b - a + 1 <= max(1, round(THICK * high)) + 1 or a == 0 or b >= len(row):
            continue
        # A line through the letters stands apart from the bars of E, H or e, which end with the letter.
        level = ((a + b) / 2) / high
        # Its ends may cover their pixels in part. The end of "9+" is a bar of its own.
        out = not BARS.intersection(word.text[0] + word.text[-1]) and sticks_out(
            share[:high, x0:x1], a, b, SOFT_DIGIT if digit else SOFT)
        rim = len(word.text) > 3 or out
        whole = (share[a:b, x0 + rim:x1 - rim] >= INK).mean(axis=1).min() >= THROUGH
        if 0.25 <= level <= 0.75 and whole and max(row[a - 1], row[b]) <= CLEAR and (
                len(word.text) > 1 or digit and out):
            if all(c in BARS for c in word.text):
                continue
            kind = "s"
        elif level > 0.75 and not digit and max(row[a - 1], row[b]) <= OPEN and not feet(word, share[:, x0:x1], a, b):
            kind = "u"
        else:
            continue
        line = (share[a:b] >= INK).all(axis=0)
        between = (share[:a, x0:x1] < INK).all(axis=0)   # columns without a letter: a line covers them, feet don't
        near = max(1, round(0.25 * high))                # a descender keeps the line off on both sides
        for i in np.flatnonzero(share[a - 1, x0:x1] >= INK) if kind == "u" else ():
            between[max(0, i - near):i + near + 1] = False
        if not digit:
            between[[0, -1]] = False                     # the line's ends may cover their pixels in part
        if kind == "u" and word.text[-1] in ".,;:!?)":
            # The full stop after a link has no line.
            last = np.flatnonzero(line[x0:x1])[-1:]
            if len(last) and x1 - x0 - last[0] <= 0.6 * high:
                between[last[0]:] = False
        if not between.any() or not line[x0:x1][between].all():
            continue
        broken = max((q - p for p, q in runs(~line[x0:x1])), default=0)
        if broken > 0.4 * high:
            continue                                     # two rules with an ornament between them
        # Follow it past the word; its interruptions are no wider than a letter.
        left, right = x0, x1
        gap = max(2, round(0.4 * high)) if kind == "u" else 1
        on = np.flatnonzero(line)
        while (more := on[(on < left) & (on >= left - gap)]).size:
            left = int(more.min())
        while (more := on[(on >= right) & (on < right + gap)]).size:
            right = int(more.max()) + 1
        colour = source[y0 + a:y0 + b, x0:x1][share[a:b, x0:x1] >= INK]
        best = Rule(kind, y0 + a, y0 + b, tuple(int(round(v)) for v in np.median(colour, axis=0)), (left, right),
                    tuple(word.background))
    return best


def similar(a, b):
    return a.kind == b.kind and abs(a.top - b.top) <= 1 and ocr.similar(a.color, b.color)


def whole(found):
    """The lines, each once, that words found piece by piece."""
    out = []
    for rule in sorted(found, key=lambda r: r.x):
        for other in out:
            if similar(rule, other) and rule.x[0] < other.x[1]:
                other.x = (other.x[0], max(other.x[1], rule.x[1]))
                break
        else:
            out.append(replace(rule))
    return out


def without(source, lines):
    """The picture without the lines; what stands above and below each is joined."""
    clean = np.array(source)
    for rule in lines:
        x0, x1 = rule.x
        ink = np.array(rule.color, float) - rule.background
        share = (source[:, x0:x1].astype(float) - rule.background) @ ink / max(float(ink @ ink), 1.0)

        def trace(y):   # a row that the line covers in part: hardly a column of it is free of ink
            return 0 < y < len(source) - 1 and np.mean(share[y] >= TRACE) >= UNDER
        top, bottom = rule.top - trace(rule.top - 1), rule.bottom + trace(rule.bottom)
        k = np.linspace(0, 1, bottom - top + 2)[1:-1, None, None]
        clean[top:bottom, x0:x1] = np.round((1 - k) * clean[top - 1, x0:x1] + k * clean[bottom, x0:x1])
    return clean


def on(word, rule):
    """Whether the line goes under or through the word (measured without it)."""
    x0, y0, x1, y1 = word.ink
    level = ((rule.top + rule.bottom) / 2 - y0) / max(y1 - y0, 1)
    low, high = (0.2, 0.8) if rule.kind == "s" else (0.7, 1 + REACH)
    return low <= level <= high and min(x1, rule.x[1]) - max(x0, rule.x[0]) >= 0.5 * (x1 - x0)


def touches(word, rule):
    """Whether the word stands at the line, not below it as the lower number of a fraction does."""
    x0, y0, x1, y1 = word.ink
    return x0 < rule.x[1] and x1 > rule.x[0] and (y0 + y1) / 2 < rule.top and y1 + REACH * (y1 - y0) >= rule.top


def covers(a, b):
    """Whether two words lie on the same ink: half of the smaller one's box or more."""
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a.ink, b.ink
    both = max(min(ax1, bx1) - max(ax0, bx0), 0) * max(min(ay1, by1) - max(ay0, by0), 0)
    return both >= 0.5 * min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))


def fits(rule, words):
    """The border of a field or a table runs on past the words that stand on it, and a chart's line past its label."""
    held = [w.ink for w in words if on(w, rule)]
    past = PAST * max((y1 - y0 for _, y0, _, y1 in held), default=0)
    return bool(held) and min(i[0] for i in held) - rule.x[0] <= past and rule.x[1] - max(i[2] for i in held) <= past


def tighten(word, clean):
    """Measures a word again in the picture without its line."""
    x0, y0, x1, y1 = word.ink
    part = np.abs(clean[y0:y1, x0:x1].astype(float) - word.background).max(axis=2)
    ys, xs = np.nonzero(part >= max(20, 0.3 * word.contrast))
    if len(ys):
        word.box = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
    word.snapped = True
    ocr.measure(word, clean)


def take_off(source, words, read):
    """(picture without the lines under or through words, its words, each with its `rule`).

    `read` gives the measured words of a picture. Underlined words are read
    again without their line, which makes a "£" of a "€" and puts a full stop
    after a "y". Struck words are not: where the line was, nothing shows
    whether an "8" had its middle, and then it is read as "0" more often.
    """
    lines = [rule for rule in whole(filter(None, (find(w, source) for w in words))) if fits(rule, words)]
    if not lines:
        return source, words
    clean = without(source, lines)
    under = [rule for rule in lines if rule.kind == "u"]

    def beside(w):
        return any(touches(w, rule) for rule in under)
    if under:
        # Only what stands at a line: other words can come out otherwise a second time.
        first, words = [w for w in words if beside(w)], [w for w in words if not beside(w)]
        again = [w for w in read(Image.fromarray(clean)) if beside(w) and not any(covers(w, o) for o in words)]
        # A word that the second reading doesn't have stays as it was read first.
        for w in first:
            if not any(covers(w, o) for o in again):
                tighten(w, clean)
                again.append(w)
        words += again
        lines = [rule for rule in lines if fits(rule, words)]
        clean = without(source, lines)
    for w in words:
        w.rule = next((rule for rule in lines if on(w, rule)), None)
        if w.rule and w.rule.kind == "s":
            tighten(w, clean)
    return clean, words


def put_back(texts):
    """Give the texts their words' lines; returns how many words have one."""
    for t in texts:
        found = [w.rule for w in t.words]
        # One line under two words covers the space between them.
        t.rules = [rule and replace(rule, joined=rule is after)
                   for rule, after in zip(found, found[1:] + [None])] if any(found) else []
    return sum(bool(r) for t in texts for r in t.rules)


SPACES = """() => [...document.querySelectorAll('.w > u, .w > s')].map(el => {
    const node = el.firstChild, next = el.parentElement.nextElementSibling, r = document.createRange();
    if (!node.data.endsWith(' ') || !next) return null;
    r.setStart(node, node.length - 1); r.setEnd(node, node.length);
    return next.getBoundingClientRect().left - r.getBoundingClientRect().right;
})"""


def join(browser, html):
    """The page with every line under several words unbroken.

    Words sit at places of their own, so the space after a word is seldom as wide as the way to the next one.
    """
    if not re.search("<[us] [^>]*>[^<]* </", html):
        return html
    browser.load(html)
    spaces = iter(browser.evaluate(SPACES))

    def widen(match):
        gap = next(spaces)
        return match[0] if not gap else f'{match[1]};word-spacing:{gap:.2f}px"'
    return re.sub(r'(<[us] style="[^"]*)"', widen, html)
