"""What a page shows: its words, boxes and pictures, read from the page itself.

`read(browser, ...)` looks at the page that is loaded now and returns a scene:

    size      (width, height)
    frame     the screenshot
    words     live text, one entry per word as a person sees it: text, box (its
              ink), colour, letters (where each starts and ends)
    boxes     cards, buttons, badges, strips: every element whose own background
              or border draws an edge that can be seen
    pictures  photos, drawings, icons (also those of icon fonts), emojis, controls
    ignore    places whose right answer is not known, such as words cut off by an edge

The same reader is used for a design whose code we have, where it gives the right
answers, and for the page that the engine made from its picture. No text reader
(OCR) is involved, so none can be wrong.

What cannot be seen is left out. That is measured, not guessed: each thing is
switched off, and it counts only when the screenshot changes.
"""
import re

import cv2
import numpy as np

COLLECT = r"""() => {
  const W = innerWidth, H = innerHeight;
  const freeze = document.createElement('style');
  freeze.textContent = '*,*::before,*::after{transition:none!important;animation:none!important;' +
    'caret-color:transparent!important}' +
    '.pf-paint{background:none!important;border-color:transparent!important;box-shadow:none!important}' +
    '.pf-hide{visibility:hidden!important}' +
    '::highlight(pf-off){color:transparent!important;-webkit-text-fill-color:transparent!important;' +
    '-webkit-text-stroke-color:transparent!important;text-shadow:none!important}' +
    '.pf-notext *,.pf-notext *::before,.pf-notext *::after,.pf-notext *::placeholder{' +
    'color:transparent!important;-webkit-text-fill-color:transparent!important;' +
    '-webkit-text-stroke-color:transparent!important;text-shadow:none!important;' +
    'text-decoration-color:transparent!important}' +
    '.pf-notext svg text,.pf-notext svg tspan{fill:transparent!important;stroke:transparent!important}';
  document.head.appendChild(freeze);
  const r4 = r => [r.left, r.top, r.right, r.bottom];
  const cut = (a, b) => [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])];
  const area = a => Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const styles = new Map();
  const css = el => { if (!styles.has(el)) styles.set(el, getComputedStyle(el)); return styles.get(el); };
  const clips = new Map();
  // The part of the page in which an element's content can be seen.
  const clip = el => {
    if (!el || el === document.documentElement) return [0, 0, W, H];
    if (clips.has(el)) return clips.get(el);
    let c = clip(css(el).position === 'fixed' ? null : el.parentElement);
    if (el !== document.body && /hidden|clip|auto|scroll/.test(css(el).overflowX + css(el).overflowY))
      c = cut(c, r4(el.getBoundingClientRect()));
    clips.set(el, c);
    return c;
  };
  const shown = el => {
    for (let e = el; e; e = e.parentElement) {
      const s = css(e);
      if (s.display === 'none' || +s.opacity < 0.05) return false;
    }
    return css(el).visibility === 'visible';
  };
  const ICON_FONT = /icon|awesome|glyph|symbol|feather|pe-7|ionic/i;
  const PRIVATE = /[\uE000-\uF8FF]|[\u{F0000}-\u{10FFFD}]/u;
  const styled = (t, s) => s.textTransform === 'uppercase' ? t.toUpperCase()
    : s.textTransform === 'lowercase' ? t.toLowerCase()
    : s.textTransform === 'capitalize' ? t.replace(/(^|[\s\-(])(\p{L})/gu, (m, a, b) => a + b.toUpperCase()) : t;
  const words = [], pictures = [], boxes = [], glyphs = [], ignore = [];
  const ranges = window.__pfRanges = [];
  let next = 0;
  const tag = el => { if (!el.dataset.pf) el.dataset.pf = ++next; return el.dataset.pf; };
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode, el = node.parentElement, raw = node.textContent;
    if (!raw.trim() || ['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'OPTION', 'TEXTAREA', 'TITLE'].includes(el.tagName)) continue;
    if (!shown(el)) continue;
    const s = css(el), see = clip(el);
    const icon = ICON_FONT.test(s.fontFamily.split(',')[0]) || PRIVATE.test(raw);
    const text = styled(raw, s), same = text.length === raw.length;
    for (const m of raw.matchAll(/\S+/g)) {
      const range = document.createRange();
      range.setStart(node, m.index); range.setEnd(node, m.index + m[0].length);
      const rects = [...range.getClientRects()].map(r4).filter(r => area(r) > 0);
      if (!rects.length) continue;
      const whole = rects.reduce((a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])]);
      const seen = cut(whole, see);
      if (area(seen) <= 0) continue;
      const lines = new Set(rects.map(r => Math.round(r[1] / 6))).size;
      if (icon) { glyphs.push({box: seen, kind: 'icon'}); continue; }
      if (area(seen) < 0.97 * area(whole) || lines > 1 && whole[3] - whole[1] > 1.8 * (rects[0][3] - rects[0][1])) {
        ignore.push(seen); continue;
      }
      // Where each letter stands. A letter of two code units (an emoji) spoils the count, then none is kept.
      const letters = [];
      for (let i = m.index; same && i < m.index + m[0].length; i++) {
        const one = document.createRange();
        one.setStart(node, i); one.setEnd(node, i + 1);
        const r = one.getBoundingClientRect();
        letters.push([r.left, r.right]);
      }
      ranges.push(range);
      words.push({letters, ranges: [ranges.length - 1], text: same ? text.substr(m.index, m[0].length) : styled(m[0], s), box: whole,
                  painted: s.webkitBackgroundClip === 'text' ? tag(el) : null, open: m.index === 0, close: m.index + m[0].length === raw.length});
    }
  }
  const pen = document.createElement('canvas').getContext('2d');
  for (const el of document.body.querySelectorAll('*')) {
    if (el.ownerSVGElement || !shown(el)) continue;
    const name = el.tagName.toUpperCase();
    if (['SCRIPT', 'STYLE', 'BR', 'OPTION'].includes(name)) continue;
    const s = css(el), rect = r4(el.getBoundingClientRect()), box = cut(rect, name === 'IMG' || name === 'SVG' ? clip(el.parentElement) : cut(clip(el.parentElement), [0, 0, W, H]));
    if (box[2] - box[0] < 5 || box[3] - box[1] < 5) continue;
    const type = (el.type || '').toLowerCase();
    if (['IMG', 'SVG', 'CANVAS', 'VIDEO', 'IFRAME', 'OBJECT'].includes(name)) {
      pictures.push({id: tag(el), box, kind: name === 'SVG' || name === 'CANVAS' ? 'drawing' : 'photo', by: 'pf-hide'});
    } else if (name === 'INPUT' && ['checkbox', 'radio', 'range', 'color', 'file'].includes(type)) {
      pictures.push({id: tag(el), box, kind: 'control', by: 'pf-hide'});
      continue;
    } else if (s.backgroundImage.includes('url(')) {
      pictures.push({id: tag(el), box, kind: 'photo', by: 'pf-paint'});
    }
    const paint = s.backgroundImage.includes('gradient') || !/, 0\)$|transparent/.test(s.backgroundColor);
    const lines = ['Top', 'Right', 'Bottom', 'Left'].filter(k => parseFloat(s['border' + k + 'Width']) > 0 && !/, 0\)$|transparent/.test(s['border' + k + 'Color'])).length;
    if (!['IMG', 'SVG', 'CANVAS', 'VIDEO', 'IFRAME', 'OBJECT'].includes(name) && el !== document.body && (paint || lines >= 3 || s.boxShadow !== 'none'))
      boxes.push({id: tag(el), box});
    // Text that the page's code does not hold as text nodes.
    let value = null;
    if (name === 'INPUT' && !['hidden', 'image', 'date', 'time', 'number', 'month', 'week', 'datetime-local'].includes(type)) value = el.value || el.placeholder;
    if (name === 'SELECT' && el.selectedOptions.length && !el.multiple && el.size < 2) value = el.selectedOptions[0].text.trim();
    if (type === 'password' && el.value) value = null;
    // A floating label hides its field's hint until someone types there.
    const hint = getComputedStyle(el, '::placeholder');
    const hidden = !el.value && value && (/, 0\)$|transparent/.test(hint.color) || parseFloat(hint.opacity) === 0);
    if (hidden) value = null;
    const field = ['INPUT', 'SELECT', 'TEXTAREA'].includes(name);
    if (value && value.trim()) {
      const f = k => parseFloat(s[k]) || 0;
      const l = rect[0] + f('borderLeftWidth') + f('paddingLeft'), r = rect[2] - f('borderRightWidth') - f('paddingRight');
      const size = f('fontSize'), mid = (rect[1] + f('borderTopWidth') + f('paddingTop') + rect[3] - f('borderBottomWidth') - f('paddingBottom')) / 2;
      pen.font = `${s.fontStyle} ${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
      pen.letterSpacing = s.letterSpacing === 'normal' ? '0px' : s.letterSpacing;
      const t = styled(value, s), total = pen.measureText(t).width;
      let x0 = l;
      if (['submit', 'button', 'reset'].includes(type) || s.textAlign === 'center') x0 = (l + r - total) / 2;
      else if (s.textAlign === 'right' || s.direction === 'rtl') x0 = null;
      if (x0 === null) ignore.push(box);
      else for (const m of t.matchAll(/\S+/g)) {
        const a = x0 + pen.measureText(t.slice(0, m.index)).width, b = a + pen.measureText(m[0]).width;
        const w = [a, mid - 0.62 * size, b, mid + 0.62 * size];
        if (b > r + 1 || area(cut(w, clip(el))) < 0.97 * area(w)) ignore.push(cut(w, clip(el)));
        else words.push({text: m[0], box: w, open: false, close: false});
      }
    } else if (field && !hidden) ignore.push(box);
    for (const p of ['::before', '::after']) {
      const q = getComputedStyle(el, p), c = q.content;
      if (!c || ['none', 'normal', '""', "''"].includes(c) || q.display === 'none') continue;
      if (/^url/.test(c)) { ignore.push(box); continue; }
      glyphs.push({box: [box[0] - 24, box[1] - 4, box[2] + 24, box[3] + 4],
                   kind: PRIVATE.test(c) || ICON_FONT.test(q.fontFamily.split(',')[0]) || !/[\p{L}\p{N}]/u.test(c) && !/[\p{P}]/u.test(c) ? 'icon' : 'mark'});
    }
  }
  return {words, pictures, boxes, glyphs, ignore};
}"""

SWITCH = """([ids, name, on]) => { for (const i of ids)
    document.querySelector(`[data-pf="${i}"]`)?.classList.toggle(name, on); }"""
NO_TEXT = "on => document.documentElement.classList.toggle('pf-notext', on)"
WORDS_OFF = """ids => ids.length ? CSS.highlights.set('pf-off', new Highlight(...ids.map(i => window.__pfRanges[i])))
    : CSS.highlights.delete('pf-off')"""
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u231A-\u23FF\u2190-\u21FF\u25A0-\u25FF"
                   "\uFE0F\u200D\u20E3\U000E0020-\U000E007F]+")
QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-",
                        "…": "...", "\u00a0": " ", "\u00ad": "", "\u200b": "", "×": "x"})


def plain(text):
    """Text for comparing: quotes and dashes that look alike count as the same."""
    return text.translate(QUOTES)


def whole(box, size, pad=0):
    x0, y0, x1, y1 = box
    return (max(0, int(np.floor(x0 + 0.02)) - pad), max(0, int(np.floor(y0 + 0.02)) - pad),
            min(size[0], int(np.ceil(x1 - 0.02)) + pad), min(size[1], int(np.ceil(y1 - 0.02)) + pad))


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def overlap(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    i = overlap(a, b)
    return i / max(area(a) + area(b) - i, 1e-9)


def change(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)


def join(words):
    """Pieces that touch are one word to the eye: "$" and "15" in two elements."""
    out = []
    for w in words:
        if out:
            p = out[-1]
            tall = min(p["box"][3] - p["box"][1], w["box"][3] - w["box"][1])
            level = min(p["box"][3], w["box"][3]) - max(p["box"][1], w["box"][1])
            if p["close"] and w["open"] and level > 0.6 * tall and -1 <= w["box"][0] - p["box"][2] <= 0.5:
                a, b = p["box"], w["box"]
                p.update(text=p["text"] + w["text"], close=w["close"], ranges=p.get("ranges", []) + w.get("ranges", []),
                         letters=p.get("letters", []) + w.get("letters", []),
                         box=[min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
                continue
        out.append(dict(w))
    return out


def ink(mask, box, least=4):
    """The tight box around the text's own pixels in box, or None when there are fewer than `least`."""
    x0, y0, x1, y1 = box
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if len(ys) < least:
        return None
    return (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)


def crowded(words, mask, size):
    """Groups of words whose place in the code doesn't fit their ink, to be looked at apart.

    A heading with tight lines reaches into its neighbours: its place then holds their
    ink too, or cuts off its own. Words of one group stand on lines that don't touch.
    """
    boxes = [whole(w["box"], size) for w in words]
    groups = []
    for i, (w, b) in enumerate(zip(words, boxes)):
        if not w.get("ranges") or w.get("painted"):
            continue
        x0, y0, x1, y1 = b
        spills = any((mask[y, x0:x1] & mask[n, x0:x1]).any() for y, n in ((y0, y0 - 1), (y1 - 1, y1)) if 0 <= n < size[1])
        if not spills and not any(j != i and overlap(b, o) > 0.1 * area(b) for j, o in enumerate(boxes)):
            continue
        h = (y1 - y0) // 2
        reach = (x0, max(0, y0 - h), x1, min(size[1], y1 + h))
        for g in groups:
            if not any(overlap(reach, r) for _, r in g):
                g.append((i, reach))
                break
        else:
            groups.append([(i, reach)])
    return groups


def outlined(f):
    """The share of the outline that can be seen in f, a box with 3 pixels around it."""
    seen = []
    for turn in range(4):
        inside, outside = f[3:5, 3:-3], f[0:2, 3:-3]
        if (outside < 0).any():                # a box at the edge of the picture has no outline there
            return 0
        seen.append(np.abs(inside - outside).max(axis=(0, 2)) >= 2)
        f = np.rot90(f)
    return np.concatenate(seen).mean()


def edged(frame, changed, box, share=0.6):
    """Can the outline of box be seen, and does the thing that was switched off draw it?

    changed is the screenshot's change without it. A round button touches its
    box in four places only, so there its area decides. A card in nearly the colour of the
    page is drawn by its shadow, just outside. The filled part of a progress bar hides
    part of its track, so less of an outline is enough when all of it can be seen.
    """
    x0, y0, x1, y1 = box
    c = changed[y0:y1, x0:x1] >= 4
    d = min(3, c.shape[0], c.shape[1])
    f = np.pad(frame.astype(np.int16), ((3, 3), (3, 3), (0, 0)), constant_values=-1)[y0:y1 + 6, x0:x1 + 6]
    c3 = np.pad(changed, 3)[y0:y1 + 6, x0:x1 + 6] >= 4
    c3[3:-3, 3:-3] = c
    n = 3 + d
    sides = np.concatenate([c3[:n, 3:-3].any(axis=0), c3[-n:, 3:-3].any(axis=0),
                            c3[3:-3, :n].any(axis=1), c3[3:-3, -n:].any(axis=1)])
    if sides.mean() < share and not (sides.mean() >= 0.25 and outlined(f) >= 0.8):
        ellipse = np.zeros(c.shape, np.uint8)
        cv2.ellipse(ellipse, ((c.shape[1] / 2, c.shape[0] / 2), (c.shape[1], c.shape[0]), 0), 1, -1)
        e = ellipse.astype(bool)
        return bool(c[e].mean() >= 0.6 and c[~e].mean() < 0.3) if (~e).any() else False
    # Cells with one colour side by side have edges in the code that nobody sees.
    c = c3
    for turn in range(4):                       # the top side, then the others turned to the top
        inside, outside, drawn = f[3:5, 3:-3], f[0:2, 3:-3], c[:5, 3:-3].any(axis=0)
        if (outside >= 0).all():
            seen = np.abs(inside - outside).max(axis=(0, 2)) >= 2
            # The ends of a pill are round: only a short part of them touches its box.
            # A photo in a card can cover a whole side; then the photo's edge is the card's.
            if (seen[drawn] if drawn.mean() >= 0.15 else seen).mean() < share:
                return False
        f, c = np.rot90(f), np.rot90(c)
    return True


def read(browser):
    size = browser.size
    found = browser.evaluate(COLLECT)
    frame = browser.capture()
    browser.evaluate(NO_TEXT, True)
    bare = browser.capture()
    browser.evaluate(NO_TEXT, False)
    text = change(frame, bare)
    mask = text >= 16

    def switched(items, name):
        """The screenshot's change when these things alone are switched off."""
        ids = [i["id"] for i in items]
        browser.evaluate(SWITCH, [ids, name, True])
        off = browser.capture()
        browser.evaluate(SWITCH, [ids, name, False])
        return change(frame, off)

    scene = dict(size=size, frame=frame, words=[], boxes=[], pictures=[],
                 ignore=[whole(b, size) for b in found["ignore"]])
    left = mask.copy()          # text pixels that no word accounts for
    found_words = join(found["words"])
    alone = {}
    for group in crowded(found_words, mask, size):
        browser.evaluate(WORDS_OFF, [r for i, _ in group for r in found_words[i]["ranges"]])
        off = change(frame, browser.capture())
        browser.evaluate(WORDS_OFF, [])
        for i, reach in group:
            tight = ink(off >= 16, reach)
            if tight is not None:
                alone[i] = tight, off
    for i, w in enumerate(found_words):
        box = whole(w["box"], size)
        tight, shape = alone.get(i) or (ink(mask, box, 2 if len(w["text"]) == 1 else 4), text)     # a "·" has few
        if tight is None and w.get("painted"):    # letters cut out of a gradient have no colour of their own
            shape = switched([dict(id=w["painted"])], "pf-paint")
            tight = ink(shape >= 16, box)
        left[box[1]:box[3], box[0]:box[2]] = False
        if tight is None:
            continue
        bare_text = EMOJI.sub("", w["text"])
        if not bare_text:
            scene["pictures"].append(dict(box=tight, kind="emoji", text=w["text"]))
            continue
        if bare_text != w["text"]:
            scene["ignore"].append(box)
            continue
        x0, y0, x1, y1 = tight
        t = shape[y0:y1, x0:x1]
        core = t >= max(16, np.percentile(t, 90))
        colour = np.median(frame[y0:y1, x0:x1][core], axis=0)
        scene["words"].append(dict(text=plain(w["text"]), box=tight, colour=[int(v) for v in colour],
                                   letters=w.get("letters", [])))
    # What is left of the text's pixels are icons of icon fonts and marks such as bullets.
    joined = cv2.dilate(left.astype(np.uint8), np.ones((7, 7), np.uint8))
    count, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    for k in range(1, count):
        x, y, w, h = (int(v) for v in stats[k, :4])
        tight = ink(left & (lab == k), (x, y, x + w, y + h))
        if tight is None:
            continue
        near = [g["kind"] for g in found["glyphs"] if overlap(tight, whole(g["box"], size)) > 0.5 * area(tight)]
        if not near:
            continue
        if "icon" not in near or min(tight[2] - tight[0], tight[3] - tight[1]) < 5:
            scene["ignore"].append(tight)
        else:
            scene["pictures"].append(dict(box=tight, kind="icon"))

    for p in found["pictures"]:
        box = whole(p["box"], size)
        x0, y0, x1, y1 = box
        if area(box) < 25:
            continue
        c = switched([p], p["by"])[y0:y1, x0:x1] >= 4
        if c.sum() < 30 or c.mean() < 0.03 and p["kind"] != "drawing":     # a chart can be thin lines only
            continue
        ys, xs = np.nonzero(c)
        tight = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
        kind = p["kind"]
        if kind != "control" and max(tight[2] - tight[0], tight[3] - tight[1]) <= 48:
            kind = "icon"
        if not any(iou(tight, q["box"]) > 0.95 for q in scene["pictures"]):
            scene["pictures"].append(dict(box=tight, kind=kind))
    for b in found["boxes"]:
        box = whole(b["box"], size)
        w, h = box[2] - box[0], box[3] - box[1]
        if min(w, h) < 8 or w * h < 300 or w * h > 0.98 * size[0] * size[1]:
            continue
        if any(max(abs(p - q) for p, q in zip(box, o["box"])) <= 2 for o in scene["boxes"]):
            continue
        # Two things in the same place hide each other: they are one box to the eye.
        same = [o for o in found["boxes"] if max(abs(p - q) for p, q in zip(b["box"], o["box"])) <= 1]
        if edged(frame, switched(same, "pf-paint"), box):
            scene["boxes"].append(dict(box=box))
    return scene


def ink_mask(scene, pad=3):
    """Where the scene's words are, padded."""
    m = np.zeros((scene["size"][1], scene["size"][0]), np.uint8)
    for w in scene["words"]:
        x0, y0, x1, y1 = whole(w["box"], scene["size"], pad)
        cv2.rectangle(m, (x0, y0), (x1 - 1, y1 - 1), 1, -1)
    return m.astype(bool)
