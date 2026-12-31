"""Text-reading benchmark on rendered pages whose true words come from the DOM.

    python generator/ocrbench.py OUT.json [--synthetic N] [--engines a,b] [PAGE.html ...]

Every page is rendered under the generator's capture contract. The true
words and their boxes are read from the DOM (a Range for each visible
word), so the score needs no hand labels. `--synthetic N` adds N generated
dashboards in eleven system fonts; missing fonts fall back, so other
machines give other numbers. Engines:

  tess-plain  Tesseract psm 3 on the 1x grey screenshot (plain usage)
  tess2       the two-pass reading the text-recall metric uses
  tess4       tess2 plus the adaptive passes (build.py --reader tesseract)
  ppv6        PP-OCRv6 small through RapidOCR 3 as it comes, with its own
              word boxes
  ppv6-2x     the same on a 2x upscale
  ppocr       build.py --reader ppocr: PP-OCRv6 split at separators, boxes
              snapped to the glyphs
  textreader  build.py --reader textreader: text-reader's words, boxes snapped

The PP-OCRv6 engines are skipped when rapidocr or onnxruntime is missing.

Scores per page: exact and loose word recall (same text at the same place),
precision of the engine's words, and line CER (edit distance of each true
line against the engine words that fall inside it).
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr  # noqa: E402
from render import Browser  # noqa: E402

GT_JS = r"""() => {
  const out = [], W = innerWidth, H = innerHeight;
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node, id = 0;
  while ((node = walker.nextNode())) {
    const el = node.parentElement;
    if (!el || ['SCRIPT', 'STYLE', 'TITLE', 'NOSCRIPT'].includes(el.tagName)) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
    if (/rgba\(.*,\s*0\)$/.test(cs.color) || cs.color === 'transparent') continue;
    const block = el.closest('p,h1,h2,h3,h4,h5,h6,li,button,a,label,td,th,div,span') || el;
    const text = node.textContent, re = /\S+/g;
    let m;
    while ((m = re.exec(text))) {
      const r = document.createRange();
      r.setStart(node, m.index); r.setEnd(node, m.index + m[0].length);
      const rs = r.getClientRects();
      if (!rs.length) continue;
      const b = rs[0];
      if (b.width < 1 || b.height < 1 || b.right <= 0 || b.bottom <= 0 || b.left >= W || b.top >= H) continue;
      const cx = Math.min(W - 1, Math.max(0, (b.left + b.right) / 2));
      const cy = Math.min(H - 1, Math.max(0, (b.top + b.bottom) / 2));
      const hit = document.elementFromPoint(cx, cy);
      const visible = !!hit && (hit === el || el.contains(hit) || hit.contains(el));
      if (!block.dataset.gtid) block.dataset.gtid = String(++id);
      out.push({text: m[0], box: [b.left, b.top, b.right, b.bottom], visible,
                size: parseFloat(cs.fontSize), block: block.dataset.gtid});
    }
  }
  return out;
}"""

ALNUM = re.compile(r"[A-Za-z0-9]")


def loose(t):
    return t.strip(".,:;!?()[]{}\"'“”‘’…·•|").lower()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def within(p, b, pad=2):
    return b[0] - pad <= p[0] <= b[2] + pad and b[1] - pad <= p[1] <= b[3] + pad


def same_place(g, o):
    return within(centre(o), g) or within(centre(g), o)


# ---- engines -------------------------------------------------------------

def tess_plain(img):
    d = pytesseract.image_to_data(img.convert("L"), config="--psm 3",
                                  output_type=pytesseract.Output.DICT)
    out = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        if t and float(d["conf"][i]) >= 0:
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            out.append((t, (x, y, x + w, y + h)))
    return out


def tess_gen(adaptive):
    def run(img):
        return [(w.text, w.box) for w in ocr.read_words(img, adaptive=adaptive)]
    return run


_v6 = None


def ppv6(scale):
    """PP-OCRv6 small det/rec through RapidOCR 3, with its own word boxes."""
    def run(img):
        global _v6
        if _v6 is None:
            from rapidocr import RapidOCR
            _v6 = RapidOCR(params={"Global.log_level": "error", "Global.return_word_box": True})
        a = np.asarray(img.convert("RGB"))
        if scale != 1:
            a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        r = _v6(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
        out = []
        for line in r.word_results or ():
            for text, _, quad in line:
                q = np.asarray(quad, float) / scale
                for w in text.split():
                    out.append((w, (*q.min(axis=0), *q.max(axis=0))))
        return out
    return run


def generator_reader(reader):
    """The generator's own readers (ocr.measured_words), boxes as measured ink."""
    def run(img):
        return [(w.text, w.ink) for w in ocr.measured_words(img, reader=reader)]
    return run


ENGINES = {"tess-plain": tess_plain, "tess2": tess_gen(False), "tess4": tess_gen(True),
           "ppv6": ppv6(1), "ppv6-2x": ppv6(2),
           "ppocr": generator_reader("ppocr"), "textreader": generator_reader("textreader")}
NEEDS_PP = ("ppv6", "ppv6-2x", "ppocr")


def available():
    skipped = set()
    if not ocr.pp_available():
        print("RapidOCR or onnxruntime is not installed; the PP-OCRv6 engines are skipped.")
        skipped.update(NEEDS_PP)
    if not ocr.tr_available():
        print("text-reader is not installed; its engine is skipped.")
        skipped.add("textreader")
    return [e for e in ENGINES if e not in skipped]


# ---- scoring -------------------------------------------------------------

def lines_of(gt):
    lines = []
    for g in sorted(gt, key=lambda g: (g["box"][1], g["box"][0])):
        h = g["box"][3] - g["box"][1]
        for ln in lines:
            if ln["block"] == g["block"] and abs(centre(ln["box"])[1] - centre(g["box"])[1]) < 0.5 * h:
                ln["words"].append(g)
                b = ln["box"]
                ln["box"] = (min(b[0], g["box"][0]), min(b[1], g["box"][1]),
                             max(b[2], g["box"][2]), max(b[3], g["box"][3]))
                break
        else:
            lines.append(dict(block=g["block"], box=tuple(g["box"]), words=[g]))
    return lines


def score(gt, found):
    gt = [g for g in gt if g["visible"] and ALNUM.search(g["text"])]
    found = [(t, b) for t, b in found if ALNUM.search(t)]
    exact = sum(any(t == g["text"] and same_place(g["box"], b) for t, b in found) for g in gt)
    lo = sum(any(loose(t) == loose(g["text"]) and same_place(g["box"], b) for t, b in found)
             for g in gt)
    prec = sum(any(loose(t) == loose(g["text"]) and same_place(g["box"], b) for g in gt)
               for t, b in found)
    edits = chars = 0
    for ln in lines_of(gt):
        x0, y0, x1, y1 = ln["box"]
        h = y1 - y0
        box = (x0 - 0.5 * h, y0 + 0.2 * h, x1 + 0.5 * h, y1 - 0.2 * h)
        truth = " ".join(g["text"] for g in sorted(ln["words"], key=lambda g: g["box"][0]))
        read = " ".join(t for t, b in sorted(found, key=lambda f: f[1][0]) if within(centre(b), box, 0))
        edits += edit(truth, read)
        chars += len(truth)
    return dict(words=len(gt), exact=exact, loose=lo, found=len(found), precise=prec,
                edits=edits, chars=chars)


# ---- synthetic pages -----------------------------------------------------

FONTS = ["Lato", "Inter", "DejaVu Sans", "Liberation Serif", "FreeSans", "Carlito",
         "Caladea", "Bitstream Charter", "JetBrains Mono", "Liberation Sans", "DejaVu Serif"]
VOCAB = """Dashboard Overview Courses Lessons Schedule Messages Settings Profile Reports
Students Teachers Calendar Assignments Progress Continue Learning Journey Upcoming
Recent Activity Announcements Resources Library Community Questions Answers Submit
Review Feedback Grades Attendance Module Lesson Chapter Session Weekly Monthly
Today Tomorrow Yesterday Pending Completed Overdue Draft Published Archived View All
Search Filter Export Download Upload Share Invite Members Groups Notifications Help
your the and for with from about into over next last new open close save cancel
start finish join leave edit delete update create manage track plan study read write
personal shared private public account billing invoice payment total balance due
Morning Evening Afternoon Welcome back Good great keep going nice work well done
Program Initiative Service Staff Operation Enrollment Participation Organization
Communications Insights Tasks Events Content Participants Excellence Foundations""".split()


def token(rng):
    r = rng.random()
    if r < 0.08:
        return rng.choice(["94%", "12", "3 of 12", "$1,250.00", "Jan 13", "11:00 AM",
                           "2h", "18", "4.8", "+3.2%", "2026-12-21", "#204"])
    w = rng.choice(VOCAB)
    if r < 0.12:
        return w.upper()
    if r < 0.4:
        return w.capitalize()
    return w.lower()


def phrase(rng, n):
    return " ".join(token(rng) for _ in range(n))


def synthetic(seed):
    rng = random.Random(seed)
    font = FONTS[seed % len(FONTS)]
    dark = seed % 3 == 2
    bg, fg = ("#14171f", "#e8ebf2") if dark else ("#f3f5f9", "#1d2330")
    card = "#1f2430" if dark else "#ffffff"
    muted = "#8b93a6" if dark else "#7b8394"
    accents = ["#3b6fe0", "#1f9d6b", "#d9822b", "#b03ac9", "#d64545"]
    parts = [f'<header style="position:absolute;left:0;top:0;width:1536px;height:64px;'
             f'background:{rng.choice(accents)};color:#fff;display:flex;align-items:center;'
             f'gap:28px;padding:0 32px;box-sizing:border-box;font-size:15px">'
             f'<b style="font-size:20px">{phrase(rng, 2)}</b>'
             + "".join(f"<span>{token(rng).capitalize()}</span>" for _ in range(6))
             + f'<span style="margin-left:auto;background:rgba(255,255,255,.18);padding:8px 16px;'
               f'border-radius:18px;color:rgba(255,255,255,.75)">{phrase(rng, 2)}...</span></header>']
    cols, rows = rng.choice([(3, 2), (4, 2), (4, 3)])
    W, H = (1536 - 64 - 24 * (cols - 1)) // cols, (864 - 100 - 24 * (rows - 1)) // rows
    for r in range(rows):
        for c in range(cols):
            x, y = 32 + c * (W + 24), 88 + r * (H + 24)
            tsize = rng.choice([16, 18, 20, 24, 28])
            bsize = rng.choice([11, 12, 13, 14, 15])
            acc = rng.choice(accents)
            body = "".join(f'<p style="margin:6px 0;font-size:{bsize}px;color:{muted if i else fg}">'
                           f'{phrase(rng, rng.randint(3, 7))}</p>' for i in range(rng.randint(1, 3)))
            ls = rng.choice(["0", "0", "0.02em", "-0.01em"])
            parts.append(
                f'<div style="position:absolute;left:{x}px;top:{y}px;width:{W}px;height:{H}px;'
                f'background:{card};border-radius:14px;padding:18px;box-sizing:border-box;'
                f'box-shadow:0 2px 8px rgba(0,0,0,.08);overflow:hidden">'
                f'<div style="font-size:{tsize}px;font-weight:{rng.choice([600, 700, 800])};'
                f'letter-spacing:{ls};color:{fg}">{phrase(rng, rng.randint(1, 3))}</div>{body}'
                f'<span style="display:inline-block;margin-top:8px;padding:6px 14px;border-radius:16px;'
                f'background:{acc};color:#fff;font-size:{bsize}px;font-weight:600">{phrase(rng, 2)}</span>'
                f'<span style="margin-left:10px;font-size:{bsize}px;color:{acc};font-weight:700">'
                f'{token(rng)}</span></div>')
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><style>'
            f'body{{margin:0;width:1536px;height:864px;overflow:hidden;background:{bg};'
            f'font-family:"{font}",sans-serif;color:{fg}}}</style></head><body>'
            + "".join(parts) + "</body></html>"), font


def main():
    out = sys.argv[1]
    args = sys.argv[2:]
    n_syn, engines = 0, None
    if "--synthetic" in args:
        i = args.index("--synthetic")
        n_syn = int(args[i + 1])
        del args[i:i + 2]
    if "--engines" in args:
        i = args.index("--engines")
        engines = args[i + 1].split(",")
        del args[i:i + 2]
    engines = engines or available()
    pages = [(Path(p).parent.name + "/" + Path(p).name, Path(p).read_text(encoding="utf-8"))
             for p in args]
    pages += [(f"synthetic-{s:02d} ({f})", h) for s in range(n_syn) for h, f in [synthetic(s)]]
    results = {}
    with Browser() as b:
        for name, html in pages:
            b.fresh()
            b.load(html)
            gt = b.page.evaluate(GT_JS)
            img = Image.fromarray(b.capture())
            row = {}
            for e in engines:
                t0 = time.time()
                found = ENGINES[e](img)
                s = score(gt, found)
                s["seconds"] = round(time.time() - t0, 2)
                row[e] = s
            results[name] = row
            print(name, " ".join(f"{e}: {r['exact'] / max(1, r['words']):.1%}/"
                                 f"{1 - r['edits'] / max(1, r['chars']):.1%}"
                                 for e, r in row.items()), flush=True)
    json.dump(results, open(out, "w"), indent=1)
    print("\n| engine | word recall (exact) | loose | precision | line CER | s/page |")
    print("|---|---|---|---|---|---|")
    for group, keep in (("all", lambda n: True), ("synthetic", lambda n: n.startswith("synthetic")),
                        ("pages", lambda n: not n.startswith("synthetic"))):
        names = [n for n in results if keep(n)]
        if not names:
            continue
        print(f"| **{group}** ({len(names)} pages) | | | | | |")
        for e in engines:
            rs = [results[n][e] for n in names]
            tot = {k: sum(r[k] for r in rs) for k in rs[0]}
            print(f"| {e} | {tot['exact'] / tot['words']:.1%} | {tot['loose'] / tot['words']:.1%} | "
                  f"{tot['precise'] / max(1, tot['found']):.1%} | {tot['edits'] / tot['chars']:.1%} | "
                  f"{tot['seconds'] / len(rs):.1f} |")


if __name__ == "__main__":
    main()
