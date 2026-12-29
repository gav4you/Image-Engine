"""Score any page against its reference design.

    python generator/evaluate.py PAGE.html REFERENCE.webp [--ocr]

Metrics, all measured in the capture contract of render.py:
- mae: mean absolute RGB error, 0-255, over the design's frame (the same
  number visual/run.py reports);
- raster_coverage: share of the frame whose topmost painted layer is an image
  (<img>, <canvas>, <video> or a url() background), sampled every 4px. A page
  that flattens the design into a screenshot scores near 1.0; live DOM text and
  CSS boxes score 0;
- dom_text_chars: visible characters of live DOM text;
- text_recall (with --ocr): share of the reference's OCR words that OCR finds
  again, with the same spelling and an overlapping box, in the rendered page;
- with --ocr, word-level scores after Design2Code (Si et al. 2024, arXiv
  2403.03163), reimplemented: the reference's and the render's OCR words are
  paired one-to-one (Jonker-Volgenant on text similarity, ties going to the
  nearer word), then
  text_matched_area  matched words' ink area over all words' ink area, both
                     sides (their Block-Match; missing and extra words lower it)
  text_offset_px     mean centre offset of paired words, the larger of x and y
                     (their Position, in pixels)
  text_color_de      mean CIEDE2000 between paired words' ink colours (Color)
  text_similarity    mean text similarity of paired words (difflib's
                     SequenceMatcher ratio, as Design2Code uses).
"""
import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render import Browser  # noqa: E402

COVERAGE_JS = """(step) => {
    const style = document.createElement('style');
    style.textContent = '*{pointer-events:auto!important}';
    document.head.appendChild(style);
    const cache = new Map();
    const kind = el => {
        if (cache.has(el)) return cache.get(el);
        let k = null;
        const tag = el.tagName.toUpperCase();
        if (['IMG', 'CANVAS', 'VIDEO', 'PICTURE'].includes(tag)) k = 'raster';
        else if (tag === 'IMAGE') k = 'raster';
        else {
            const cs = getComputedStyle(el);
            if (cs.visibility === 'hidden' || cs.opacity === '0') k = null;
            else if (cs.backgroundImage.includes('url(')) k = 'raster';
            else if (cs.backgroundImage !== 'none') k = 'css';
            else if (!/rgba\\(0, 0, 0, 0\\)|transparent/.test(cs.backgroundColor)) k = 'css';
        }
        cache.set(el, k);
        return k;
    };
    let raster = 0, total = 0;
    for (let y = step / 2; y < innerHeight; y += step)
        for (let x = step / 2; x < innerWidth; x += step) {
            total++;
            for (const el of document.elementsFromPoint(x, y)) {
                const k = kind(el);
                if (k) { if (k === 'raster') raster++; break; }
            }
        }
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let chars = 0;
    while (walker.nextNode()) {
        const n = walker.currentNode, p = n.parentElement;
        if (!p || ['SCRIPT', 'STYLE'].includes(p.tagName)) continue;
        const cs = getComputedStyle(p);
        if (cs.display === 'none' || cs.visibility === 'hidden') continue;
        chars += n.textContent.replace(/\\s+/g, '').length;
    }
    style.remove();
    return {raster_coverage: raster / total, samples: total, dom_text_chars: chars};
}"""


def mae(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def page_stats(browser):
    return browser.evaluate(COVERAGE_JS, 4)


def text_recall(reference_words, found):
    from ocr import iou
    hit = 0
    for w in reference_words:
        if any(f.text == w.text and iou(f.ink, w.ink) >= 0.3 for f in found):
            hit += 1
    return hit / max(len(reference_words), 1)


def lab(rgb):
    """CIE L*a*b* (D65) of sRGB colours given as (..., 3) in 0-255."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    e = 6 / 29
    f = np.where(xyz > e ** 3, np.cbrt(xyz), xyz / (3 * e * e) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def ciede2000(lab1, lab2):
    """CIEDE2000 colour difference (Sharma, Wu and Dalal 2005)."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, float), -1, 0)
    cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cm ** 7 / (cm ** 7 + 25.0 ** 7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    grey = c1 * c2 == 0
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(grey, 0.0, dh)
    dl, dc = L2 - L1, c2 - c1
    dhh = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    lm, cpm, hs = (L1 + L2) / 2, (c1 + c2) / 2, h1 + h2
    hm = np.where(grey, hs, np.where(np.abs(h1 - h2) <= 180, hs / 2,
                                     np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    rc = 2 * np.sqrt(cpm ** 7 / (cpm ** 7 + 25.0 ** 7))
    rt = -np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2)))) * rc
    sl = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2)
    sc, sh = 1 + 0.045 * cpm, 1 + 0.015 * cpm * t
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dhh / sh) ** 2 + rt * (dc / sc) * (dhh / sh))


def text_similarity(a, b):
    """Order-aware similarity of two words, ignoring case (Design2Code's measure).

    difflib's ratio counts matching runs in order. A bag-of-letters measure
    was too loose: it rated "Progress" and "3of5courses" 0.53 alike, so they
    paired 137px apart and one false pair moved the mean offset by 0.75px.
    """
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()


UNPAIRED = 0.75   # assignment cost of leaving a word unpaired; any allowed pair costs < 2x this
FORBIDDEN = 1e6


def text_match(reference_words, found, width=1536, reach=0.1, least=0.5):
    """Design2Code-style scores over OCR words paired one-to-one.

    Words pair when their texts are at least `least` alike and their
    centres lie within `reach` of the page's `width`; the pairing maximises text
    similarity, with distance breaking ties among repeated words. Every word
    may also stay unpaired at cost UNPAIRED. Without that option the
    assignment must give every word a partner, and one word with no good
    partner pushes a chain of others onto far, wrong ones ("Support" with
    "participants," 152px away).
    """
    from scipy.optimize import linear_sum_assignment
    out = dict(text_matched_area=0.0, text_offset_px=None, text_color_de=None,
               text_similarity=None, text_pairs=0)
    if not reference_words or not found:
        return out
    limit = reach * width
    rc = np.array([((w.ink[0] + w.ink[2]) / 2, (w.ink[1] + w.ink[3]) / 2) for w in reference_words])
    fc = np.array([((w.ink[0] + w.ink[2]) / 2, (w.ink[1] + w.ink[3]) / 2) for w in found])
    dist = np.abs(rc[:, None, :] - fc[None, :, :]).max(axis=2)
    n, m = dist.shape
    cost = np.full((n + m, m + n), FORBIDDEN)
    sims = np.zeros(dist.shape)
    for i, j in zip(*np.nonzero(dist <= limit)):
        sims[i, j] = text_similarity(reference_words[i].text, found[j].text)
        if sims[i, j] >= least:
            cost[i, j] = (1 - sims[i, j]) + dist[i, j] / limit
    cost[np.arange(n), m + np.arange(n)] = UNPAIRED      # reference word i unpaired
    cost[n + np.arange(m), np.arange(m)] = UNPAIRED      # rendered word j unpaired
    cost[n:, m:] = 0.0
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(cost))
             if i < n and j < m and cost[i, j] < FORBIDDEN]
    if not pairs:
        return out

    def area(w):
        return (w.ink[2] - w.ink[0]) * (w.ink[3] - w.ink[1])

    total = sum(map(area, reference_words)) + sum(map(area, found))
    matched = sum(area(reference_words[i]) + area(found[j]) for i, j in pairs)
    colours = ciede2000(lab([reference_words[i].color for i, _ in pairs]),
                        lab([found[j].color for _, j in pairs]))
    out.update(text_matched_area=round(matched / total, 4),
               text_offset_px=round(float(np.mean([dist[i, j] for i, j in pairs])), 3),
               text_color_de=round(float(np.mean(colours)), 3),
               text_similarity=round(float(np.mean([sims[i, j] for i, j in pairs])), 4),
               text_pairs=len(pairs))
    return out


def evaluate(html, reference, ocr=False, browser=None):
    own = browser is None
    browser = browser or Browser()
    try:
        browser.resize((reference.shape[1], reference.shape[0]))
        if not own:
            browser.fresh()
        audit = browser.load(html)
        frame = browser.capture()
        stats = page_stats(browser)
        out = dict(mae=round(mae(frame, reference), 3), **stats,
                   bad_images=len(audit["bad_images"]), browser=browser.version,
                   viewport=f"{browser.size[0]}x{browser.size[1]}@1x")
        out["raster_coverage"] = round(out["raster_coverage"], 4)
        if ocr:
            from ocr import measured_words
            # The metric keeps the two-pass OCR it was defined with, so scores
            # stay comparable when the generator's own OCR changes.
            ref_words = measured_words(Image.fromarray(reference), adaptive=False)
            found = measured_words(Image.fromarray(frame), adaptive=False)
            out.update(text_recall=round(text_recall(ref_words, found), 4),
                       reference_words=len(ref_words), render_words=len(found),
                       **text_match(ref_words, found, browser.size[0]))
        return out, frame
    finally:
        if own:
            browser.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("page")
    ap.add_argument("reference")
    ap.add_argument("--ocr", action="store_true", help="also measure OCR text recall")
    args = ap.parse_args()
    html = Path(args.page).read_text(encoding="utf-8")
    ref = np.asarray(Image.open(args.reference).convert("RGB"))
    out, _ = evaluate(html, ref, args.ocr)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
