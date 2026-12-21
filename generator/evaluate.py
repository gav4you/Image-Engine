"""Score any page against its reference design.

    python generator/evaluate.py PAGE.html REFERENCE.webp [--ocr]

Metrics, all measured in the capture contract of render.py:
- mae: mean absolute RGB error, 0-255, over the 1536x864 frame (the same
  number visual/run.py reports);
- raster_coverage: share of the frame whose topmost painted layer is an image
  (<img>, <canvas>, <video> or a url() background), sampled every 4px. A page
  that flattens the design into a screenshot scores near 1.0; live DOM text and
  CSS boxes score 0;
- dom_text_chars: visible characters of live DOM text;
- text_recall (with --ocr): share of the reference's OCR words that OCR finds
  again, with the same spelling and an overlapping box, in the rendered page.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render import Browser, SIZE  # noqa: E402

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


def text_recall(reference_words, render):
    from ocr import iou, measured_words
    found = measured_words(Image.fromarray(render), adaptive=False)
    hit = 0
    for w in reference_words:
        if any(f.text == w.text and iou(f.ink, w.ink) >= 0.3 for f in found):
            hit += 1
    return hit / max(len(reference_words), 1), len(found)


def evaluate(html, reference, ocr=False, browser=None):
    own = browser is None
    browser = browser or Browser()
    try:
        if not own:
            browser.fresh()
        audit = browser.load(html)
        frame = browser.capture()
        stats = page_stats(browser)
        out = dict(mae=round(mae(frame, reference), 3), **stats,
                   bad_images=len(audit["bad_images"]), browser=browser.version,
                   viewport=f"{SIZE[0]}x{SIZE[1]}@1x")
        out["raster_coverage"] = round(out["raster_coverage"], 4)
        if ocr:
            from ocr import measured_words
            # The metric keeps the two-pass OCR it was defined with, so scores
            # stay comparable when the generator's own OCR changes.
            ref_words = measured_words(Image.fromarray(reference), adaptive=False)
            recall, n = text_recall(ref_words, frame)
            out.update(text_recall=round(recall, 4), reference_words=len(ref_words),
                       render_words=n)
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
