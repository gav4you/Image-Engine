"""Generate a self-contained HTML page from a picture of a website.

    python generator/build.py DESIGN.webp --out DIR [--title TEXT] [--holdout]
                              [--reader textreader|ppocr|tesseract]
                              [--stock-fonts]

The page is as large as the picture, whatever its size.

Stages (see generator/README.md):
1. Read the text (text-reader, PP-OCRv6 or multi-pass Tesseract; ocr.py) and measure
   every word's glyphs from pixels.
2. Verify words by synthesis in the browser; icons misread as text are dropped.
3. Inpaint verified text away to get the plate (segment.py).
4. Flat plate regions become CSS containers with fills, radii, borders, shadows.
5. Render the containers; textured residue becomes raster images.
6. Fit live text (size, weight, spacing, position) analytically, then refine
   with whole-page renders, per line and then per word (textfit.py).
   Before that, learn how wide the design draws each character and set
   the page's font that wide (typeface.py).
7. Rebuild the design's lettering as the page's own font: every drawn
   character is averaged over its samples in the picture and traced into
   IESans in place of its outline (typeface.py; --stock-fonts skips this).
8. Write index.html, render.png, diff.png and report.json.

The reference image is only read. With --holdout the page is labelled as an
engine test artifact, not a role build.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import emit  # noqa: E402
import evaluate  # noqa: E402
import ocr  # noqa: E402
import rules  # noqa: E402
import segment  # noqa: E402
import textfit  # noqa: E402
import typeface  # noqa: E402
from render import Browser  # noqa: E402

HOLDOUT = ("Engine test artifact generated from a held-out reference image. "
           "Not a role build, not reviewed, not approved.")


def count(nodes):
    return sum(1 + count(c.children) for c in nodes)


def tree(nodes):
    return [dict(kind=c.kind, box=[int(v) for v in c.box], fill=c.fill.css(),
                 radius=segment.radius_css(c.radius), shadow=c.shadow.css() if c.shadow else None,
                 border=bool(c.border), children=tree(sorted(c.children, key=lambda k: -k.area)))
            for c in sorted(nodes, key=lambda k: -k.area)]


def build(path, out_dir=None, title=None, holdout=False, browser=None, log=print,
          reader=ocr.READERS[0], rebuild_fonts=True):
    t0 = time.time()
    timings = {}
    image = Image.open(path).convert("RGB")
    source = np.asarray(image)
    size = image.size
    own = browser is None
    browser = browser or Browser(size)
    browser.resize(size)
    try:
        words = ocr.measured_words(image, reader=reader)
        design = source
        # From here on `source` is the picture without the lines under or through words.
        source, words = rules.take_off(design, words, lambda picture: ocr.measured_words(picture, reader=reader))
        timings["ocr"] = time.time() - t0
        browser.load(textfit.font_page())
        metrics = textfit.Metrics(browser)
        words, dropped = textfit.verify_words(browser, metrics, source, words)
        if any(w.rule for w in dropped):
            source = rules.without(design, {id(w.rule): w.rule for w in words if w.rule}.values())
        lines = ocr.group_lines(words)
        glyphs = ocr.glyph_mask(words, source.shape)
        timings["verify"] = time.time() - t0 - sum(timings.values())

        sides = segment.sides_beside(source, glyphs)
        plate = segment.make_plate(source, glyphs, sides)
        roots, background, _ = segment.analyze_plate(plate, glyphs, sides)
        bg_css = background.css() if background else "#ffffff"
        timings["segment"] = time.time() - t0 - sum(timings.values())

        boxes_only = browser.render(emit.document(bg_css, roots, [], [], weights=[400], size=size))
        busy = segment.texture(plate)
        band = segment.edge_band(list(emit.walk(roots)), plate.shape)
        def wrong(render):
            return np.abs(plate.astype(np.int16) - render.astype(np.int16)).max(axis=2) > 12

        def owner(box):
            found = emit.inner(roots, box)
            return id(found) if found is not None else None

        covered = segment.cover(emit.walk(roots), plate.shape)
        raster_boxes = segment.raster_regions(plate, boxes_only, busy, band, owner=owner,
                                              covered=covered)
        whole = segment.photos(plate, roots, raster_boxes)
        if whole:
            roots, raster_boxes = segment.make_whole(roots, raster_boxes, whole, wrong(boxes_only))
            roots, background = segment.under_photo(roots, background, whole, size)
            bg_css = background.css() if background else "#ffffff"
            boxes_only = browser.render(emit.document(bg_css, roots, [], [], weights=[400], size=size))
        raster_boxes = segment.reach_edges(raster_boxes, list(emit.walk(roots)), plate.shape,
                                             wrong=wrong(boxes_only))
        before = count(roots)
        roots = segment.drop_inside_rasters(roots, raster_boxes)
        dropped_boxes = before - count(roots)
        patches = segment.patch_containers(plate, boxes_only, busy, band, roots, raster_boxes)
        if patches or dropped_boxes:
            everything = list(emit.walk(roots)) + patches
            for c in everything:
                c.children, c.parent = [], None
            roots = segment.nest(everything)
            # A patch can start a few pixels short of a picture (the edge band
            # it skips); without this the page colour shows through the gap.
            boxes_only = browser.render(emit.document(bg_css, roots, [], [], weights=[400], size=size))
            raster_boxes = segment.reach_edges(raster_boxes, list(emit.walk(roots)), plate.shape,
                                             wrong=wrong(boxes_only))
        grown = segment.grow_rasters(raster_boxes, list(emit.walk(roots)), plate, boxes_only, glyphs)
        if grown != list(raster_boxes):
            raster_boxes = segment.merge_boxes(grown, gap=0, owner=owner)
            roots = segment.drop_inside_rasters(roots, raster_boxes)
        def draw():
            return browser.render(emit.document(bg_css, roots, [], [], weights=[400], size=size))
        boxes_only, raster_boxes = segment.correct_edges(plate, roots, raster_boxes, draw)
        before = [c.box for c in emit.walk(roots)]
        taken = segment.take_in_photos(plate, roots, raster_boxes)
        if [c.box for c in emit.walk(roots)] != before:
            boxes_only, raster_boxes = segment.correct_edges(plate, roots, taken, draw)
        rasters = [emit.Raster(b, Image.fromarray(picture))
                   for b, picture in zip(raster_boxes, segment.lift_all(plate, raster_boxes, roots, boxes_only))]
        opaque = [r.image.mode == "RGB" or np.asarray(r.image)[..., 3].min() == 255 for r in rasters]
        roots, cards = segment.hold_photos(plate, roots, raster_boxes, whole, glyphs, opaque)
        for c in cards:                 # what lies on the photo stands in it
            photo = next(r for r in rasters if r.box == c.box)
            c.image = photo.data_uri()
            rasters.remove(photo)
        shown = browser.render(emit.document(bg_css, roots, rasters, [], weights=[400], size=size))
        extra = segment.touch_ups(plate, shown, roots, glyphs)
        extra = [emit.Raster(b, Image.fromarray(picture), holder=(c,), paint=segment.as_line(picture))
                 for b, c, picture in extra]
        rasters += extra
        timings["rasters"] = time.time() - t0 - sum(timings.values())

        browser.load(textfit.font_page())
        lines = textfit.split_sizes(browser, metrics, source, lines, plate)
        texts = textfit.fit_lines(browser, metrics, source, lines, plate=plate)
        widths, narrow, fitted = {}, [0] * len(texts), {}
        if rebuild_fonts:
            narrow = textfit.narrow_lines(texts, metrics)
            widths = typeface.learn_widths([t for t, k in zip(texts, narrow) if not k], metrics)
            fitted = typeface.fitted_fonts(textfit.WEIGHTS, widths, narrow)
        if fitted:
            browser.fresh()
            browser.load(textfit.font_page(fitted))
            metrics = textfit.Metrics(browser)
            texts = textfit.fit_lines(browser, metrics, source, lines, plate=plate, narrow=narrow)
        page_title = title or Path(path).stem
        if holdout:
            page_title = f"{page_title} (engine test artifact)"

        def make(ts):
            return emit.document(bg_css, roots, rasters, ts, title=page_title,
                                 weights=sorted({*textfit.WEIGHTS, *fitted}), fonts=fitted, size=size)

        texts, history = textfit.refine(browser, make, source, texts, metrics)
        timings["text"] = time.time() - t0 - sum(timings.values())
        texts, nudge_history, nudged = textfit.nudge_words(browser, make, source, texts)
        timings["words"] = time.time() - t0 - sum(timings.values())

        fonts, lettering = {}, {}
        if rebuild_fonts:
            fitted, typefaces = typeface.tell_apart(browser, make(texts), source, plate, texts, fitted)
            fonts, lettering = typeface.rebuild(browser, make(texts), source, plate, fitted, texts)
            lettering["narrow_lines"] = sum(map(bool, narrow))
            lettering["more_typefaces"] = typefaces
            lettering["widths"] = {c: round(v, 3) for c, v in widths.items()}
        ruled_words = rules.put_back(texts)
        weights = emit.used_weights(texts)
        timings["typeface"] = time.time() - t0 - sum(timings.values())
        html = emit.document(bg_css, roots, rasters, texts, title=page_title, weights=weights,
                             fonts={**fitted, **fonts}, size=size)
        html = rules.join(browser, html)
        if holdout:
            html = html.replace('<meta name="generator"',
                                f'<meta name="description" content="{HOLDOUT}">\n'
                                '<meta name="robots" content="noindex">\n<meta name="generator"', 1)
        scores, frame = evaluate.evaluate(html, design, browser=browser)
        boxes_mae = evaluate.mae(boxes_only, plate)
        timings["evaluate"] = time.time() - t0 - sum(timings.values())
        report = dict(
            source=str(path), title=page_title, holdout=holdout, reader=reader,
            score=scores, plate_vs_containers_mae=round(boxes_mae, 3),
            words=len(words), dropped_words=[(w.text, round(w.match, 3)) for w in dropped],
            lines=len(texts), containers=count(roots), patches=len(patches),
            photo_boxes_dropped=dropped_boxes, rasters=len(raster_boxes), touch_ups=len(extra),
            touch_up_lines=sum(r.paint is not None for r in extra),
            text_refine_history=[round(v, 3) for v in history],
            word_nudge_history=[round(v, 3) for v in nudge_history], nudged_words=nudged, ruled_words=ruled_words,
            typeface=lettering,
            weights={str(w): sum(t.weight == w for t in texts) for w in weights},
            html_bytes=len(html.encode()),
            raster_boxes=[[int(v) for v in b] for b in raster_boxes],
            touch_up_boxes=[list(r.box) for r in extra if r.paint is None],
            container_tree=tree(roots),
            seconds={k: round(v, 2) for k, v in timings.items()},
        )
        if out_dir:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "index.html").write_text(html, encoding="utf-8")
            Image.fromarray(frame).save(out / "render.png")
            Image.fromarray(plate).save(out / "plate.png")
            Image.fromarray(boxes_only).save(out / "containers.png")
            diff = np.abs(frame.astype(np.int16) - design.astype(np.int16)).max(axis=2)
            Image.fromarray(np.clip(diff * 3, 0, 255).astype(np.uint8)).save(out / "diff.png")
            (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"{Path(path).name}: mae {scores['mae']:.3f}, raster {scores['raster_coverage']:.1%}, "
            f"{len(texts)} lines, {count(roots)} containers, {len(raster_boxes)} rasters, {len(extra)} touch-ups, "
            f"{time.time() - t0:.1f}s")
        return html, report
    finally:
        if own:
            browser.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("design", nargs="+")
    ap.add_argument("--out", required=True, help="output directory (one subfolder per design)")
    ap.add_argument("--title")
    ap.add_argument("--holdout", action="store_true",
                    help="label output as an engine test artifact, not a role build")
    ap.add_argument("--reader", choices=ocr.READERS, default=ocr.READERS[0],
                    help="text reader (default %(default)s)")
    ap.add_argument("--stock-fonts", action="store_true",
                    help="keep IESans as it is instead of rebuilding the design's lettering")
    args = ap.parse_args()
    with Browser() as browser:
        for design in args.design:
            sub = Path(args.out) / Path(design).stem if len(args.design) > 1 else Path(args.out)
            build(design, sub, args.title, args.holdout, browser, reader=args.reader,
                  rebuild_fonts=not args.stock_fonts)


if __name__ == "__main__":
    main()
