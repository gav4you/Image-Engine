"""Build every reference design, score the hand-made prototypes, write a summary.

    python generator/run_all.py [--out visual-results/generator] [--reader textreader]

Student and Teacher are built as generated role pages. Rabbi and Staff are
held out: they are built only as engine test artifacts (labelled in the page)
to measure how the generator does on designs it was not tuned on.

The two archived prototypes (Student v25, Teacher Go v05) are scored with the
same evaluator so the table compares like with like. The run fails when a
generated page misses the regression limits below; the limits leave room for
browser and font differences between machines.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate  # noqa: E402
import ocr  # noqa: E402
from build import build  # noqa: E402
from render import Browser  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT / "fixtures" / "source-of-truth"
DESIGNS = [
    # name, reference, title, holdout
    ("student", "21320(7).webp", "DorShav Student (generated)", False),
    ("teacher", "21325(7).webp", "DorShav Teacher (generated)", False),
    ("rabbi", "21326(1).webp", "DorShav Rabbi", True),
    ("staff", "21327(1).webp", "DorShav Staff", True),
]
PROTOTYPES = [
    ("student-v25 (hand-made)", "html/DorShav_Student_v25.html", "21320(7).webp"),
    ("teacher-go-v05 (hand-made)", "html/DorShav_Teacher_Go_v05.html", "21325(7).webp"),
]
LIMITS = dict(mae=10.0, text_recall=0.75, raster_coverage=0.40)


def row(name, kind, scores, extra=""):
    def num(key, fmt):
        value = scores.get(key)
        return "–" if value is None else format(value, fmt)
    return (f"| {name} | {kind} | {scores['mae']:.3f} | {scores['raster_coverage']:.1%} | "
            f"{num('text_recall', '.1%')} | {num('text_matched_area', '.1%')} | "
            f"{num('text_offset_px', '.2f')} | {num('text_color_de', '.2f')} | "
            f"{scores['dom_text_chars']} | {extra} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "visual-results" / "generator"))
    ap.add_argument("--reader", choices=ocr.READERS, default=ocr.READERS[0],
                    help="text reader for the builds; scoring always reads with Tesseract")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    with Browser() as browser:
        for name, ref, title, holdout in DESIGNS:
            _, report = build(REFS / ref, out / name, title, holdout, browser, reader=args.reader)
            html = (out / name / "index.html").read_text(encoding="utf-8")
            source = np.asarray(Image.open(REFS / ref).convert("RGB"))
            scores, _ = evaluate.evaluate(html, source, ocr=True, browser=browser)
            kind = "engine test artifact (holdout)" if holdout else "generated"
            results.append(dict(name=name, kind=kind, reference=ref, scores=scores,
                                containers=report["containers"], rasters=report["rasters"],
                                lines=report["lines"], html_bytes=report["html_bytes"],
                                seconds=round(sum(report["seconds"].values()), 1)))
            if scores["mae"] > LIMITS["mae"]:
                failures.append(f"{name}: MAE {scores['mae']:.3f} > {LIMITS['mae']}")
            if scores["text_recall"] < LIMITS["text_recall"]:
                failures.append(f"{name}: text recall {scores['text_recall']:.3f} < {LIMITS['text_recall']}")
            if scores["raster_coverage"] > LIMITS["raster_coverage"]:
                failures.append(f"{name}: raster coverage {scores['raster_coverage']:.3f} > "
                                f"{LIMITS['raster_coverage']}")
        for name, page, ref in PROTOTYPES:
            html = (ROOT / page).read_text(encoding="utf-8")
            source = np.asarray(Image.open(REFS / ref).convert("RGB"))
            scores, frame = evaluate.evaluate(html, source, ocr=True, browser=browser)
            Image.fromarray(frame).save(out / f"{Path(page).stem}.png")
            results.append(dict(name=name, kind="prototype", reference=ref, page=page, scores=scores))
        version = browser.version

    environment = dict(browser=version, python=platform.python_version(),
                       platform=platform.platform(), viewport="1536x864@1x",
                       reader=args.reader, limits=LIMITS)
    (out / "summary.json").write_text(json.dumps(dict(environment=environment, results=results),
                                                 indent=2), encoding="utf-8")
    lines = ["| Page | Kind | MAE | Raster coverage | Text recall | Matched text area | "
             "Text offset (px) | Text colour ΔE00 | DOM text chars | Notes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        extra = (f"{r['containers']} containers, {r['rasters']} images, {r['lines']} text lines, "
                 f"{r['html_bytes'] // 1024} KB, {r['seconds']} s" if "containers" in r else r["page"])
        lines.append(row(r["name"], r["kind"], r["scores"], extra))
    table = "\n".join(lines)
    (out / "summary.md").write_text(f"Browser {version}, viewport 1536x864 at 1x, "
                                    f"reader {args.reader}.\n\n{table}\n",
                                    encoding="utf-8")
    print(table)
    if failures:
        print("\nRegression limits missed:\n  " + "\n  ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
