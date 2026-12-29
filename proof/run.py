"""Build pages from test designs and count the faults a person sees in them.

    python proof/run.py                       the practice pages
    python proof/run.py NAME ...              some of them
    python proof/run.py --dorshav             the four DorShav designs (hand-made answers)
    python proof/run.py --labels FOLDER       other designs with hand-made answers
    python proof/run.py --final "WHY"         the final test: see README.md first
    python proof/run.py --part 1/3            every third page, to share the work

For each page it writes index.html, design.png, render.png, faults.png (every fault
drawn on the design, left, and on the page, right) and faults.json. The totals are in
summary.md. The run doesn't fail on a bad score: it says where the engine stands.
"""
import argparse
import datetime
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "generator")]

import ocr  # noqa: E402
import pages  # noqa: E402
import scene  # noqa: E402
import score  # noqa: E402
from build import build  # noqa: E402
from render import Browser  # noqa: E402

COLOURS = dict(words="#e11d48", boxes="#2563eb", pictures="#c026d3", page="#ea580c")
DORSHAV = dict(student="21320(7).webp", teacher="21325(7).webp", rabbi="21326(1).webp", staff="21327(1).webp")


def load(folder):
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    truth["frame"] = np.asarray(Image.open(folder / "design.png").convert("RGB"))
    return truth


def labelled(name, folder=HERE / "labels"):
    """The scene of a design without code, from the answers written down by hand.

    "picture" in the file says where the design is, seen from the file.
    """
    truth = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    source = folder / truth["picture"] if "picture" in truth else HERE.parent / "fixtures" / "source-of-truth" / DORSHAV[name]
    truth["frame"] = np.asarray(Image.open(source).convert("RGB"))
    truth.setdefault("ignore", [])
    for kind in ("words", "boxes", "pictures"):
        truth[kind + "_known"] = kind in truth
        truth.setdefault(kind, [])
    return truth


def drawing(truth, page, faults):
    w, h = truth["size"]
    sheet = Image.new("RGB", (2 * w + 12, h), "white")
    for i, frame in enumerate((truth["frame"], page["frame"])):
        im = Image.fromarray(frame.copy())
        pen = ImageDraw.Draw(im)
        for f in faults:
            x0, y0, x1, y1 = f["box"]
            pen.rectangle([x0 - 2, y0 - 2, x1 + 1, y1 + 1], outline=COLOURS[f["group"]], width=2)
            pen.text((x0, y0 - 13), f["kind"], fill=COLOURS[f["group"]])
        sheet.paste(im, (i * (w + 12), 0))
    return sheet


def judge(browser, html, truth):
    """The faults of one finished page against the right answers."""
    browser.resize(truth["size"])
    browser.fresh()
    browser.load(html)
    page = scene.read(browser)
    return score.compare(truth, page), page


def one(browser, name, truth, out, reader, again=False):
    out.mkdir(parents=True, exist_ok=True)
    design = out / "design.png"
    Image.fromarray(truth["frame"]).save(design)
    try:
        if again:
            html = (out / "index.html").read_text(encoding="utf-8")
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        else:
            html, report = build(design, out, name, holdout=True, browser=browser, log=lambda *_: None, reader=reader)
    except Exception:                                        # noqa: BLE001
        (out / "crash.txt").write_text(traceback.format_exc())
        print(f"{name}: THE BUILD CRASHED, see {out / 'crash.txt'}", flush=True)
        return dict(name=name, crashed=True)
    result, page = judge(browser, html, truth)
    drawing(truth, page, result["faults"]).save(out / "faults.png")
    result.update(name=name, mae=report["score"]["mae"])
    (out / "faults.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(line(result), flush=True)
    return result


def share(r, key):
    return f"{r[key]['right']}/{r[key]['all']}" if key in r else "–"


def line(r):
    return (f"{r['name']}: words {share(r, 'words')}, boxes {share(r, 'boxes')}, pictures {share(r, 'pictures')}, "
            f"blemishes {r['blemishes']}, faults {len(r['faults'])} ({sum(f['seen'] for f in r['faults'])} seen), mae {r['mae']}")


def summary(results, title):
    done = [r for r in results if not r.get("crashed")]
    t = score.total(done)
    out = [f"# {title}", "", f"{t['pages']} pages, {t['clean']} without a fault, {t['faults']} faults, "
           f"{t['seen']} of which can be seen"
           + (f", **{len(results) - len(done)} crashed**" if len(done) < len(results) else "") + ".", "",
           "| | Right | Of | Share | Worst page |", "|---|---|---|---|---|"]
    for g in ("words", "boxes", "pictures"):
        if t[g]["all"]:
            out.append(f"| {g} | {t[g]['right']} | {t[g]['all']} | {t[g]['right'] / t[g]['all']:.1%} | {t[g]['worst']:.1%} |")
    out += ["", "| Fault | Count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in t["kinds"].items()]
    out += ["", "| Page | Words | Boxes | Pictures | Blemishes | Faults | Seen | Page is image | Mean error |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: -len(r.get("faults", [0] * 9999))):
        out.append(f"| {r['name']} | crashed | | | | | | | |" if r.get("crashed") else
                   f"| {r['name']} | {share(r, 'words')} | {share(r, 'boxes')} | {share(r, 'pictures')} | "
                   f"{r['blemishes']} | {len(r['faults'])} | {sum(f['seen'] for f in r['faults'])} | {r['image_share']:.0%} | {r['mae']} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("only", nargs="*")
    ap.add_argument("--dorshav", action="store_true")
    ap.add_argument("--labels", metavar="FOLDER", type=Path, help="a folder of NAME.json files made by hand")
    ap.add_argument("--final", metavar="WHY")
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--summary", action="store_true", help="only sum up the pages that are built already")
    ap.add_argument("--rescore", action="store_true", help="judge the pages that are built already again")
    ap.add_argument("--reader", choices=ocr.READERS, default="tesseract")
    ap.add_argument("--out")
    args = ap.parse_args()
    if sum(map(bool, (args.final, args.dorshav, args.labels))) > 1:
        ap.error("choose one of --final, --dorshav and --labels")
    group = "final" if args.final else "dorshav" if args.dorshav else args.labels.resolve().name if args.labels else "practice"
    out = Path(args.out) if args.out else pages.CACHE / f"{group}-{args.reader}"
    if args.final and args.only:
        ap.error("the final test runs on all its pages")
    if args.dorshav:
        jobs = [(n,) for n in DORSHAV]
    elif args.labels:
        jobs = [(f.stem,) for f in sorted(args.labels.glob("*.json"))]
    else:
        jobs = pages.listed(final=bool(args.final))
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only]
    k, n = map(int, args.part.split("/"))
    if args.final and k == 1 and not args.summary:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        with (HERE / "FINAL-RUNS.md").open("a", encoding="utf-8") as f:
            f.write(f"| {datetime.date.today()} | {commit} | {args.reader} | {args.final} |\n")
    results = []
    if args.summary:
        for name, *_ in jobs:
            f = out / name / "faults.json"
            if f.exists() or (out / name / "crash.txt").exists():
                results.append(json.loads(f.read_text(encoding="utf-8")) if f.exists() else dict(name=name, crashed=True))
    else:
        with Browser() as browser:
            for name, *where in jobs[k - 1::n]:
                if args.dorshav:
                    truth = labelled(name)
                elif args.labels:
                    truth = labelled(name, args.labels)
                else:
                    kept = pages.CACHE / group / name
                    if not (kept / "truth.json").exists():
                        pages.save(pages.capture(browser, *where)[0], kept)
                    truth = load(kept)
                results.append(one(browser, name, truth, out / name, args.reader, args.rescore))
    text = summary(results, f"{group.capitalize()} pages, read with {args.reader}")
    if n == 1:
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.md").write_text(text, encoding="utf-8")
    if args.summary or n == 1:
        print("\n" + text)


if __name__ == "__main__":
    main()
