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
import hashlib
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
    for w in truth["words"]:                  # the page's dashes and quotes are read like this too
        w["text"] = scene.plain(w["text"])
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


def version():
    """Changes when the score or the answers could."""
    files = ("score.py", "letters.py", "scene.py", "pages.py", "pages.json")
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in files)).hexdigest()[:12]


TAKE_OUT = """(boxes) => {
  let n = 0;
  for (const i of document.querySelectorAll('img')) {
    const r = i.getBoundingClientRect(), b = [r.left, r.top, r.right, r.bottom];
    if (boxes.some(q => q.every((v, k) => Math.abs(v - b[k]) <= 0.6))) { i.remove(); n++; }
  }
  return n;
}"""


def judge(browser, html, truth, without=()):
    """The faults of one finished page against the right answers; `without` the images in these boxes."""
    browser.resize(truth["size"])
    browser.fresh()
    browser.load(html)
    if without:
        n = browser.evaluate(TAKE_OUT, [list(b) for b in without])
        if n < len(without):
            raise ValueError(f"only {n} of {len(without)} touch-ups are in the page")
    page = scene.read(browser)
    return score.compare(truth, page), page


def one(browser, name, truth, out, reader, again=False):
    """Builds one page and judges it; `again` judges the build that is there already."""
    out.mkdir(parents=True, exist_ok=True)
    stamp = dict(name=name, reader=reader, score=version(), warnings=truth.get("warnings", []))
    design = out / "design.png"
    if again and not (out / "report.json").exists():
        print(f"{name}: not built yet, nothing to judge again", flush=True)
        return None
    if again:
        old = np.asarray(Image.open(design).convert("RGB"))
        if not pages.same_picture(old, truth["frame"]):
            print(f"{name}: the design is another one now, build it again", flush=True)
            for f in ("faults.json", "faults.png"):
                (out / f).unlink(missing_ok=True)
            return None
    else:                                  # nothing of an older build may pass for this one's
        for f in ("faults.json", "faults.png", "crash.txt", "report.json", "index.html"):
            (out / f).unlink(missing_ok=True)
    Image.fromarray(truth["frame"]).save(design)
    try:
        if again:
            html = (out / "index.html").read_text(encoding="utf-8")
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            stamp["reader"] = report.get("reader", reader)       # the one it was built with
        else:
            html, report = build(design, out, name, holdout=True, browser=browser, log=lambda *_: None, reader=reader)
        result, page = judge(browser, html, truth)
        # Small images that the generator laid over what it had drawn wrong: how is the page without them?
        added = report.get("touch_up_boxes", [])
        bare = judge(browser, html, truth, added)[0] if added else result
        result.update(touch_ups=len(added), seen_without=sum(f["seen"] for f in bare["faults"]),
                      right_without={k: bare[k]["right"] for k in ("words", "boxes", "pictures") if k in bare})
    except Exception:                                        # noqa: BLE001
        (out / "crash.txt").write_text(traceback.format_exc())
        print(f"{name}: CRASHED, see {out / 'crash.txt'}", flush=True)
        result = dict(stamp, crashed=True, **{k: dict(right=0, all=len(truth[k])) for k in ("words", "boxes", "pictures")
                                              if truth.get(k + "_known", True)})
        (out / "faults.json").write_text(json.dumps(result), encoding="utf-8")
        return result
    (out / "crash.txt").unlink(missing_ok=True)
    drawing(truth, page, result["faults"]).save(out / "faults.png")
    result.update(stamp, mae=report["score"]["mae"])
    (out / "faults.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(line(result), flush=True)
    return result


def share(r, key):
    return f"{r[key]['right']}/{r[key]['all']}" if key in r else "–"


def line(r):
    return (f"{r['name']}: words {share(r, 'words')}, boxes {share(r, 'boxes')}, pictures {share(r, 'pictures')}, "
            f"blemishes {r['blemishes']}, faults {len(r['faults'])} ({sum(f['seen'] for f in r['faults'])} seen), mae {r['mae']}")


def summary(results, title, wanted, reader=None):
    t = score.total(results)
    crashed = [r["name"] for r in results if r.get("crashed")]
    lost = [n for n in wanted if n not in {r["name"] for r in results}]
    out = [f"# {title}", "", f"{t['pages']} pages, {t['clean']} without a fault, {t['faults']} faults, "
           f"{t['seen']} of which can be seen.", ""]
    if any(r.get("touch_ups") for r in results):
        out += [f"**Without the {sum(r.get('touch_ups', 0) for r in results)} touch-ups "
                f"{sum(r.get('seen_without', 0) for r in results)} faults can be seen.** Touch-ups are small images "
                "that the generator laid over places it had drawn wrong: they hide a mistake and don't mend it. "
                "Right without them: " + ", ".join(
                    f"{sum(r.get('right_without', {}).get(g, 0) for r in results)} of {t[g]['all']} {g}"
                    for g in ("words", "boxes", "pictures") if t[g]["all"]) + ".", ""]
    if crashed:
        out += [f"**{len(crashed)} crashed** and count as all wrong, but add no faults: {', '.join(crashed)}.", ""]
    if lost:
        out += [f"**NOT COMPLETE: {len(lost)} of {len(wanted)} pages have no result**: {', '.join(lost)}.", ""]
    old = [r["name"] for r in results if reader and ((r.get("reader"), r.get("score")) != (reader, version())
                                                      or not r.get("crashed") and "right_without" not in r)]
    if old:
        out += [f"**NOT ONE RUN: {len(old)} pages were judged with another reader or another score**: {', '.join(old)}. "
                "Judge them again with --rescore.", ""]
    out += [f"**{r['name']}: {w}.**\n" for r in results for w in r.get("warnings", [])]
    out += ["| | Right | Of | Share | Worst page |", "|---|---|---|---|---|"]
    for g in ("words", "boxes", "pictures"):
        if t[g]["all"]:
            out.append(f"| {g} | {t[g]['right']} | {t[g]['all']} | {t[g]['right'] / t[g]['all']:.1%} | {t[g]['worst']:.1%} |")
    out += ["", "| Fault | Count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in t["kinds"].items()]
    out += ["", "| Page | Words | Boxes | Pictures | Blemishes | Faults | Seen | Without touch-ups | Images | Page is image | Mean error |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: -len(r.get("faults", [0] * 9999))):
        out.append(f"| {r['name']} | crashed | | | | | | | | | |" if r.get("crashed") else
                   f"| {r['name']} | {share(r, 'words')} | {share(r, 'boxes')} | {share(r, 'pictures')} | "
                   f"{r['blemishes']} | {len(r['faults'])} | {sum(f['seen'] for f in r['faults'])} | {r.get('seen_without', '–')} | {r.get('images', '–')} | {r['image_share']:.0%} | {r['mae']} |")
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
    ap.add_argument("--reader", choices=ocr.READERS, default=ocr.READERS[0],
                    help="text reader (default %(default)s)")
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
    if args.final and not args.summary:
        git = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()  # noqa: E731
        if [f for f in git("status", "--porcelain").splitlines() if not f.endswith("FINAL-RUNS.md")]:
            ap.error("commit first: a final run has to say exactly what it tested")
        with (HERE / "FINAL-RUNS.md").open("a", encoding="utf-8") as f:
            f.write(f"| {datetime.date.today()} | {git('rev-parse', '--short', 'HEAD')} | {args.reader} | {args.final} (part {args.part}) |\n")
    results = []
    if args.summary:
        for name, *_ in jobs:
            f = out / name / "faults.json"
            if f.exists():
                results.append(json.loads(f.read_text(encoding="utf-8")))
    else:
        with Browser() as browser:
            for name, *where in jobs[k - 1::n]:
                if args.dorshav:
                    truth = labelled(name)
                elif args.labels:
                    truth = labelled(name, args.labels)
                else:
                    kept = pages.CACHE / group / name
                    truth = load(kept) if (kept / "truth.json").exists() else {}
                    if truth.get("made_by") != pages.reader_version():
                        found, missing = pages.design(browser, name, *where, final=bool(args.final))
                        for m in missing:
                            print(f"{name}: WARNING {m}", flush=True)
                        pages.save(found, kept, missing)
                        truth = load(kept)
                results.append(one(browser, name, truth, out / name, args.reader, args.rescore))
    results = [r for r in results if r]
    text = summary(results, f"{group.capitalize()} pages, read with {args.reader}", [j[0] for j in jobs], args.reader)
    if (n == 1 or args.summary) and not args.only:
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.md").write_text(text, encoding="utf-8")
    if args.summary or n == 1:
        print("\n" + text)


if __name__ == "__main__":
    main()
