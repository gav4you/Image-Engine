"""Run after visual/run.py. Output only revalidated preview copies and CSS."""
import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from shutil import which

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

from intelligence import Memory
from components import SCAN, components, intact
from controls import inspect_cards, inspect_controls
from engine import styles, history_priors, score, search, within, MIN_GAIN, MAX_PASSES
from run import OUT, BANDS, REFS, capture, digest, metrics, new_page, ready


@contextmanager
def fresh(browser, html):
    page, issues = new_page(browser, html)
    try:
        audit = ready(page)
        yield page
        if issues or audit["bad_images"] or any(f[-1] == "error" for f in audit["fonts"]):
            raise ValueError(f"Page or asset failure {issues}")
    finally:
        page.close()


def inject(html, css):
    if html.count("</head>") != 1:
        raise ValueError("Expected a unique closing head tag")
    return html.replace("</head>", "<style>\n"+css+"</style>\n</head>")


def validate(a, b, originals, candidates, boxes, before, after):
    return {
        "originals_identical": all(ImageChops.difference(a, f).getbbox() is None
                                    for f in originals),
        "candidate_repeatable": all(ImageChops.difference(b, f).getbbox() is None
                                    for f in candidates),
        "protected_pixels": within(a, b, boxes),
        "full_improved": after["full"] < before["full"],
        "cards_improved": after["cards"] < before["cards"],
    }


def optimize(browser, role, rows, limit, trace, strategy="legacy", memory=None, fallback=False):
    path = OUT / f"{role}-preview.html"
    html = path.read_text(encoding="utf-8")
    trace.update(input_sha256=digest(path), role=role, browser=browser.version)
    target = Path("fixtures/source-of-truth") / REFS[role]
    trace["reference_sha256"] = digest(target)
    ref = Image.open(target).convert("RGB")
    with fresh(browser, html) as page:
        initial = capture(page)
        models = components(page.evaluate(SCAN), BANDS[role]["cards"])
        targets = {n: ref.crop(m["box"]) for n, m in models.items()}
        trace["models"] = models
        start = score(initial, targets, models)
        trace["start"] = start
        trace["priors"] = history_priors(role, rows, OUT, models, ref, start)
        print(role, "optimizer", list(models), flush=True)

    def render_css(rules):
        # Always load styles before first paint, including during exploration.
        with fresh(browser, inject(html, rules)) as trial:
            return capture(trial), {m["name"]: m for m in trial.evaluate(SCAN)}

    baseline = None
    if fallback:
        folder = OUT / "legacy"
        baseline = json.loads((folder / f"{role}-search.json").read_text())
        if (baseline.get("strategy") != "legacy" or not baseline.get("published")
                or not baseline.get("gates") or not all(baseline["gates"].values())
                or any(baseline[k] != trace[k] for k in
                       ("role", "browser", "input_sha256", "reference_sha256", "models", "start"))
                or inject(html, styles(models, baseline["rules"])) !=
                   (folder / f"{role}-auto.html").read_text(encoding="utf-8")):
            raise ValueError("Unverified or incompatible fallback")
    css, frame = search(render_css, models, ref, initial, trace["priors"], trace, limit,
                        strategy=strategy, memory=memory, baseline=baseline)
    revised = inject(html, css)
    candidates = []
    for _ in range(2):
        with fresh(browser, revised) as page:
            candidates.append(capture(page))
            current = components(page.evaluate(SCAN), BANDS[role]["cards"])
            if set(current) != set(models) or not all(intact(m, current[n]) for n,m in models.items()):
                raise ValueError("Card geometry or controls regressed on reload")
    with fresh(browser, html) as page:
        rollback = capture(page)
    baseline = Image.open(OUT / (role + "-B1.png")).convert("RGB")
    before, after = [metrics(ref, f, role) for f in (initial, frame)]
    end = score(frame, targets, models)
    gates = validate(initial, frame, [baseline, rollback], candidates,
                     [m["box"] for m in models.values()], before, after)
    gates["every_card_preserved"] = all(end[n] <= value for n, value in start.items())
    gates["meaningful_gain"] = any(end[n] <= value-MIN_GAIN for n, value in start.items())
    trace.update(before=before, after=after, end=end, gates=gates)
    with fresh(browser, revised) as page:
        checks = inspect_controls(page, role+"-auto", OUT)
    with fresh(browser, revised) as page:
        card_controls = inspect_cards(page, models)
    trace["card_controls"] = card_controls
    gates["card_controls"] = bool(card_controls) and all(card_controls.values())
    trace["controls"] = checks
    gates["controls"] = bool(checks) and all(v is True for v in checks.values())
    gates["mobile_pixels"] = all(
        ImageChops.difference(Image.open(OUT / f"{role}-mobile-{w}.png").convert("RGB"),
                              Image.open(OUT / f"{role}-auto-mobile-{w}.png").convert("RGB")
                              ).getbbox() is None for w in (320, 360, 390))
    print(role, "optimizer gates", gates, "MAE", before["full"], after["full"], flush=True)
    if not all(gates.values()):
        raise ValueError("Blocked export: " + str([k for k, v in gates.items() if not v]))
    frame.save(OUT / f"{role}-auto.png")
    (OUT / f"{role}-auto.css").write_text(css, encoding="utf-8")
    (OUT / f"{role}-auto.html").write_text(revised, encoding="utf-8")
    trace["published"] = True


def summary(reports):
    lines = ["## Automatic CSS refinement", "",
             "Each comparison starts at the previously verified CSS preview. Lower RGB error is better.",
             "", "| Dashboard | Preview | Automatic | Card band | Search stop |",
             "|---|---:|---:|---:|---|"]
    for r in reports:
        if not r["published"]:
            lines.append(f"| {r['role']} | — | — | — | No export |")
            continue
        a, b = r["before"], r["after"]
        lines.append(f"| {r['role']} | {a['full']:.4f} | {b['full']:.4f} | "
                     f"{a['cards']:.4f} → {b['cards']:.4f} | {r['stop']} |")
    lines += ["", "| Dashboard | Component | Preview | Automatic | Drop |",
              "|---|---|---:|---:|---:|"]
    for r in reports:
        if r["published"]:
            for name, start in r["start"].items():
                end = r["end"][name]
                lines.append(f"| {r['role']} | {name} | {start:.3f} | {end:.3f} | {start-end:.3f} |")
    for r in reports:
        if r["published"]:
            if r.get("fallback_cards"):
                lines += ["", "Restored from legacy: " + ", ".join(r["fallback_cards"])]
            selected = sum(t["result"] == "selected" for t in r["attempts"])
            lines += ["", f"{r['role']} search selected {selected} (before fallback) of {len(r['attempts'])} tested card "
                      f"changes over {len(r['passes'])} passes. All {len(r['controls'])} general "
                      f"checks and {len(r['card_controls'])} card actions passed."]
            counts = r.get("render_counts")
            if counts:
                lines += [f"Strategy: {r['strategy']}; {counts['actual']} actual search renders, "
                          f"{counts['reused']} cached evaluations (excluding final safety checks)."]
    body = "\n".join(lines) + "\n"
    (OUT / "automatic.md").write_text(body, encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as f:
            f.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=list(REFS))
    parser.add_argument("--passes", type=int, choices=range(1, 13), default=MAX_PASSES)
    parser.add_argument("--strategy", choices=("legacy", "guided"), default="legacy")
    parser.add_argument("--memory", type=Path, help="Optional persistent strategy memory JSON")
    parser.add_argument("--fallback", action="store_true",
                        help="Compare against the trusted legacy run in visual-results/legacy")
    args = parser.parse_args()
    if args.fallback and args.strategy != "guided":
        parser.error("--fallback requires guided search")
    if args.memory and args.strategy != "guided":
        parser.error("--memory requires --strategy guided")
    memory = Memory.load(args.memory) if args.memory else Memory()
    rows = json.loads((OUT / "history.json").read_text())
    reports = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=which("google-chrome") or which("chromium"),
            args=["--disable-gpu", "--force-color-profile=srgb"])
        for role in ([args.role] if args.role else REFS):
            trace = dict(role=role, published=False)
            reports.append(trace)
            for ext in ("css", "html", "png"):
                (OUT / f"{role}-auto.{ext}").unlink(missing_ok=True)
            try:
                optimize(browser, role, rows, args.passes, trace, args.strategy, memory, args.fallback)
                if args.strategy == "guided":
                    restored = set(trace.get("fallback_cards", []))
                    memory.observe([dict(a, result="superseded") if a["card"] in restored
                                    else a for a in trace["attempts"]])
                    trace["memory_after"] = memory.records.copy()
                    if args.memory:
                        memory.save(args.memory)
            except Exception as exc:
                import traceback
                trace["published"] = False
                trace["failure"] = str(exc)[:500]
                traceback.print_exc()
            finally:
                (OUT / f"{role}-search.json").write_text(json.dumps(trace, indent=2)+"\n")
        browser.close()
    summary(reports)
    if any(not r["published"] for r in reports):
        raise SystemExit("One or more automatic CSS trials did not pass")


if __name__ == "__main__":
    main()
