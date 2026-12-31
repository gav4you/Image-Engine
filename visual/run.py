"""Render the complete immutable dashboard history. Run from repository root."""
import hashlib
import json
import platform
from io import BytesIO
from pathlib import Path
from shutil import which

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright

from history_check import order_trial
from components import SCAN

OUT = Path("visual-results")
SIZE = (1536, 864)
FULL = (0, 0, *SIZE)
REFS = {"Student": "21320(7).webp", "Teacher": "21325(7).webp"}
# Fixed, non-overlapping bands. No interpolation or rescaling of the reference.
BANDS = {
    "Student": {"header": (0, 0, 1536, 70), "nav": (0, 70, 246, 864),
                "hero": (246, 70, 1158, 269), "shortcuts": (246, 269, 1158, 405),
                "cards": (246, 405, 1158, 864), "rail": (1158, 70, 1536, 864)},
    "Teacher": {"header": (0, 0, 1536, 70), "nav": (0, 70, 253, 864),
                "hero": (253, 70, 1536, 227), "shortcuts": (253, 227, 1536, 355),
                "cards": (253, 355, 1536, 864)}
}
TITLES = {"Student": (270, 105, 785, 190), "Teacher": (275, 95, 905, 174)}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def history(role):
    if role == "Teacher":
        return [Path(f"html/DorShav_Teacher_Go_v{i:02}.html") for i in range(1, 6)]
    return [Path("html/DorShav_Student_Prototype.html"),
            Path("html/DorShav - Edition 11 - Student Prototype v0.2.html"),
            *[Path(f"html/DorShav_Student_v{i:02}.html") for i in range(3, 26)]]


def error(a, b):
    if a.size != b.size or a.mode != "RGB" or b.mode != "RGB":
        raise ValueError("Expected two equal-size RGB frames")
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3


def metrics(ref, frame, role):
    if ref.size != SIZE or frame.size != SIZE:
        raise ValueError("Incorrect frame dimensions")
    regions = dict(BANDS[role], title=TITLES[role], full=FULL)
    return {name: round(error(ref.crop(box), frame.crop(box)), 6)
            for name, box in regions.items()}


def capture(page, box=FULL):
    x, y, right, bottom = box
    data = page.screenshot(animations="disabled", caret="hide", scale="css",
                           clip=dict(x=x, y=y, width=right-x, height=bottom-y))
    return Image.open(BytesIO(data)).convert("RGB")


def ready(page):
    return page.evaluate("""async () => {
        await document.fonts.ready;
        const bad = [];
        await Promise.all(Array.from(document.images, async (img,i) => {
            try {await img.decode()} catch {bad.push(i)}
        }));
        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
        return {bad_images:bad, images:document.images.length,
                fonts:[...document.fonts].map(f=>[f.family,f.weight,f.status]),
                width:document.documentElement.scrollWidth,
                height:document.documentElement.scrollHeight,
                title:document.title};
    }""")


def new_page(browser, html):
    page = browser.new_page(viewport=dict(width=1536, height=864), device_scale_factor=1,
                            reduced_motion="reduce", locale="en-US", timezone_id="UTC",
                            service_workers="block")
    page.set_default_timeout(6000)
    page.route("**/*", lambda route: route.abort())
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)[:180]))
    page.set_content(html, wait_until="load")
    return page, errors


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    results, failures = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=which("google-chrome") or which("chromium"),
            args=["--disable-gpu", "--force-color-profile=srgb"])
        save("environment.json", dict(browser=browser.version, os=platform.platform(),
                                      viewport=SIZE, dpr=1, locale="en-US", timezone="UTC"))
        for role, name in REFS.items():
            path = Path("fixtures/source-of-truth") / name
            ref = Image.open(path).convert("RGB")
            sources = history(role)
            for version, source in enumerate(sources, 1):
                page, errors = new_page(browser, source.read_text(encoding="utf-8"))
                key = f"{role}-{version:02}"
                audit = ready(page)
                frame = capture(page)
                frame.save(OUT / (key + ".png"))
                scores = metrics(ref, frame, role)
                record = dict(id=key, file=str(source), sha256=digest(source),
                              reference=digest(path), rgb_mae=scores, errors=errors,
                              panels=page.evaluate(SCAN), **audit)
                results.append(record)
                print(key, scores["full"], "title", scores["title"], "bad images",
                      audit["bad_images"], "errors", errors, flush=True)
                if role == "Student" and 6 <= version <= 13:
                    trial = order_trial(browser, source, page, frame, ready, new_page, capture)
                    print(key, "view switch", trial, flush=True)
                    record["order_trial"] = trial
                    if len(errors) != 1 or "onclick" not in errors[0] or not trial["verified"]:
                        failures.append(key + " unexpected switch behavior")
                elif errors:
                    failures.append(key + " script error")
                if audit["bad_images"] or any(font[-1] == "error" for font in audit["fonts"]):
                    failures.append(key + " asset error")
                save("history.json", results)
                if source == sources[-1]:
                    from trial import experiment
                    from controls import inspect_controls
                    boxes = dict(title=TITLES[role], shortcuts=BANDS[role]["shortcuts"])
                    candidate, passed = experiment(browser, source, role, ref, frame, OUT,
                                                   new_page, ready, capture, metrics, boxes)
                    if not passed:
                        failures.append(key + " failed visual trial")
                    baseline = inspect_controls(page, role + "-original", OUT)
                    save(role + "-original-checks.json", baseline)
                    preview, bugs = new_page(browser, candidate)
                    audit = ready(preview)
                    checks = inspect_controls(preview, role, OUT)
                    save(role + "-checks.json", checks)
                    print(role, "original", baseline, "candidate", checks, flush=True)
                    preview.close()
                    if bugs or audit["bad_images"] or any(v is not True for v in checks.values()):
                        failures.append(key + " failed control checks")
                    elif passed:
                        (OUT / (role + "-preview.html")).write_text(candidate, encoding="utf-8")
                page.close()
        browser.close()
    from summary import summarize
    summarize(OUT, results)
    if failures:
        raise SystemExit(str(failures))


if __name__ == "__main__":
    main()
