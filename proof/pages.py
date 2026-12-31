"""Test designs from open-source websites, made into pictures with known answers.

    python proof/pages.py                  capture the practice pages
    python proof/pages.py --list           name every page and its set

pages.json names the pages: templates under the MIT licence, taken from npm at a
fixed version and checked against its hash. Each page is opened in Chrome once.
Its screenshot is the design, and the page's own code gives the right answers
(scene.py). The engine sees only the screenshot.

The pages are split by template package, so no final page comes from the package of a
practice page. Two packages by the same makers can still look alike. Nobody looks at a final page, or builds it, before the final test:
that needs --final, and every final run is written down in FINAL-RUNS.md.
"""
import argparse
import base64
import hashlib
import io
import json
import mimetypes
import sys
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "generator")]

import scene  # noqa: E402
from render import Browser  # noqa: E402

CACHE = HERE.parent / "visual-results" / "proof"
# Style sheets, scripts and fonts that the templates load from elsewhere.
ALLOWED = ("cdn.jsdelivr.net", "cdnjs.cloudflare.com", "fonts.googleapis.com", "fonts.gstatic.com",
           "use.fontawesome.com", "unpkg.com", "dummyimage.com", "bulma.io", "placehold.it")
AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/140 Safari/537.36"


# mulberry32, a small random number generator
CHANCE = """(() => { let a = 1; Math.random = () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; })()"""
# Fonts and pictures are there, films stand at their start, and broken pictures are gone:
# they would show Chrome's sign for a broken image.
STILL = """async () => {
  const still = document.createElement('style');
  still.textContent = '*,*::before,*::after{transition:none!important;animation:none!important}';
  document.head.appendChild(still);
  await document.fonts.ready;
  await Promise.all([...document.images].map(i => i.decode().catch(() => {})));
  for (const i of [...document.images]) if (!i.naturalWidth) i.remove();
  for (const v of document.querySelectorAll('video')) { v.removeAttribute('autoplay'); v.pause(); v.currentTime = 0; }
}"""


def reader_version():
    """Changes when the answers could: they are then read again."""
    return hashlib.sha256((HERE / "scene.py").read_bytes() + (HERE / "pages.py").read_bytes()
                          + (HERE / "pages.json").read_bytes()).hexdigest()[:12]


def outline(found):
    """The picture as grey tiles of 32 pixels and a checksum of its words and their places."""
    frame = found["frame"]
    h, w = frame.shape[:2]
    grey = np.pad(frame.mean(axis=2), ((0, -h % 32), (0, -w % 32)), mode="edge")
    tiles = grey.reshape(grey.shape[0] // 32, 32, grey.shape[1] // 32, 32).mean(axis=(1, 3))
    words = json.dumps([[q["text"], *(round(v) for v in q["box"])] for q in found["words"]])
    return dict(size=[w, h], words=hashlib.sha256(words.encode()).hexdigest()[:16],
                tiles=base64.b64encode(np.round(tiles).astype(np.uint8).tobytes()).decode())


def same_design(a, b):
    """Chrome draws a few pixels a shade differently now and then; another word is too much."""
    if (a["size"], a["words"]) != (b["size"], b["words"]):
        return False
    x, y = (np.frombuffer(base64.b64decode(q["tiles"]), np.uint8).astype(int) for q in (a, b))
    return bool(np.abs(x - y).max() <= 1)


def same_picture(a, b):
    """As same_design, with both pictures at hand: hardly any pixel is clearly another one."""
    return a.shape == b.shape and int((np.abs(a.astype(int) - b).max(axis=2) > 24).sum()) <= 5


def manifest():
    return json.loads((HERE / "pages.json").read_text(encoding="utf-8"))


# Chart.js keeps the widths of labels that it measured before their font had arrived.
REDRAW = """() => {
  for (const chart of Object.values(window.Chart?.instances || {})) {
    for (const scale of Object.values(chart.scales || {})) {
      for (const k of ['_longestTextCache', 'longestTextCache']) if (scale[k]) scale[k] = {};
    }
    chart.update(Chart.animationService ? {duration: 0} : 'none');       // version 2, or later
  }
}"""


def known_designs():
    """{name: outline} of the practice designs that the published scores were made with."""
    file = HERE / "designs.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def listed(final=False):
    """(name, package, path, size) of the pages in one set."""
    data = manifest()
    out = []
    for package, p in data["packages"].items():
        if p["final"] != final:
            continue
        for path, size in p["pages"]:
            stem = Path(path).stem
            short = package.replace("startbootstrap-", "").replace("-templates", "")
            out.append((f"{short}-{stem}", package, path, tuple(size)))
    return out


def fetch(url):
    """A file from the web, kept in the cache."""
    path = CACHE / "web" / hashlib.sha256(url.encode()).hexdigest()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=30) as r:
            data, kind = r.read(), r.headers.get("Content-Type", "")
        path.with_suffix(".type").write_text(kind)
        path.write_bytes(data)
    return path.read_bytes(), path.with_suffix(".type").read_text()


def unpack(package):
    p = manifest()["packages"][package]
    folder = CACHE / "npm" / f"{package}-{p['version']}"
    if not folder.exists():
        url = f"https://registry.npmjs.org/{package}/-/{package.split('/')[-1]}-{p['version']}.tgz"
        raw, _ = fetch(url)
        kind, want = p["integrity"].split("-", 1)
        if base64.b64encode(hashlib.new(kind, raw).digest()).decode() != want:
            raise ValueError(f"{package} is not the file that pages.json names")
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            t.extractall(folder, filter="data")
    return folder


def capture(browser, package, path, size):
    """The scene of one page of a template, opened as if on its own website."""
    folder = unpack(package).resolve()
    missing, refused = [], set()

    def serve(route):
        url = urllib.parse.urlsplit(route.request.url)
        try:
            if url.hostname == "template.test":
                # Links from the website's root lead into the folder that it is published from.
                asked = urllib.parse.unquote(url.path).lstrip("/")
                for root in (folder, folder / "package" / "dist", folder / "package"):
                    file = (root / asked).resolve()
                    if folder in file.parents and file.is_file():
                        break
                else:
                    raise FileNotFoundError(url.path)
                kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                route.fulfill(body=file.read_bytes(), content_type=kind)
            elif url.hostname in ALLOWED:
                body, kind = fetch(route.request.url)
                route.fulfill(body=body, content_type=kind, headers={"Access-Control-Allow-Origin": "*"})
            else:
                refused.add(url.hostname)
                route.abort()
        except Exception as error:                           # noqa: BLE001
            missing.append(f"{route.request.url[:120]}: {error}")
            route.abort()

    browser.resize(size)
    browser.fresh()
    browser.page.unroute("**/*")
    browser.page.route("**/*", serve)
    # Time stands still but for run_for, and chance always falls the same way.
    browser.page.clock.install(time="2026-01-15T09:59:59Z")
    browser.page.clock.pause_at("2026-01-15T10:00:00Z")
    browser.page.add_init_script(CHANCE)
    browser.page.goto(f"https://template.test/{path}", wait_until="load")
    browser.page.wait_for_load_state("networkidle")          # parts that a script asks for later
    browser.page.wait_for_timeout(500)
    browser.page.clock.run_for(3000)                         # charts and menus settle
    browser.page.evaluate("scrollTo(0, 0)")
    browser.evaluate(STILL)
    browser.evaluate(REDRAW)
    browser.page.clock.run_for(2000)
    before = None
    for _ in range(20):                                      # until two looks in a row are the same
        browser.page.wait_for_timeout(300)
        frame = browser.capture()
        if before is not None and (frame == before).all():
            break
        before = frame
    else:
        missing.append("the page never stands still")
    out = scene.read(browser)
    if refused:
        print(f"{path}: left out what it asks of {', '.join(sorted(refused))}", flush=True)
    browser.fresh()
    return out, missing


def design(browser, name, *where, final=False):
    """capture(), again when it isn't the design that the published scores were made with."""
    want = None if final else known_designs().get(name)
    for _ in range(6):
        found, missing = capture(browser, *where)
        if want is None or same_design(want, outline(found)):
            break
    else:
        missing = missing + ["this design is not the one in designs.json: scores can't be compared"]
    return found, missing


def save(found, folder, missing=()):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(found["frame"]).save(folder / "design.png")
    truth = {k: v for k, v in found.items() if k != "frame"} | dict(made_by=reader_version(), warnings=list(missing))
    (folder / "truth.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("only", nargs="*", help="page names; all practice pages when left out")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=str(CACHE / "practice"))
    ap.add_argument("--write-designs", action="store_true", help="note these designs in designs.json as the right ones")
    args = ap.parse_args()
    if args.list:
        for final in (False, True):
            for name, *_, size in listed(final):
                print(f"{'final' if final else 'practice':9} {name}  {size[0]}x{size[1]}")
        return
    kept_designs = known_designs()
    with Browser() as browser:
        for name, package, path, size in listed():
            if args.only and name not in args.only:
                continue
            found, missing = (capture(browser, package, path, size) if args.write_designs
                              else design(browser, name, package, path, size))
            save(found, Path(args.out) / name, missing)
            if args.write_designs:
                kept_designs[name] = outline(found)
                (HERE / "designs.json").write_text("{\n" + ",\n".join(
                    f" {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(kept_designs.items())) + "\n}\n", encoding="utf-8")
            print(f"{name}: {len(found['words'])} words, {len(found['boxes'])} boxes, "
                  f"{len(found['pictures'])} pictures" + "".join(f"\n  WARNING {m}" for m in missing), flush=True)


if __name__ == "__main__":
    main()
