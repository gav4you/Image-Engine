"""Test designs from open-source websites, made into pictures with known answers.

    python proof/pages.py                  capture the practice pages
    python proof/pages.py --list           name every page and its set

pages.json names the pages: templates under the MIT licence, taken from npm at a
fixed version and checked against its hash. Each page is opened in Chrome once.
Its screenshot is the design, and the page's own code gives the right answers
(scene.py). The engine sees only the screenshot.

The pages are split by template, so a final page never shares its look with a
practice page. Nobody looks at a final page, or builds it, before the final test:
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

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "generator")]

import scene  # noqa: E402
from render import READY, Browser  # noqa: E402

CACHE = HERE.parent / "visual-results" / "proof"
# Style sheets, scripts and fonts that the templates load from elsewhere.
ALLOWED = ("cdn.jsdelivr.net", "cdnjs.cloudflare.com", "fonts.googleapis.com", "fonts.gstatic.com",
           "use.fontawesome.com", "unpkg.com", "dummyimage.com", "bulma.io", "placehold.it")
AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/140 Safari/537.36"


def manifest():
    return json.loads((HERE / "pages.json").read_text(encoding="utf-8"))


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
    missing = []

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
                route.abort()
                return
        except Exception as error:                           # noqa: BLE001
            missing.append(f"{route.request.url[:120]}: {error}")
            route.abort()

    browser.resize(size)
    browser.fresh()
    browser.page.unroute("**/*")
    browser.page.route("**/*", serve)
    browser.page.clock.install(time="2026-01-15T10:00:00Z")
    browser.page.goto(f"https://template.test/{path}", wait_until="load")
    browser.page.clock.run_for(3000)                         # charts and menus settle
    browser.page.evaluate("scrollTo(0, 0)")
    browser.page.wait_for_timeout(300)
    browser.evaluate(READY)
    # A picture that no longer exists would show Chrome's sign for a broken image.
    browser.page.evaluate("for (const i of document.images) if (!i.naturalWidth) i.remove()")
    out = scene.read(browser)
    browser.fresh()
    return out, missing


def save(found, folder):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(found["frame"]).save(folder / "design.png")
    truth = {k: v for k, v in found.items() if k != "frame"}
    (folder / "truth.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("only", nargs="*", help="page names; all practice pages when left out")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=str(CACHE / "practice"))
    args = ap.parse_args()
    if args.list:
        for final in (False, True):
            for name, *_, size in listed(final):
                print(f"{'final' if final else 'practice':9} {name}  {size[0]}x{size[1]}")
        return
    with Browser() as browser:
        for name, package, path, size in listed():
            if args.only and name not in args.only:
                continue
            found, missing = capture(browser, package, path, size)
            save(found, Path(args.out) / name)
            print(f"{name}: {len(found['words'])} words, {len(found['boxes'])} boxes, "
                  f"{len(found['pictures'])} pictures" + "".join(f"\n  missing {m}" for m in missing), flush=True)


if __name__ == "__main__":
    main()
