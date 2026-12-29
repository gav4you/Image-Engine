"""Headless Chrome under the repository's capture contract.

The settings mirror visual/run.py so generated pages and the hand-made
prototypes are scored the same way: 1536x864 viewport unless the design has
another size (`Browser.resize`), device scale factor 1,
en-US, UTC, reduced motion, service workers blocked, every network request
aborted, sRGB colour profile, GPU off. A capture waits for fonts, decoded
images and two animation frames.

One setting is added: text is drawn unhinted and antialiased in greyscale
on every machine. Chrome otherwise follows the system's font configuration.
The GitHub runner's (Ubuntu's defaults) asks for subpixel (LCD)
antialiasing and slight hinting, which gives text coloured fringes and
moves its edges. That changed the measured ink colours, which words OCR
reads and passes, and so the generated page itself. The browser therefore
gets a fontconfig file that takes the fonts from the system's configuration
and assigns the rendering, and `--disable-lcd-text` keeps LCD text off where
fontconfig is not used.
"""
import os
import tempfile
from io import BytesIO
from pathlib import Path
from shutil import which
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

SIZE = (1536, 864)   # width, height of the DorShav designs; the default viewport
ARGS = ["--disable-gpu", "--force-color-profile=srgb", "--disable-lcd-text"]
# Fonts from the system's configuration; rendering assigned after it.
FONT_CONFIG = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <include ignore_missing="yes">{base}</include>
  <match target="pattern">
    <edit name="antialias" mode="assign"><bool>true</bool></edit>
    <edit name="hinting" mode="assign"><bool>false</bool></edit>
    <edit name="hintstyle" mode="assign"><const>hintnone</const></edit>
    <edit name="autohint" mode="assign"><bool>false</bool></edit>
    <edit name="rgba" mode="assign"><const>none</const></edit>
    <edit name="lcdfilter" mode="assign"><const>lcdnone</const></edit>
  </match>
</fontconfig>
"""
SYSTEM_FONT_CONFIGS = ("/etc/fonts/fonts.conf", "/usr/local/etc/fonts/fonts.conf",
                       "/opt/homebrew/etc/fonts/fonts.conf")


def font_environment(folder):
    """Chrome's environment with a fontconfig file that pins text rendering.

    The file includes the configuration fontconfig would otherwise read (the
    one FONTCONFIG_FILE names, or the system's), so the same fonts are found.
    Without any such file, for example where Chrome does not use fontconfig,
    the environment is left as it is.
    """
    named = os.environ.get("FONTCONFIG_FILE")
    candidates = ([named] if named else []) + list(SYSTEM_FONT_CONFIGS)
    base = next((c for c in candidates if os.path.isabs(c) and os.path.isfile(c)), None)
    if base is None:
        return None
    path = Path(folder) / "fonts.conf"
    path.write_text(FONT_CONFIG.format(base=escape(base)), encoding="utf-8")
    return dict(os.environ, FONTCONFIG_FILE=str(path))


READY = """async () => {
    await document.fonts.ready;
    const bad = [];
    await Promise.all(Array.from(document.images, async (img, i) => {
        try { await img.decode() } catch { bad.push(i) }
    }));
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    return {bad_images: bad, images: document.images.length,
            fonts: [...document.fonts].map(f => [f.family, f.weight, f.status])};
}"""


class Browser:
    def __init__(self, size=SIZE):
        self.size = tuple(size)
        self._fonts = tempfile.TemporaryDirectory(prefix="generator-fonts-")
        self._playwright = sync_playwright().start()
        self.browser = self._playwright.chromium.launch(
            executable_path=which("google-chrome") or which("chromium"), args=ARGS,
            env=font_environment(self._fonts.name))
        self.version = self.browser.version
        self.errors = []
        self.page = None
        self.fresh()

    def fresh(self):
        """Start a new browser context: no fonts or caches from earlier pages.

        Pages that declare the same font family with different files (the
        prototypes do) otherwise render with whichever was loaded first.
        """
        if self.page is not None:
            self.page.context.close()
        self.page = self.browser.new_page(
            viewport=dict(width=self.size[0], height=self.size[1]), device_scale_factor=1,
            reduced_motion="reduce", locale="en-US", timezone_id="UTC",
            service_workers="block")
        self.page.set_default_timeout(60000)
        self.page.route("**/*", lambda route: route.abort())
        self.page.on("pageerror", lambda exc: self.errors.append(str(exc)[:180]))

    def resize(self, size):
        """Render and capture at `size` (width, height) from now on."""
        size = (int(size[0]), int(size[1]))
        if size != self.size:
            self.size = size
            self.page.set_viewport_size(dict(width=size[0], height=size[1]))

    def load(self, html):
        self.page.set_content(html, wait_until="load")
        return self.page.evaluate(READY)

    def capture(self):
        png = self.page.screenshot(clip=dict(x=0, y=0, width=self.size[0], height=self.size[1]))
        return np.asarray(Image.open(BytesIO(png)).convert("RGB"))

    def render(self, html):
        self.load(html)
        return self.capture()

    def evaluate(self, script, arg=None):
        return self.page.evaluate(script, arg)

    def close(self):
        self.browser.close()
        self._playwright.stop()
        self._fonts.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
