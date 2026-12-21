"""Headless Chrome under the repository's capture contract.

The settings mirror visual/run.py so generated pages and the hand-made
prototypes are scored the same way: 1536x864 viewport, device scale factor 1,
en-US, UTC, reduced motion, service workers blocked, every network request
aborted, sRGB colour profile, GPU off. A capture waits for fonts, decoded
images and two animation frames.

One setting is added: text is always antialiased in greyscale. Chrome
otherwise follows the system's font configuration, and where that asks for
subpixel (LCD) antialiasing, as on the GitHub runner, text gets coloured
fringes. That changes the measured ink colours, which words pass
verification and so the generated page itself.
"""
from io import BytesIO
from shutil import which

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

SIZE = (1536, 864)
ARGS = ["--disable-gpu", "--force-color-profile=srgb", "--disable-lcd-text"]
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
    def __init__(self):
        self._playwright = sync_playwright().start()
        self.browser = self._playwright.chromium.launch(
            executable_path=which("google-chrome") or which("chromium"), args=ARGS)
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
            viewport=dict(width=SIZE[0], height=SIZE[1]), device_scale_factor=1,
            reduced_motion="reduce", locale="en-US", timezone_id="UTC",
            service_workers="block")
        self.page.set_default_timeout(60000)
        self.page.route("**/*", lambda route: route.abort())
        self.page.on("pageerror", lambda exc: self.errors.append(str(exc)[:180]))

    def load(self, html):
        self.page.set_content(html, wait_until="load")
        return self.page.evaluate(READY)

    def capture(self):
        png = self.page.screenshot(clip=dict(x=0, y=0, width=SIZE[0], height=SIZE[1]))
        return np.asarray(Image.open(BytesIO(png)).convert("RGB"))

    def render(self, html):
        self.load(html)
        return self.capture()

    def evaluate(self, script, arg=None):
        return self.page.evaluate(script, arg)

    def close(self):
        self.browser.close()
        self._playwright.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
