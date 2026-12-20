"""Check the eight archived Student view-switch failures without editing an input."""
from PIL import ImageChops

BUTTON = '<button class="view-switch" id="view-switch" type="button">Mobile view</button>'


def move_switch(html):
    if html.count(BUTTON) != 1 or html.count("<script>") != 1 or "</script>" + BUTTON not in html:
        raise ValueError("Expected one switch immediately following the archived script")
    return html.replace(BUTTON, "").replace("<script>", BUTTON + "<script>")


def order_trial(browser, source, original, frame, ready, new_page, capture):
    def toggle(page):
        before = page.locator("body.mobile").count()
        page.locator("#view-switch").click()
        after = page.locator("body.mobile").count()
        return [before, after]

    control = toggle(original)
    changed, errors = new_page(browser, move_switch(source.read_text(encoding="utf-8")))
    audit = ready(changed)
    bounds = ImageChops.difference(frame, capture(changed)).getbbox()
    moved = toggle(changed)
    changed.close()
    return dict(original=control, reordered=moved, errors=errors,
                changed_desktop_bounds=bounds, bad_images=audit["bad_images"],
                verified=(control == [0, 0] and moved == [0, 1]
                          and not errors and not audit["bad_images"]))
