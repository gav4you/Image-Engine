"""Smoke checks for interactive prototypes. No external accounts or services."""
from playwright.sync_api import Error


def fix_search(html):
    """Keep Enter from activating the close button that receives dialog focus."""
    old = "if(e.key==='Enter'){show('Search results');"
    new = "if(e.key==='Enter'){e.preventDefault();show('Search results');"
    if html.count(old) != 1:
        raise ValueError("Expected one archived search handler")
    return html.replace(old, new, 1)


def close_dialog(page, *, keyboard):
    # Dialog visibility changes synchronously. The app also restores focus in
    # a subsequent close event, which must finish before the next interaction.
    drawer = page.locator("#drawer")
    drawer.evaluate("""dialog => {
        window.__closeObserved = false;
        dialog.addEventListener('close', () => { window.__closeObserved = true; }, {once:true});
    }""")
    if keyboard:
        page.keyboard.press("Escape")
    else:
        drawer.locator(".close").click()
    page.wait_for_function("window.__closeObserved === true")
    drawer.wait_for(state="hidden")


def inspect_controls(page, role, out):
    prefix = ".quick" if role.startswith("Student") else ".teacher-quick"
    checks = {}
    page.set_default_timeout(2500)
    try:
        buttons = page.locator(prefix+" button")
        checks["six_actions"] = buttons.count() == 6
        for i in range(buttons.count()):
            target = buttons.nth(i)
            name = target.get_attribute("data-page")
            target.click()
            page.locator("#drawer").wait_for(state="visible")
            checks[f"action_{i+1}"] = page.locator("#heading").inner_text() == name
            close_dialog(page, keyboard=False)
            checks[f"focus_{i+1}"] = target.evaluate("el=>document.activeElement===el")
        page.locator("#search").fill("Foundations")
        page.locator("#search").press("Enter")
        page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        visible = page.locator("#drawer").is_visible()
        matched = (page.locator("#heading").inner_text() == "Search results"
                   and page.locator("#content").inner_text() == "Foundations of Service")
        checks["search"] = visible and matched
        print(role, "search visible", visible, "exact content", matched, flush=True)
        if visible:
            close_dialog(page, keyboard=True)
        page.locator("#search").fill("")
        page.set_viewport_size(dict(width=390, height=844))
        page.locator("#view-switch").click()
        checks["mobile"] = page.locator("body.mobile").count() == 1
        for width in (390, 360, 320):
            page.set_viewport_size(dict(width=width, height=844))
            page.evaluate("document.fonts.ready")
            checks[f"fits_{width}"] = page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth")
            checks[f"switch_clear_{width}"] = page.evaluate("""() => {
                const sw = document.querySelector('#view-switch').getBoundingClientRect();
                const panels = [...document.querySelectorAll('main .panel')];
                return panels.length > 0 && panels.every(el =>
                    el.getBoundingClientRect().bottom <= sw.top);
            }""")
            print(role, "mobile width", width, "scroll width",
                  page.evaluate("document.documentElement.scrollWidth"))
            page.screenshot(path=str(out/f"{role}-mobile-{width}.png"), full_page=True)
        page.set_viewport_size(dict(width=390, height=844))
        page.locator("#mobile").click()
        checks["menu_open"] = (page.locator("aside").is_visible()
                               and page.locator("#mobile").get_attribute("aria-expanded") == "true")
        page.locator("aside [data-page=Home]").click()
        checks["menu_close"] = (not page.locator("aside").is_visible()
                                and page.locator("#mobile").get_attribute("aria-expanded") == "false")
        page.locator("#view-switch").click()
        page.set_viewport_size(dict(width=1536, height=864))
        checks["desktop_return"] = (page.locator("body.mobile").count() == 0
                                    and page.locator("aside").is_visible())
    except Error as exc:
        checks["interaction_error"] = str(exc)[:350]
    return checks


def inspect_cards(page, models):
    """Require every action in the reconstructed cards to work and return focus."""
    checks = {}
    page.set_default_timeout(3000)
    for name, model in models.items():
        card = page.locator(model["selector"])
        controls = card.locator("button, input, a[href]")
        if controls.count() != model["controls"]:
            raise ValueError(f"Unexpected control count in {name}")
        for i in range(controls.count()):
            node = controls.nth(i)
            key = f"{name} / {i+1}"
            if node.get_attribute("type") == "checkbox":
                was = node.is_checked()
                node.click()
                toggled = node.is_checked() != was
                node.click()
                checks[key] = toggled and node.is_checked() == was
            elif node.get_attribute("data-page"):
                expected = node.get_attribute("data-page")
                node.click()
                drawer = page.locator("#drawer")
                drawer.wait_for(state="visible")
                matches = page.locator("#heading").inner_text() == expected
                close_dialog(page, keyboard=True)
                checks[key] = matches and node.evaluate("el => document.activeElement === el")
            else:
                raise ValueError(f"No action check for {key}")
    return checks
