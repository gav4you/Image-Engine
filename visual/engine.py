"""Learn from previous renders and refine scoped CSS with measured browser feedback."""
from pathlib import Path

from PIL import Image, ImageChops

from components import SCAN, intact, offset
from run import capture, error

# Only editable geometry and typography. No replacement artwork or hidden content.
SELECTORS = {"heading": " > h2", "content": " > :not(h2)", "label": " b",
             "detail": " :is(p,small)"}
PROPERTIES = {"size": ("font-size", "px"), "spacing": ("letter-spacing", "px"),
              "weight": ("font-weight", ""), "x": ("left", "px"), "y": ("top", "px")}
MIN_GAIN = 0.02
MAX_PASSES = 6


def styles(models, states):
    blocks = []
    for name, changes in states.items():
        for group, suffix in SELECTORS.items():
            rules = []
            if any(changes.get(group + "." + axis) for axis in ("x", "y")):
                rules.append("position: relative !important")
            for field, (prop, unit) in PROPERTIES.items():
                key = group + "." + field
                if key in changes:
                    rules.append(f"{prop}: {changes[key]:g}{unit} !important")
            if rules:
                selector = models[name]["selector"] + suffix
                blocks.append(selector + " {\n  " + ";\n  ".join(rules) + ";\n}")
    return "\n".join(blocks) + "\n"


def within(a, b, boxes):
    diff = ImageChops.difference(a, b)
    for box in boxes:
        diff.paste((0, 0, 0), box)
    return diff.getbbox() is None


def compatible(a, b):
    x, y, right, bottom = a
    l, t, r, d = b
    overlap = max(0, min(right, r)-max(x, l))*max(0, min(bottom, d)-max(y, t))
    return overlap >= 0.60 * max((right-x)*(bottom-y), (r-l)*(d-t))


def history_priors(role, records, folder, models, ref, baseline):
    """Rank clean historical cards by error measured on today's fixed rectangles."""
    priors = {name: [] for name in models}
    for row in records:
        if (not row["id"].startswith(role+"-") or row["errors"] or row["bad_images"]
                or any(font[-1] == "error" for font in row["fonts"])):
            continue
        old = {p["name"]: p for p in row["panels"]}
        with Image.open(Path(folder) / (row["id"]+".png")) as image:
            frame = image.convert("RGB")
        for name, model in models.items():
            box = model["box"]
            donor = old.get(name)
            if donor is None or not compatible(box, donor["box"]):
                continue
            mae = error(ref.crop(box), frame.crop(box))
            if mae >= baseline[name] - MIN_GAIN:
                continue
            changes = {}
            for group in ("heading", "label", "detail"):
                current = model["styles"].get(group)
                old_style = donor["styles"].get(group)
                if not current or not old_style:
                    continue
                for field, limit in (("size", 3), ("spacing", 1), ("weight", 300)):
                    value = old_style[field]
                    if (value is not None and current[field] is not None
                            and 0 < abs(value-current[field]) <= limit
                            and (field != "size" or value >= 13)):
                        changes[group+"."+field] = value
            priors[name].append(dict(version=row["id"], mae=round(mae, 6), changes=changes))
    for values in priors.values():
        values.sort(key=lambda v: (v["mae"], v["version"]))
    return priors


def from_donors(donors):
    seen = []
    for donor in donors:
        values = donor["changes"]
        if not values or values in seen:
            continue
        seen.append(values)
        yield donor["version"], values
        if len(seen) == 3:
            break


def options(model, state, group, field, step):
    key = group+"."+field
    if field in ("x", "y"):
        if group not in model["parts"]:
            return
        base, low, high = 0, -10, 10
    else:
        if group not in model["styles"]:
            return
        base = model["styles"][group][field]
        if field == "size":
            low, high = max(13, base-3), base+3
        else:
            low, high = base-1, base+1
    for change in (-step, step):
        value = round(state.get(key, base)+change, 3)
        if low <= value <= high:
            yield f"{key} {change:+g}", {key: value}


def score(frame, targets, models):
    return {n: error(targets[n], frame.crop(m["box"])) for n, m in models.items()}


def search(page, models, ref, initial, priors, trace, max_passes=MAX_PASSES):
    """Probe independent cards in batches, then replay only winning rules."""
    sheet = page.add_style_tag(content="/* browser search */")
    targets = {n: ref.crop(m["box"]) for n, m in models.items()}
    best = score(initial, targets, models)
    state = {n: {} for n in models}
    trace["attempts"] = []
    trace["passes"] = []

    def render(states):
        sheet.evaluate("(sheet, value) => sheet.textContent = value", styles(models, states))
        page.evaluate("document.fonts.ready")
        risks = {m["name"]: m for m in page.evaluate(SCAN)}
        return capture(page), risks

    def choose(proposals, stage):
        updates = {}
        for index in range(max(map(len, proposals.values()), default=0)):
            candidates = {n: choices[index] for n, choices in proposals.items()
                          if index < len(choices)}
            trial = {n: dict(s, **candidates[n][1]) if n in candidates else s
                     for n, s in state.items()}
            frame, risks = render(trial)
            scores = score(frame, targets, models)
            inside = within(initial, frame, [m["box"] for m in models.values()])
            for name, (label, patch) in candidates.items():
                value = scores[name]
                reason = ("spill" if not inside else
                          "geometry" if not intact(models[name], risks.get(name)) else
                          "below threshold" if value > best[name]-MIN_GAIN else "outscored")
                attempt = dict(card=name, stage=stage, proposal=label, patch=patch,
                               before=round(best[name], 6), after=round(value, 6), result=reason)
                trace["attempts"].append(attempt)
                if reason == "outscored" and (name not in updates or value < updates[name][0]):
                    updates[name] = value, trial[name], attempt
        for name, (value, winner, attempt) in updates.items():
            best[name], state[name], attempt["result"] = value, winner, "selected"
        return len(updates)

    choose({n: list(from_donors(p)) for n, p in priors.items()}, "history")
    for group in ("heading", "content"):
        proposals = {}
        for name, model in models.items():
            if group not in model["parts"]:
                continue
            dx, dy = offset(initial, ref, model["parts"][group])
            proposals[name] = [("image alignment", {group+".x": dx, group+".y": dy})] if dx or dy else []
        choose(proposals, "registration")

    trace["stop"] = "pass limit"
    for i in range(max_passes):
        # Coarse offsets first. Repeat unit steps until a complete pass stalls.
        scale = (4, 2, 1)[min(i, 2)]
        wins = 0
        for group, field, step in (
            ("content", "y", scale), ("content", "x", scale),
            ("heading", "y", scale), ("heading", "x", scale),
            ("heading", "size", 1), ("heading", "spacing", 0.25),
            ("label", "size", 1), ("detail", "size", 1),
        ):
            wins += choose({n: list(options(m, state[n], group, field, step))
                            for n, m in models.items()}, i+1)
        trace["passes"].append(dict(number=i+1, scale=scale, selections=wins))
        print("optimizer pass", i+1, "selections", wins, flush=True)
        if scale == 1 and wins == 0:
            trace["stop"] = "no improving step"
            break
    frame, current = render(state)
    trace["predicted"] = best
    trace["rules"] = state
    trace["replayed"] = score(frame, targets, models)
    if any(not intact(m, current.get(n)) or abs(trace["replayed"][n]-best[n]) > 1e-6
           for n, m in models.items()) or not within(initial, frame, [m["box"] for m in models.values()]):
        raise ValueError("Combined card replay differed from the independent selections")
    return styles(models, state), frame
