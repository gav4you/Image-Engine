"""Learn from previous renders and refine scoped CSS with measured browser feedback."""
from pathlib import Path
from copy import deepcopy

from PIL import Image, ImageChops

from adaptive import RejectedCards, restore
from components import intact, offset
from run import error
from intelligence import FIELDS, Memory, RenderCache, diagnose, schedule

# Only editable geometry and typography. No replacement artwork or hidden content.
SELECTORS = {"heading": " > h2", "content": " > :not(h2)", "label": " b",
             "detail": " :is(p,small)"}
PROPERTIES = {"size": ("font-size", "px"), "spacing": ("letter-spacing", "px"),
              "weight": ("font-weight", ""), "x": ("left", "px"), "y": ("top", "px")}
MIN_GAIN = 0.02
MAX_PASSES = 10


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


def search(render_css, models, ref, initial, priors, trace, max_passes=MAX_PASSES, *, strategy="legacy", memory=None, baseline=None):
    """Probe independent cards in batches, then replay only winning rules."""
    targets = {n: ref.crop(m["box"]) for n, m in models.items()}
    best = score(initial, targets, models)
    state = {n: {} for n in models}
    trace["attempts"] = []
    trace["passes"] = []
    if strategy not in ("legacy", "guided"):
        raise ValueError("Unknown search strategy")
    memory = memory if memory is not None else Memory()
    trace["strategy"] = strategy
    trace["memory_before"] = deepcopy(memory.records)
    cache = RenderCache(render_css, 16 if strategy == "guided" else 0)
    diagnosis = diagnose(initial, ref, models) if strategy == "guided" else {}
    trace["diagnosis"] = diagnosis
    plans = {n: schedule(diagnosis[n], memory) if strategy == "guided" else FIELDS
             for n in models}
    trace["strategy_order"] = plans

    rejected = RejectedCards()

    def render(states):
        return cache(styles(models, states))

    def choose(proposals, stage):
        if strategy == "guided":
            proposals = {n: rejected.filter(n, state[n], choices, best[n], MIN_GAIN, stage)
                         for n, choices in proposals.items()}
        updates = {}
        def probe(candidates, depth=0):
            trial = {n: dict(s, **candidates[n][1]) if n in candidates else s
                     for n, s in state.items()}
            (frame, risks), cached = render(trial)
            scores = score(frame, targets, models)
            delta = ImageChops.difference(initial, frame)
            for model in models.values():
                delta.paste((0, 0, 0), model["box"])
            spill = delta.getbbox()
            retry = []
            for name, (label, patch) in candidates.items():
                value = scores[name]
                safe = intact(models[name], risks.get(name))
                better = value <= best[name]-MIN_GAIN
                reason = ("geometry" if not safe else "below threshold" if not better
                          else "spill" if spill else "outscored")
                if strategy == "guided" and safe and not spill and not better:
                    rejected.remember(name, state[name], patch, value)
                attempt = dict(card=name, stage=stage, proposal=label, patch=patch,
                               before=round(best[name], 6), after=round(value, 6), result=reason,
                               batch_size=len(candidates), depth=depth, cached=cached)
                if spill:
                    attempt["outside_bounds"] = spill
                trace["attempts"].append(attempt)
                if name in updates and value >= updates[name][0]:
                    continue
                if reason == "outscored":
                    updates[name] = value, trial[name], attempt
                elif reason == "spill" and len(candidates) > 1:
                    retry.append(name)
            # An out-of-bounds change disqualifies this render, not every card
            # in the batch. Re-test promising subsets, strictly decreasing size.
            if retry:
                stride = (len(retry)+1)//2 if len(retry) == len(candidates) else len(retry)
                for start in range(0, len(retry), stride):
                    probe({name: candidates[name] for name in retry[start:start+stride]}, depth+1)

        for index in range(max(map(len, proposals.values()), default=0)):
            probe({n: choices[index] for n, choices in proposals.items() if index < len(choices)})
        for name, (value, winner, attempt) in updates.items():
            best[name], state[name], attempt["result"] = value, winner, "selected"
        return len(updates)

    choose({n: list(from_donors(p)) for n, p in priors.items()}, "history")
    for group in ("heading", "content"):
        proposals = {}
        for name, model in models.items():
            if group not in model["parts"]:
                continue
            dx, dy = (diagnosis[name][group]["shift"] if strategy == "guided"
                      and group in diagnosis[name] else offset(initial, ref, model["parts"][group]))
            proposals[name] = [("image alignment", {group+".x": dx, group+".y": dy})] if dx or dy else []
        choose(proposals, "registration")

    trace["stop"] = "pass limit"
    for i in range(max_passes):
        # Coarse offsets first. Repeat unit steps until a complete pass stalls.
        scale = (4, 2, 1)[min(i, 2)]
        wins = 0
        for index in range(len(FIELDS)):
            proposals = {}
            for n, m in models.items():
                group, field = plans[n][index]
                step = scale if field in ("x", "y") else .25 if field == "spacing" else 1
                proposals[n] = list(options(m, state[n], group, field, step))
            wins += choose(proposals, i+1)
        trace["passes"].append(dict(number=i+1, scale=scale, selections=wins))
        print("optimizer pass", i+1, "selections", wins, flush=True)
        if scale == 1 and wins == 0:
            trace["stop"] = "no improving step"
            break
    trace["component_cache"] = dict(entries=len(rejected.scores), hits=rejected.hits)
    if strategy == "guided":
        restore(state, best, baseline, trace)
    # Deliberately bypass cache for independent replay.
    frame, current = render_css(styles(models, state))
    trace["render_counts"] = dict(actual=cache.misses+1, reused=cache.hits,
                                  total=cache.misses+cache.hits+1)
    trace["predicted"] = best
    trace["rules"] = state
    trace["replayed"] = score(frame, targets, models)
    if any(not intact(m, current.get(n)) or abs(trace["replayed"][n]-best[n]) > 1e-6
           for n, m in models.items()) or not within(initial, frame, [m["box"] for m in models.values()]):
        raise ValueError("Combined card replay differed from the independent selections")
    return styles(models, state), frame
