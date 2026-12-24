"""Conservative evidence-driven ranking. Diagnosis is a hypothesis, never a gate."""
from collections import OrderedDict
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from components import offset, fits

FIELDS = (
    ("content", "y"), ("content", "x"), ("heading", "y"), ("heading", "x"),
    ("heading", "size"), ("heading", "spacing"), ("label", "size"), ("detail", "size"),
)
SCHEMA = 1


def mae(a, b):
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3


def diagnose(source, reference, models, align=True):
    """Measure residuals at 1x/2x/4x and optionally a bounded shift hypothesis."""
    if source.mode != "RGB" or reference.mode != "RGB" or source.size != reference.size:
        raise ValueError("Expected two equal-size RGB frames")
    result = {}
    for name, model in models.items():
        groups = {}
        for group, box in model["parts"].items():
            if not fits(box, (0, 0, *source.size)):
                continue
            a, b = source.crop(box), reference.crop(box)
            errors = []
            for scale in (1, 2, 4):
                size = tuple(max(1, n // scale) for n in a.size)
                errors.append(round(mae(a.resize(size, Image.Resampling.BOX),
                                        b.resize(size, Image.Resampling.BOX)), 6))
            dx, dy = offset(source, reference, box) if align and group in ("heading", "content") else (0, 0)
            shifted = (box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy)
            gain = max(0., errors[0] - mae(a, reference.crop(shifted)))
            # Fine-scale residual suggests detail/edges, coarse residual suggests
            # tone or geometry; no claim of identifying CSS or missing assets.
            groups[group] = dict(mae=errors, shift=[dx, dy], shift_gain=round(gain, 6),
                                 fine_residual=round(max(0., errors[0]-errors[-1]), 6),
                                 classification=("alignment hypothesis" if gain >= 0.5
                                    else "fine-detail hypothesis" if errors[0]-errors[-1] >= 2
                                    else "coarse residual"))
        result[name] = groups
    return result


class Memory:
    """Aggregate outcomes by strategy, not page identity or raw CSS values."""
    def __init__(self, records=None):
        self.records = records or {}

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text())
        if raw.get("schema") != SCHEMA or not isinstance(raw.get("strategies"), dict):
            raise ValueError("Unsupported correction memory")
        records = raw["strategies"]
        allowed = {f"{g}.{f}" for g, f in FIELDS} | {"history", "registration"}
        if any(k not in allowed or not isinstance(v, dict) or
               set(v) != {"measured", "selected", "gain"} or
               type(v["measured"]) is not int or type(v["selected"]) is not int or
               not 0 <= v["selected"] <= v["measured"] or
               type(v["gain"]) not in (int, float) or not 0 <= v["gain"] <= 255*v["selected"]
               for k,v in records.items()):
            raise ValueError("Invalid correction memory")
        return cls(records)

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        temp = p.with_suffix(p.suffix + ".tmp")
        temp.write_text(json.dumps({"schema": SCHEMA, "strategies": self.records},
                                   indent=2, sort_keys=True)+"\n")
        temp.replace(p)

    def observe(self, attempts):
        for a in attempts:
            # Cached trials are not independent evidence.
            if a.get("cached"):
                continue
            stage = a["stage"]
            key = stage if stage in ("history", "registration") else a["proposal"].split()[0]
            if key not in {f"{g}.{f}" for g,f in FIELDS} | {"history", "registration"}:
                continue
            row = self.records.setdefault(key, dict(measured=0, selected=0, gain=0.))
            row["measured"] += 1
            if a["result"] == "selected":
                row["selected"] += 1
                row["gain"] += max(0., a["before"]-a["after"])

    def priority(self, key):
        row = self.records.get(key, {})
        # Shrink sparse observations, cap influence: all strategies still run.
        return min(2., (row.get("gain", 0.) + row.get("selected", 0)) /
                   (row.get("measured", 0) + 8))


def schedule(diagnosis, memory):
    """Rank each component's complete strategy set; never omit a strategy."""
    def rank(pair):
        group, field = pair
        evidence = diagnosis.get(group, {})
        if field in ("x", "y"):
            axis = 0 if field == "x" else 1
            signal = evidence.get("shift_gain", 0.) if evidence.get("shift", [0,0])[axis] else 0.
        else:
            signal = evidence.get("fine_residual", 0.)
        residual = evidence.get("mae", [0.])[0]
        return -(min(12., signal) + .05*residual + memory.priority(group+"."+field))
    return sorted(FIELDS, key=rank)


class RenderCache:
    """Bounded, exact-CSS cache, scoped to one fixed input/browser run."""
    def __init__(self, render, capacity=16):
        self.render = render
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def __call__(self, css):
        if self.capacity and css in self.entries:
            self.hits += 1
            self.entries.move_to_end(css)
            return self.entries[css], True
        self.misses += 1
        value = self.render(css)
        if self.capacity:
            self.entries[css] = value
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return value, False
