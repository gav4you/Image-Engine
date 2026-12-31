"""Compare legacy and guided search on the exact same archived preview bytes."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from run import OUT, REFS


def compare(legacy, guided):
    if not (legacy.get("published") and guided.get("published") and
            all(legacy["gates"].values()) and all(guided["gates"].values())):
        raise ValueError("Both strategies must pass their safety gates")
    for k in ("input_sha256", "reference_sha256", "browser"):
        if legacy[k] != guided[k]:
            raise ValueError("Incompatible benchmark: "+k)
    if set(legacy["end"]) != set(guided["end"]):
        raise ValueError("Incompatible component sets")
    a, b = legacy["after"]["full"], guided["after"]["full"]
    x, y = legacy["render_counts"]["actual"], guided["render_counts"]["actual"]
    if x <= 0 or y <= 0:
        raise ValueError("Invalid render count")
    cards = {n: guided["end"][n]-v for n,v in legacy["end"].items()}
    # Scores rounded to six decimal places in the archive; allow only rounding noise.
    promoted = b <= a+1e-6 and all(v<=1e-6 for v in cards.values()) and y <= x
    return dict(legacy_mae=a, guided_mae=b, mae_change=b-a,
                legacy_search_renders=x, guided_search_renders=y,
                render_reduction_percent=round(100*(x-y)/x,2),
                combined_search_renders=x+y,
                component_cache_hits=len(guided.get("component_cache", {}).get("hits", [])),
                fallback_cards=guided.get("fallback_cards", []),
                card_deltas=cards, promotion_eligible=promoted)


def main():
    baseline = OUT/"legacy"
    baseline.mkdir(exist_ok=False)
    subprocess.run([sys.executable, "visual/optimize.py", "--strategy", "legacy"], check=True)
    for role in REFS:
        for p in OUT.glob(role+"-auto*"):
            shutil.copy2(p, baseline/p.name)
        shutil.copy2(OUT/(role+"-search.json"), baseline/(role+"-search.json"))
    shutil.copy2(OUT/"automatic.md", baseline/"automatic.md")
    subprocess.run([sys.executable, "visual/optimize.py", "--strategy", "guided",
                    "--fallback", "--memory", str(OUT/"correction-memory.json")], check=True)
    report = {}
    for role in REFS:
        name = role+"-search.json"
        report[role] = compare(json.loads((baseline/name).read_text()),
                               json.loads((OUT/name).read_text()))
    (OUT/"benchmark.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    # Both outputs are experimental. Never replace prior accepted checkpoint
    # solely because guided passed the original-preview gates.
    if not all(r["promotion_eligible"] for r in report.values()):
        raise SystemExit("Guided did not dominate legacy on every role; keep legacy checkpoint")


if __name__ == "__main__":
    main()
