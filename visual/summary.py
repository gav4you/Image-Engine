"""Publish a human-readable companion to the exact JSON and PNG evidence."""
import json
import os
from pathlib import Path


def summarize(out, results):
    rows = ["## DorShav visual tests", "",
            "Mean absolute RGB channel difference on a 0–255 scale. Lower is closer.",
            "Scores compare each dashboard with its own 1536 × 864 source image.", "",
            "| Role | Full frame | Heading | Shortcut band | Visual trial | Candidate controls |",
            "|---|---:|---:|---:|---|---|"]
    for role in ("Student", "Teacher"):
        trial = json.loads((out / f"{role}-experiment.json").read_text())
        checks = json.loads((out / f"{role}-checks.json").read_text())
        scores = trial["scores"]
        comparisons = [f"{scores['A1'][k]:.3f} → {scores['B1'][k]:.3f}"
                       for k in ("full", "title", "shortcuts")]
        visual = "Pass" if trial["eligible"] else "Fail"
        passed = sum(v is True for v in checks.values())
        rows.append(f"| {role} | " + " | ".join(comparisons)
                    + f" | {visual} | {passed}/{len(checks)} |")
    rows += ["", "### Archived originals", "",
             "| File sequence | Full | Heading | Shortcuts | Script errors | Image errors |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in results:
        score = row["rgb_mae"]
        rows.append(f"| {row['id']} | {score['full']:.3f} | {score['title']:.3f} | "
                    f"{score['shortcuts']:.3f} | {len(row['errors'])} | {len(row['bad_images'])} |")
    trials = [r["order_trial"] for r in results if "order_trial" in r]
    fixes = sum(t["verified"] for t in trials)
    rows += ["", f"Moving the view switch ahead of the script restored mobile mode in {fixes}/{len(trials)} temporary copies.",
             "", "Historical defects are recorded. Current candidates must pass every check.",
             "See the visual-results artifact for raw frames, control results and passing previews."]
    body = "\n".join(rows) + "\n"
    (out / "results.md").write_text(body, encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as report:
            report.write(body)
