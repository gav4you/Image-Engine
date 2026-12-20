"""Validate fixed CSS in independent page loads with an unmodified rollback."""
import json
from PIL import ImageChops
from controls import fix_search


def evaluate(frames, scores, boxes, paint_boxes=None):
    stable = all(ImageChops.difference(frames[i], frames[j]).getbbox() is None
                 for i, j in [(0, 1), (2, 3), (4, 5), (0, 4), (1, 5)])
    delta = ImageChops.difference(frames[0], frames[2])
    bounds = delta.getbbox()
    for box in (paint_boxes or boxes).values():
        delta.paste((0, 0, 0), box)
    outside = delta.getbbox()
    gains = {key: round(min(scores[i][key] for i in (0, 1, 4, 5))
                        - max(scores[i][key] for i in (2, 3)), 6)
             for key in [*boxes, "full"]}
    passed = (stable and outside is None and gains["full"] > 0
              and all(gains[key] >= 0.25 for key in boxes))
    return dict(stable=stable, changed_bounds=bounds, outside=outside, gains=gains,
                eligible=passed)


def experiment(browser, source, role, ref, initial, out, new_page, ready, capture, metrics, boxes):
    css = (source.parent.parent / "visual" / (role.lower() + ".css")).read_text()
    html = source.read_text(encoding="utf-8")
    if html.count("</head>") != 1:
        raise ValueError("Expected a single closing head tag")
    candidate = fix_search(html).replace("</head>", "<style>\n" + css + "</style>\n</head>")
    labels = ("A1", "A2", "B1", "B2", "A3", "A4")
    frames = [initial]
    issues = []
    for label in labels[1:]:
        page, errors = new_page(browser, candidate if label.startswith("B") else html)
        audit = ready(page)
        frames.append(capture(page))
        if errors or audit["bad_images"]:
            issues.append([label, errors, audit["bad_images"]])
        page.close()
    scores = [metrics(ref, frame, role) for frame in frames]
    # Title MAE always uses the original text rectangle. The Student shadow
    # reaches scanline 190. Verify attribution by suppressing both h1 paints
    # without changing layout and comparing everything outside shortcuts.
    paint_boxes = boxes.copy()
    if role == "Student":
        paint_boxes["title"] = (270, 105, 785, 191)
    report = evaluate(frames, scores, boxes, paint_boxes)
    suppressed = []
    for content in (html, candidate):
        hidden = content.replace("</head>", "<style>h1{visibility:hidden!important}</style></head>")
        page, errors = new_page(browser, hidden)
        audit = ready(page)
        suppressed.append(capture(page))
        if errors or audit["bad_images"]:
            issues.append(["hidden heading", errors, audit["bad_images"]])
        page.close()
    residual = ImageChops.difference(*suppressed)
    residual.paste((0, 0, 0), boxes["shortcuts"])
    report["residual_without_headings"] = residual.getbbox()
    report["paint_boxes"] = paint_boxes
    report["eligible"] &= residual.getbbox() is None
    report["eligible"] &= not issues
    print(role, report, "issues", issues, flush=True)
    report.update(candidate=css, scores=dict(zip(labels, scores)), issues=issues, targets=boxes)
    (out / (role + "-experiment.json")).write_text(json.dumps(report, indent=2))
    for label, frame in zip(labels, frames):
        frame.save(out / (role + "-" + label + ".png"))
    return candidate, report["eligible"]
