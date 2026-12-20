"""Bounded search on the title only. Every style is temporary."""
import json
from PIL import ImageChops


def experiment(page, role, ref, initial, out, capture, metrics, error, box):
    selector = "body:not(.mobile) " + (".greeting" if role == "Student" else ".teacher-greeting") + " h1"
    heading = page.locator(selector)
    assert heading.count() == 1
    info = heading.evaluate("""el => {
        const s=getComputedStyle(el);
        return {size:parseFloat(s.fontSize),spacing:parseFloat(s.letterSpacing)||0,
                family:s.fontFamily,weight:s.fontWeight,rect:el.getBoundingClientRect().toJSON()};
    }""")
    style = page.add_style_tag(content="/* temporary title trial */")
    apply = lambda css: style.evaluate("(s, css)=>{s.textContent=css}", css)
    baseline = (initial, capture(page))
    target = ref.crop(box)
    best = error(target, initial.crop(box))
    tested = []
    chosen = ""
    params = dict(x=0, y=0, spacing=info["spacing"])
    for key, values in [("y", [-5,-3,-2,-1,1,2,3,5]), ("x", [-6,-4,-2,-1,1,2,4,6]),
                        ("spacing", [-1.2,-0.9,-0.6,-0.3,0,0.3,0.6])]:
        start = params.copy()
        for value in values:
            p = dict(start, **{key:value})
            css = (selector + " { translate: " + str(p["x"]) + "px " + str(p["y"]) +
                   "px; letter-spacing: " + str(p["spacing"]) + "px; }")
            apply(css)
            score = error(target, capture(page, box))
            tested.append(dict(css=css, title_mae=score))
            if score < best:
                best, params, chosen = score, p, css
    apply(chosen)
    trial = (capture(page), capture(page))
    style.evaluate("s=>s.remove()")
    restored = (capture(page), capture(page))
    frames = baseline + trial + restored
    scores = [metrics(ref, f, role) for f in frames]
    stable = all(ImageChops.difference(frames[i],frames[j]).getbbox() is None
                 for i,j in [(0,1),(2,3),(4,5),(0,4),(1,5)])
    delta = ImageChops.difference(initial,trial[0])
    bounds = delta.getbbox()
    delta.paste((0,0,0),box)
    protected = delta.getbbox() is None
    gain = min(scores[i]["title"] for i in (0,1,4,5)) - max(scores[i]["title"] for i in (2,3))
    passed = stable and protected and gain >= 0.25 and scores[2]["full"] < scores[0]["full"]
    report = dict(candidate=chosen, original=info, stable=stable, protected=protected,
                  changed_bounds=bounds, title_gain=gain, eligible=passed,
                  scores=scores, trials=tested)
    print(role, chosen, "stable",stable,"protected",protected,"gain",gain,"eligible",passed)
    (out / (role+"-experiment.json")).write_text(json.dumps(report,indent=2))
    for i, label in enumerate(("A1","A2","B1","B2","A3","A4")):
        frames[i].save(out / (role+"-"+label+".png"))
    if passed:
        (out / (role+"-candidate.css")).write_text(chosen+"\n")
    return chosen if passed else ""
