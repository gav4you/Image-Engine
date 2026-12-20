"""Recover editable card groups and their geometry from rendered HTML."""
from PIL import ImageChops, ImageStat

# Query direct headings, avoiding text inside links and action buttons.
SCAN = r"""() => {
  const rect = el => el.getBoundingClientRect();
  const path = el => {
    const parts = [];
    while (el && el !== document.body) {
      const n = Array.from(el.parentElement.children).indexOf(el) + 1;
      parts.unshift(el.localName + ':nth-child(' + n + ')');
      el = el.parentElement;
    }
    return 'body:not(.mobile) > ' + parts.join(' > ');
  };
  const models = [];
  for (const el of document.querySelectorAll('main .panel')) {
    const heading = el.querySelector(':scope > h2');
    if (!heading || !rect(el).width) continue;
    const name = Array.from(heading.childNodes).filter(n => n.nodeType === 3)
      .map(n => n.textContent).join(' ').trim().replace(/\s+/g,' ');
    if (!name) continue;
    const r = rect(el), parts = {}, styles = {};
    const children = Array.from(el.children).filter(c => rect(c).width);
    const groups = {heading:[heading], content:children.filter(c => c !== heading),
      label:Array.from(el.querySelectorAll('b')), detail:Array.from(el.querySelectorAll('small,p'))};
    for (const [key, group] of Object.entries(groups)) {
      if (!group.length) continue;
      const boxes = group.map(rect);
      parts[key] = [Math.floor(Math.min(...boxes.map(b => b.left))),
        Math.floor(Math.min(...boxes.map(b => b.top))),
        Math.ceil(Math.max(...boxes.map(b => b.right))),
        Math.ceil(Math.max(...boxes.map(b => b.bottom)))];
      const css = group.map(n => getComputedStyle(n));
      if (css.every(s => s.fontSize === css[0].fontSize)) {
        styles[key] = {size:parseFloat(css[0].fontSize),
          weight:parseFloat(css[0].fontWeight),spacing:parseFloat(css[0].letterSpacing)||0};
      }
    }
    // Keep room for every row, link and heading. Existing defects must not grow.
    const controls = Array.from(el.querySelectorAll('button,input,a[href]'));
    const misses = controls.filter(n => {
      const b = rect(n);
      const hit = document.elementFromPoint(b.x+b.width/2, b.y+b.height/2);
      return !b.width || !b.height || !hit || !n.contains(hit);
    }).length;
    const all = [...new Set([...children,...controls,...el.querySelectorAll('img,b,p,small')])];
    const excess = all.map(n => {
      const b = rect(n);
      return Math.ceil(Math.max(0,r.left-b.left,b.right-r.right,r.top-b.top,b.bottom-r.bottom,
        n.scrollWidth-n.clientWidth, n.scrollHeight-n.clientHeight));
    });
    const overlap = children.slice(1).map((c,i) => {
      const a = rect(children[i]), b = rect(c);
      return Math.ceil(Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)));
    });
    models.push({name, selector:path(el), styles, parts,
      box:[Math.floor(r.left),Math.floor(r.top),Math.ceil(r.right),Math.ceil(r.bottom)],
      controls:controls.length, risk:[misses, ...excess,...overlap]});
  }
  return models;
}"""


def fits(inner, outer):
    x, y, u, v = inner
    return outer[0] <= x < u <= outer[2] and outer[1] <= y < v <= outer[3]


def components(models, band):
    selected = [m for m in models if fits(m["box"], band)]
    result = {}
    for model in selected:
        x, y, right, bottom = model["box"]
        if model["name"] in result:
            raise ValueError("Ambiguous component title")
        for other in result.values():
            a, b, c, d = other["box"]
            if max(x, a) < min(right, c) and max(y, b) < min(bottom, d):
                raise ValueError("Overlapping optimization regions")
        result[model["name"]] = model
    if not result:
        raise ValueError("No editable components in band")
    return result


def intact(initial, current):
    return (current is not None and initial["box"] == current["box"]
            and initial["selector"] == current["selector"]
            and initial["controls"] == current["controls"]
            and len(initial["risk"]) == len(current["risk"])
            and all(b <= a for a, b in zip(initial["risk"], current["risk"])))


def offset(source, target, rect, limit=8):
    """Estimate a bounded two-dimensional shift from a coarse-to-fine RGB match."""
    left, top, right, bottom = rect
    if min(right-left, bottom-top) < 8:
        return 0, 0
    tile = source.crop(rect)

    def cost(dx, dy):
        box = (left+dx, top+dy, right+dx, bottom+dy)
        if not fits(box, (0, 0, *target.size)):
            return float("inf"), 0, dx, dy
        delta = ImageChops.difference(tile, target.crop(box))
        return sum(ImageStat.Stat(delta).sum), abs(dx)+abs(dy), dx, dy

    step = range(-limit, limit+1, 2)
    _, _, x, y = min(cost(dx, dy) for dx in step for dy in step)
    return min(cost(dx, dy) for dx in range(x-1, x+2) for dy in range(y-1, y+2)
               if abs(dx) <= limit and abs(dy) <= limit)[2:]
