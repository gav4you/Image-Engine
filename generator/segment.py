"""Split a text-free plate into CSS containers.

The plate is the design with its text inpainted away. Flat regions of the plate
become containers: boxes with a solid or linear-gradient fill, a corner radius,
an optional 1px border and an optional box shadow, all measured from pixels.
Whatever the containers cannot explain is left for the raster stage, which runs
after a browser render of the containers (see build.py).
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import ndtr


@dataclass
class Fill:
    kind: str                     # "solid" or "linear"
    color: tuple                  # mean colour, also the solid colour
    angle: float = 0.0            # CSS degrees, 0 = to top, 90 = to right
    stops: tuple = ()             # (start colour, end colour) for "linear"

    def css(self):
        if self.kind == "solid":
            return rgb(self.color)
        if len(self.stops) == 2 and not isinstance(self.stops[0][0], tuple):
            a, b = self.stops
            return f"linear-gradient({self.angle:.1f}deg, {rgb(a)}, {rgb(b)})"
        parts = ", ".join(f"{rgb(c)} {100 * t:.1f}%" for c, t in self.stops)
        return f"linear-gradient({self.angle:.1f}deg, {parts})"

    def colour_at(self, x, y, box):
        """The fill's colour at page point (x, y) for a box painted with it."""
        if self.kind == "solid":
            return np.array(self.color, float)
        x0, y0, x1, y1 = box
        th = math.radians(self.angle)
        length = abs((x1 - x0) * math.sin(th)) + abs((y1 - y0) * math.cos(th)) or 1.0
        t = ((x - (x0 + x1) / 2) * math.sin(th) - (y - (y0 + y1) / 2) * math.cos(th)) / length + 0.5
        if len(self.stops) == 2 and not isinstance(self.stops[0][0], tuple):
            a, b = (np.array(v, float) for v in self.stops)
            return a + (b - a) * float(np.clip(t, 0, 1))
        pos = [q for _, q in self.stops]
        return np.array([np.interp(t, pos, [c[k] for c, _ in self.stops]) for k in range(3)])


@dataclass
class Shadow:
    x: int
    y: int
    blur: int
    color: tuple
    alpha: float

    def css(self):
        r, g, b = self.color
        return f"{self.x}px {self.y}px {self.blur}px rgba({r},{g},{b},{self.alpha:.3f})"


@dataclass
class Container:
    box: tuple                    # outer border box (x0, y0, x1, y1), end exclusive
    fill: Fill
    radius: tuple = (0.0, 0.0, 0.0, 0.0)   # tl, tr, br, bl
    border: tuple = None          # (width, colour)
    shadow: Shadow = None
    kind: str = "box"             # "box" (rounded, shadowed) or "region" (layout strip)
    label: int = 0                # component label in the segmentation
    children: list = field(default_factory=list)
    parent: object = None

    @property
    def area(self):
        x0, y0, x1, y1 = self.box
        return (x1 - x0) * (y1 - y0)


def rgb(c):
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, round(v)))) for v in c)


def make_plate(source, glyph_mask, radius=3):
    """Remove text by inpainting the (slightly dilated) glyph mask."""
    mask = cv2.dilate(glyph_mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    return cv2.inpaint(np.ascontiguousarray(source), mask, radius, cv2.INPAINT_TELEA)


def edge_map(plate, step=3, span=5):
    """Mark colour steps between neighbours and across two-pixel spans.

    Soft shadows change by 1-3 levels per pixel and stay open; card borders and
    anti-aliased edges, even when WebP chroma subsampling smears them over two
    pixels, close. A final 3x3 dilation seals one-pixel gaps in borders.
    """
    f = plate.astype(np.int16)
    h, w = f.shape[:2]
    edge = np.zeros((h, w), bool)
    dx = np.abs(f[:, 1:] - f[:, :-1]).max(axis=2) > step
    dy = np.abs(f[1:] - f[:-1]).max(axis=2) > step
    edge[:, 1:] |= dx
    edge[:, :-1] |= dx
    edge[1:] |= dy
    edge[:-1] |= dy
    sx = np.abs(f[:, 2:] - f[:, :-2]).max(axis=2) > span
    sy = np.abs(f[2:] - f[:-2]).max(axis=2) > span
    edge[:, 1:-1] |= sx
    edge[1:-1] |= sy
    return cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def plane_fit(ys, xs, values):
    """Least-squares colour plane c = a + b*x + c*y per channel."""
    n = len(xs)
    if n > 40000:
        pick = np.random.default_rng(0).choice(n, 40000, replace=False)
        ys, xs, values = ys[pick], xs[pick], values[pick]
    xm, ym = xs.mean(), ys.mean()
    A = np.stack([np.ones(len(xs)), xs - xm, ys - ym], axis=1)
    values = values.astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, values, rcond=None)
    err = np.abs(values - A @ coef).max(axis=1)
    keep = err <= np.percentile(err, 85)
    if keep.sum() >= 3:
        coef, *_ = np.linalg.lstsq(A[keep], values[keep], rcond=None)
        err = np.abs(values - A @ coef).max(axis=1)
    # 85th percentile error: shadows and leftovers may cover the rest.
    return coef, (xm, ym), float(np.percentile(err, 85))


def split_component(plate, lab, index, sl, next_label):
    """Split a component whose colours form two clusters (a leak)."""
    sub = lab[sl] == index
    px = plate[sl][sub].astype(np.float32)
    if len(px) < 200:
        return [], next_label
    sample = px if len(px) <= 20000 else px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    # k-means++ seeds from OpenCV's process-wide generator: without a reset the
    # same page split differently depending on the pages built before it in
    # the process. The seed still matters: some components have two
    # near-equal cuts, and ten attempts do not always find the same one.
    cv2.setRNGSeed(0)
    _, _, centres = cv2.kmeans(sample, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    if np.abs(centres[0] - centres[1]).max() <= 6:
        return [], next_label
    dist = ((px[:, None, :] - centres[None]) ** 2).sum(axis=2)
    cluster = np.zeros(sub.shape, np.int8)
    cluster[sub] = dist.argmin(axis=1) + 1
    created = []
    region = lab[sl]
    region[sub] = 0
    for k in (1, 2):
        parts, n = ndi.label(cluster == k)
        for p in range(1, n + 1):
            region[parts == p] = next_label
            created.append(next_label)
            next_label += 1
    return created, next_label


def components(plate, min_area=300):
    edge = edge_map(plate)
    lab, n = ndi.label(~edge)
    next_label = n + 1
    # Split leaking components once: colour clusters that a plane cannot explain.
    for index, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(lab[sl] == index)
        if len(xs) < min_area * 4:
            continue
        values = plate[sl][ys, xs]
        _, _, resid = plane_fit(ys.astype(float), xs.astype(float), values)
        if resid > 4:
            _, next_label = split_component(plate, lab, index, sl, next_label)
    return lab


def fit_fill(plate, ys, xs, box):
    values = plate[ys, xs].astype(np.float64)
    coef, (xm, ym), resid = plane_fit(ys.astype(float), xs.astype(float), values)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    G = coef[1:3].T                      # 3 channels x (d/dx, d/dy)
    span = np.abs(G[:, 0]) * w + np.abs(G[:, 1]) * h
    mean = tuple(float(v) for v in values.mean(axis=0))
    if span.max() < 4:
        return Fill("solid", mean), resid
    _, _, vt = np.linalg.svd(G)
    d = vt[0]
    if (G @ d).sum() < 0:
        d = -d
    theta = math.atan2(d[0], -d[1])
    length = abs(w * math.sin(theta)) + abs(h * math.cos(theta))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    centre = coef[0] + coef[1] * (cx - xm) + coef[2] * (cy - ym)
    rate = G @ d
    start = tuple(float(v) for v in np.clip(centre - rate * length / 2, 0, 255))
    end = tuple(float(v) for v in np.clip(centre + rate * length / 2, 0, 255))
    return Fill("linear", mean, math.degrees(theta) % 360, (start, end)), resid


def _simplify(pos, cols, tol, max_stops):
    """Douglas-Peucker on a colour profile: indices of the stops to keep."""
    keep = [0, len(pos) - 1]
    while len(keep) < max_stops:
        keep.sort()
        worst, at = tol, None
        for a, b in zip(keep, keep[1:]):
            if b - a < 2:
                continue
            t = (pos[a + 1:b] - pos[a]) / (pos[b] - pos[a])
            line = cols[a] + t[:, None] * (cols[b] - cols[a])
            err = np.abs(cols[a + 1:b] - line).max(axis=1)
            i = int(err.argmax())
            if err[i] > worst:
                worst, at = err[i], a + 1 + i
        if at is None:
            break
        keep.append(at)
    return sorted(keep)


def profile_fill(plate, ys, xs, box, angles, bins=48, tol=2.0, max_stops=8):
    """Multi-stop linear gradient from the median colour profile along an axis.

    Returns (Fill, error) for the angle whose piecewise-linear profile leaves
    the smallest 85th-percentile error, or (None, inf).
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    n = len(xs)
    if n > 40000:
        pick = np.random.default_rng(0).choice(n, 40000, replace=False)
        ys, xs = ys[pick], xs[pick]
    values = plate[ys, xs].astype(np.float64)
    best = (None, float("inf"))
    for deg in angles:
        th = math.radians(deg)
        length = abs(w * math.sin(th)) + abs(h * math.cos(th))
        if length < 8:
            continue
        t = ((xs + 0.5 - cx) * math.sin(th) - (ys + 0.5 - cy) * math.cos(th)) / length + 0.5
        idx = np.clip((t * bins).astype(int), 0, bins - 1)
        order = np.argsort(idx, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(idx[order])) + 1)
        pos, cols = [], []
        for g in groups:
            if len(g) >= 8:
                pos.append(float(np.median(t[g])))
                cols.append(np.median(values[g], axis=0))
        if len(pos) < 3:
            continue
        pos, cols = np.array(pos), np.array(cols)
        keep = _simplify(pos, cols, tol, max_stops)
        sp, sc = pos[keep], cols[keep]
        model = np.stack([np.interp(t, sp, sc[:, k]) for k in range(3)], axis=1)
        err = float(np.percentile(np.abs(values - model).max(axis=1), 85))
        if err < best[1]:
            stops = tuple((tuple(float(v) for v in np.clip(c, 0, 255)), float(np.clip(q, 0, 1)))
                          for c, q in zip(sc, sp))
            mean = tuple(float(v) for v in values.mean(axis=0))
            best = (Fill("linear", mean, float(deg) % 360, stops), err)
    return best


def refit_fill(plate, c, busy, blocked):
    """Refit a grown strip's fill on its flat, unblocked pixels.

    A plane is tried first; a multi-stop profile replaces it when it cuts the
    error clearly (headers with a soft glow, sidebars that fade).
    """
    x0, y0, x1, y1 = c.box
    free = (busy[y0:y1, x0:x1] <= 6) & ~blocked[y0:y1, x0:x1]
    ys, xs = np.nonzero(free)
    if len(xs) < 50:
        return
    ys, xs = ys + y0, xs + x0
    fill, resid = fit_fill(plate, ys, xs, c.box)
    angles = [90.0, 180.0]
    if fill.kind == "linear":
        angles.append(fill.angle)
    prof, err = profile_fill(plate, ys, xs, c.box, angles)
    c.fill = prof if prof is not None and err < 0.8 * resid and resid > 2 else fill


def corner_radius(filled, cap=48):
    """Per-corner radii (tl, tr, br, bl) from the boundary curve of a box mask.

    For each corner and both orientations, the inset of the first mask pixel
    per row is matched against a circular arc (robust L1 fit); a corner's
    radius is the mean of its two fits.
    """
    h, w = filled.shape
    rmax = min(min(h, w) // 2, cap)
    if rmax < 3:
        return (0.0, 0.0, 0.0, 0.0)
    ys = np.arange(rmax) + 0.5
    candidates = np.arange(0, rmax + 0.25, 0.5)
    models = np.where(ys[None] < candidates[:, None],
                      candidates[:, None] - np.sqrt(np.maximum(
                          0, candidates[:, None] ** 2 - (candidates[:, None] - ys[None]) ** 2)), 0)
    radii = []
    for view in (filled, filled[:, ::-1], filled[::-1, ::-1], filled[::-1]):
        corner = view[:rmax, :rmax]
        fits = []
        for m in (corner, corner.T):
            inset = np.where(m.any(axis=1), m.argmax(axis=1), rmax).astype(float)
            err = np.abs(np.minimum(inset, rmax)[None] - models).sum(axis=1)
            fits.append(candidates[int(err.argmin())])
        radii.append(float(np.mean(fits)))
    return tuple(radii)


def round_rect_mask(h, w, radius):
    """Mask of a w x h box with per-corner radii (tl, tr, br, bl)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    m = np.ones((h, w), bool)
    for r, (cx, cy) in zip(radius, ((0, 0), (w, 0), (w, h), (0, h))):
        if r <= 0:
            continue
        ox = r if cx == 0 else w - r
        oy = r if cy == 0 else h - r
        corner = ((xx < ox) if cx == 0 else (xx > ox)) & ((yy < oy) if cy == 0 else (yy > oy))
        m &= ~corner | ((xx - ox) ** 2 + (yy - oy) ** 2 <= r * r)
    return m


def shape_fit(closed):
    """Radii and IoU of the best rounded rectangle on a mask's full bounds."""
    h, w = closed.shape
    radius = corner_radius(closed, cap=max(48, min(h, w) // 2 + 1))
    model = round_rect_mask(h, w, radius)
    inter = (model & closed).sum()
    union = (model | closed).sum()
    return radius, float(inter / max(1, union))


def regularize(radius):
    """Snap outlier corners (notched by icons or text) to the shared radius."""
    live = [r for r in radius if r > 0]
    if len(live) < 3:
        return radius
    m = float(np.median(live))
    return tuple(r if r == 0 or abs(r - m) <= max(2.0, 0.25 * m) else m for r in radius)


def radius_css(radius):
    r = [max(0.0, v) for v in radius]
    if max(r) - min(r) <= 1.5:
        m = float(np.median(r))
        return f"{m:.1f}px" if m >= 1 else ""
    return " ".join(f"{v:.1f}px" for v in r)


def trim(mask, cover=0.5):
    """Shrink a box mask's bounds past sides that the mask barely covers.

    A component that leaks into a neighbouring surface (a dark sidebar that
    continues into the dark edge of a photo) keeps a straight core; boundary
    rows and columns covered less than `cover` are cut away.
    """
    h, w = mask.shape
    x0, y0, x1, y1 = 0, 0, w, h
    changed = True
    while changed and x1 - x0 > 4 and y1 - y0 > 4:
        changed = False
        sub = mask[y0:y1, x0:x1]
        if sub[:, 0].mean() < cover:
            x0 += 1; changed = True
        if sub[:, -1].mean() < cover:
            x1 -= 1; changed = True
        if sub[0].mean() < cover:
            y0 += 1; changed = True
        if sub[-1].mean() < cover:
            y1 -= 1; changed = True
    return x0, y0, x1, y1


def rectangles(mask, min_area=3000, min_side=16):
    """Decompose a rectilinear region (an L of header and sidebar) into bands.

    Rows that the region mostly covers form horizontal bands, spanning the
    columns that are at least half covered within the band; the remainder is
    cut the same way by columns.
    """
    out = []
    used = np.zeros_like(mask)
    for r0, r1 in runs(mask.mean(axis=1) >= 0.6):
        if r1 - r0 < min_side:
            continue
        cols = np.nonzero(mask[r0:r1].mean(axis=0) >= 0.5)[0]
        if len(cols) and (cols[-1] + 1 - cols[0]) * (r1 - r0) >= min_area:
            out.append((int(cols[0]), r0, int(cols[-1]) + 1, r1))
            used[r0:r1, cols[0]:cols[-1] + 1] = True
    rest = mask & ~used
    if rest.any():
        cover = rest.mean(axis=0)
        for c0, c1 in runs(cover >= 0.6 * cover.max()):
            if c1 - c0 < min_side:
                continue
            rows = np.nonzero(rest[:, c0:c1].mean(axis=1) >= 0.5)[0]
            if len(rows) and (c1 - c0) * (rows[-1] + 1 - rows[0]) >= min_area:
                out.append((c0, int(rows[0]), c1, int(rows[-1]) + 1))
    return out


def runs(flags):
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i))
            start = None
    return out


def find_containers(plate, lab, min_area=300, min_rect=0.75, max_resid=4.5):
    """Flat components become boxes; flat non-rectangular ones become strips."""
    found, background = [], None
    best_area = 0
    surfaces = []
    for index, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == index
        area = int(sub.sum())
        if area < min_area:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        ys, xs = np.nonzero(sub)
        ys, xs = ys + y0, xs + x0
        filled = ndi.binary_fill_holes(sub)
        k = max(3, min(15, min(sub.shape) // 6) | 1)
        padded = np.pad(filled.astype(np.uint8), k)
        padded = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        closed = ndi.binary_fill_holes(padded[k:-k, k:-k].astype(bool))
        shape_radius, shape_iou = shape_fit(closed) if min(closed.shape) >= 6 else ((0,) * 4, 0.0)
        if shape_iou >= 0.94:
            # A clean rounded rectangle or circle: keep its full bounds.
            tx0, ty0, tx1, ty1 = 0, 0, closed.shape[1], closed.shape[0]
            rect = 1.0
        else:
            tx0, ty0, tx1, ty1 = trim(closed)
            rect = closed[ty0:ty1, tx0:tx1].mean() if tx1 > tx0 and ty1 > ty0 else 0.0
        fill, resid = fit_fill(plate, ys, xs, (x0, y0, x1, y1))
        if resid > (max_resid if area < 20000 else max_resid + 2):
            continue
        if area > best_area:
            best_area, background = area, fill
        if area >= 2000:
            surfaces.append(fill)
        if rect >= min_rect and min(tx1 - tx0, ty1 - ty0) >= 6:
            if (tx0, ty0, tx1, ty1) != (0, 0, closed.shape[1], closed.shape[0]):
                closed = closed[ty0:ty1, tx0:tx1]
                x0, y0, x1, y1 = x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1
            h, w = plate.shape[:2]
            radius = list(shape_radius if shape_iou >= 0.94 else corner_radius(closed))
            touch = (x0 == 0 or y0 == 0, x1 == w or y0 == 0, x1 == w or y1 == h, x0 == 0 or y1 == h)
            radius = tuple(0.0 if t or r < 1.5 else r + 1 for r, t in zip(radius, touch))
            box = (max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 1), min(h, y1 + 1))
            found.append(Container(box, fill, radius, label=index))
        elif area >= 5000:
            for bx0, by0, bx1, by1 in rectangles(filled):
                inside = sub[by0:by1, bx0:bx1]
                ry, rx = np.nonzero(inside)
                if len(rx) < min_area:
                    continue
                box = (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)
                f, _ = fit_fill(plate, ry + box[1], rx + box[0], box)
                found.append(Container(box, f, (0.0, 0.0, 0.0, 0.0), kind="region", label=index))
    frame = plate.shape[1] * plate.shape[0]
    found = [c for c in found if c.area < 0.98 * frame]
    find_containers.surfaces = surfaces
    return found, background


def grow(plate, c, busy, others, tol=10, drift=30, share=0.7, limit=1600, reach=160):
    """Extend a layout strip while the next row or column still matches it.

    Strips found by projection stop at icons and child boxes; growing them over
    pixels of the same colour (ignoring textured pixels and other containers)
    recovers the full header or sidebar. Each new line is compared with the
    line just inside the current edge, so a soft gradient is followed, and
    with the strip's own fill, so the growth cannot drift into another colour.
    """
    h, w = plate.shape[:2]
    base = np.array(c.fill.color, np.float32)
    x0, y0, x1, y1 = c.box

    def local(strip, skip):
        free = (busy[strip] <= 6) & ~skip
        if free.sum() < 3:
            return base
        return np.median(plate[strip][free].astype(np.float32), axis=0)

    def ok(strip, skip, inner, inner_skip):
        free = (busy[strip] <= 6) & ~skip
        if free.sum() < 6:
            return False
        px = plate[strip].astype(np.float32)
        near = (np.abs(px - local(inner, inner_skip)).max(axis=-1) <= tol) & \
               (np.abs(px - base).max(axis=-1) <= drift)
        return (near & free).sum() >= share * free.sum()

    for _ in range(limit):
        moved = False
        if x0 > 0 and ok((slice(y0, y1), x0 - 1), others[y0:y1, x0 - 1],
                         (slice(y0, y1), x0), others[y0:y1, x0]):
            x0 -= 1; moved = True
        if x1 < w and ok((slice(y0, y1), x1), others[y0:y1, x1],
                         (slice(y0, y1), x1 - 1), others[y0:y1, x1 - 1]):
            x1 += 1; moved = True
        if y0 > 0 and ok((y0 - 1, slice(x0, x1)), others[y0 - 1, x0:x1],
                         (y0, slice(x0, x1)), others[y0, x0:x1]):
            y0 -= 1; moved = True
        if y1 < h and ok((y1, slice(x0, x1)), others[y1, x0:x1],
                         (y1 - 1, slice(x0, x1)), others[y1 - 1, x0:x1]):
            y1 += 1; moved = True
        if not moved:
            break
    # Headers and sidebars run to the frame edge: jump the last stretch when
    # the free pixels between the strip and the edge still match (an avatar
    # or a ringed icon can stop the line-by-line growth short of it).
    def matches(strip, skip):
        free = (busy[strip] <= 6) & ~skip
        if free.sum() < 12:
            return False
        near = np.abs(plate[strip].astype(np.float32) - base).max(axis=-1) <= drift
        return (near & free).sum() >= 0.6 * free.sum()
    if 0 < w - x1 <= reach and matches((slice(y0, y1), slice(x1, w)), others[y0:y1, x1:w]):
        x1 = w
    if 0 < x0 <= reach and matches((slice(y0, y1), slice(0, x0)), others[y0:y1, 0:x0]):
        x0 = 0
    if 0 < h - y1 <= reach and matches((slice(y1, h), slice(x0, x1)), others[y1:h, x0:x1]):
        y1 = h
    if 0 < y0 <= reach and matches((slice(0, y0), slice(x0, x1)), others[0:y0, x0:x1]):
        y0 = 0
    c.box = (x0, y0, x1, y1)


def snap_box(plate, c, depth_in=6, depth_out=12, limit=5):
    """Move each side of a box to where its median edge profile changes.

    Components stop a few pixels inside the drawn edge (the edge map is
    dilated), so a box found from one is slightly small. The profile across
    each side is the median over the middle half of that side; the side moves
    to the first line that no longer looks like the inside.
    """
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = c.box
    shift = {}
    rings = []
    for side in ("top", "bottom", "left", "right"):
        if side in ("top", "bottom"):
            a, b = x0 + (x1 - x0) // 4, x1 - (x1 - x0) // 4
            edge, out = (y0, -1) if side == "top" else (y1 - 1, 1)
            lines = [edge - out * (depth_in - 1 - i) for i in range(depth_in + depth_out)]
            if b - a < 6 or min(lines) < 0 or max(lines) >= h:
                continue
            prof = np.array([np.median(plate[y, a:b].astype(np.float32), axis=0) for y in lines])
        else:
            a, b = y0 + (y1 - y0) // 4, y1 - (y1 - y0) // 4
            edge, out = (x0, -1) if side == "left" else (x1 - 1, 1)
            lines = [edge - out * (depth_in - 1 - i) for i in range(depth_in + depth_out)]
            if b - a < 6 or min(lines) < 0 or max(lines) >= w:
                continue
            prof = np.array([np.median(plate[a:b, x].astype(np.float32), axis=0) for x in lines])
        inside = np.median(prof[:depth_in - 2], axis=0)
        outside = np.median(prof[-4:], axis=0)
        jump = np.abs(outside - inside).max()
        if jump < 8:
            continue
        dev = np.abs(prof - inside).max(axis=1)
        k = next((i for i in range(2, len(prof)) if dev[i] > max(6.0, 0.5 * jump)), None)
        if k is None:
            continue
        # A thin ring that differs from both sides is a border: include it.
        for j in range(max(2, k - 2), min(len(prof) - 4, k + 2)):
            ring = prof[j]
            if np.abs(ring - inside).max() > 8 and np.abs(ring - outside).max() > 8 and \
                    np.abs(prof[j + 2] - outside).max() <= max(6.0, 0.35 * jump):
                rings.append(ring)
                k = j + 1
                break
        move = int(np.clip(k - depth_in, -limit, limit))
        if move:
            shift[side] = move
    x0 -= shift.get("left", 0)
    x1 += shift.get("right", 0)
    y0 -= shift.get("top", 0)
    y1 += shift.get("bottom", 0)
    c.box = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
    pairs = (("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left"))
    c.radius = tuple(max(0.0, r + (shift.get(p, 0) + shift.get(q, 0)) / 2) if r else 0.0
                     for r, (p, q) in zip(c.radius, pairs))
    if len(rings) >= 3 and c.border is None:
        c.border = (1, tuple(float(v) for v in np.median(rings, axis=0)))


def dedupe(containers, iou=0.9):
    """Keep one of several containers that grew to (almost) the same box."""
    kept = []
    for c in sorted(containers, key=lambda c: -c.area):
        x0, y0, x1, y1 = c.box
        dup = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k.box
            inter = max(0, min(x1, kx1) - max(x0, kx0)) * max(0, min(y1, ky1) - max(y0, ky0))
            if inter / (c.area + k.area - inter) >= iou:
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def owner_map(lab, containers):
    """Index of the container that owns each pixel's component, or -1."""
    lookup = np.full(lab.max() + 1, -1, np.int32)
    for i, c in enumerate(containers):
        lookup[c.label] = i
    return lookup[lab]


def blockers(c, containers, owner):
    """Pixels that stop c's shadow profiles: other containers, not its ancestors."""
    allowed = [-1, containers.index(c)]
    p = c.parent
    while p is not None:
        allowed.append(containers.index(p))
        p = p.parent
    return ~np.isin(owner, allowed)


def texture(plate, size=5):
    """Local standard deviation of luma: high on photos, icons and text."""
    g = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.blur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (size, size))


def side_profiles(plate, box, owned, depth=32, busy=None):
    """Median colour profiles running outward from the middle of each side.

    A profile stops at another container; a side is dropped when the strip it
    samples is textured (a photo or icons rather than a flat surround).
    """
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = box
    out = {}
    for side in ("top", "bottom", "left", "right"):
        if side in ("top", "bottom"):
            a, b = x0 + (x1 - x0) // 5, x1 - (x1 - x0) // 5
            if b - a < 4:
                continue
            rows = []
            for d in range(depth):
                y = y0 - 1 - d if side == "top" else y1 + d
                if not 0 <= y < h:
                    break
                if owned[y, a:b].mean() > 0.3:
                    break
                value = np.median(plate[y, a:b], axis=0)
                if rows and np.abs(value - rows[-1]).max() > 25:
                    break
                rows.append(value)
        else:
            a, b = y0 + (y1 - y0) // 5, y1 - (y1 - y0) // 5
            if b - a < 4:
                continue
            rows = []
            for d in range(depth):
                x = x0 - 1 - d if side == "left" else x1 + d
                if not 0 <= x < w:
                    break
                if owned[a:b, x].mean() > 0.3:
                    break
                value = np.median(plate[a:b, x], axis=0)
                if rows and np.abs(value - rows[-1]).max() > 25:
                    break
                rows.append(value)
        if len(rows) >= 4:
            if busy is not None:
                n = len(rows)
                if side == "top":
                    strip = busy[max(0, y0 - n):y0 - 3, a:b]
                elif side == "bottom":
                    strip = busy[y1 + 3:y1 + n, a:b]
                elif side == "left":
                    strip = busy[a:b, max(0, x0 - n):x0 - 3]
                else:
                    strip = busy[a:b, x1 + 3:x1 + n]
                if strip.size and (strip > 6).mean() > 0.3:
                    continue
            out[side] = np.array(rows, dtype=np.float64)
    return out


def fit_border(plate, c, owned):
    """A one-pixel ring that differs from both the fill and the outside."""
    profiles = side_profiles(plate, c.box, owned, depth=6)
    fill = np.array(c.fill.color)
    hits = []
    for prof in profiles.values():
        ring, outside = prof[0], prof[min(3, len(prof) - 1)]
        if np.abs(ring - fill).max() > 8 and np.abs(ring - outside).max() > 8:
            hits.append(ring)
    if len(hits) >= 3:
        x0, y0, x1, y1 = c.box
        c.box = (x0 - 1, y0 - 1, x1 + 1, y1 + 1)
        c.border = (1, tuple(np.median(hits, axis=0)))
        c.radius = tuple(r + 1 if r else 0.0 for r in c.radius)


def fit_shadow(plate, c, owned, outside, busy=None):
    """Fit one CSS box-shadow to the side profiles with an erf model.

    For a box much larger than the blur, a shadow's opacity at distance d
    outside a side is alpha * Phi((offset - d) / sigma) with sigma = blur / 2,
    as browsers implement box-shadow blur. The colour term is solved by least
    squares for every grid point of (x, y, blur).
    """
    profiles = side_profiles(plate, c.box, owned, busy=busy)
    if len(profiles) < 2:
        return
    base = np.array(outside, dtype=np.float64)
    data = {s: p - base for s, p in profiles.items()}
    flat = np.concatenate(list(data.values()))
    null = float((flat ** 2).sum())
    if np.abs(flat).max() < 4:
        return
    best = None
    for blur in range(0, 49, 2):
        sigma = max(blur / 2, 0.35)
        for y in range(0, 17):
            for x in range(-4, 5):
                offs = {"top": -y, "bottom": y, "left": -x, "right": x}
                cols, vals = [], []
                for s, p in data.items():
                    d = np.arange(len(p)) + 0.5
                    cols.append(ndtr((offs[s] - d) / sigma))
                    vals.append(p)
                phi = np.concatenate(cols)
                v = np.concatenate(vals)
                denom = (phi ** 2).sum()
                if denom < 1e-6:
                    continue
                k = (phi[:, None] * v).sum(axis=0) / denom
                sse = float(((v - phi[:, None] * k) ** 2).sum())
                if best is None or sse < best[0]:
                    best = (sse, x, y, blur, k)
    if best is None or best[0] > 0.7 * null:
        return
    _, x, y, blur, k = best
    if k.mean() >= 0:
        return                      # only darkening shadows; glows are not modelled
    alpha = 0.0
    for kc, oc in zip(k, base):
        alpha = max(alpha, -kc / max(oc, 1) if kc < 0 else kc / max(255 - oc, 1))
    if alpha < 0.01 or alpha > 0.85:
        return
    alpha = min(alpha, 1.0)
    color = tuple(float(v) for v in np.clip(base + k / alpha, 0, 255))
    c.shadow = Shadow(int(x), int(y), int(blur), tuple(int(round(v)) for v in color), float(alpha))


def ring_colour(plate, box, owned, near=24, far=34, busy=None):
    """Median colour of the free pixels in a ring well outside a box."""
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - far), max(0, y0 - far), min(w, x1 + far), min(h, y1 + far)
    sel = np.ones((Y1 - Y0, X1 - X0), bool)
    ix0, iy0 = max(0, x0 - near) - X0, max(0, y0 - near) - Y0
    ix1, iy1 = min(w, x1 + near) - X0, min(h, y1 + near) - Y0
    sel[iy0:iy1, ix0:ix1] = False
    sel &= ~owned[Y0:Y1, X0:X1]
    if busy is not None:
        sel &= busy[Y0:Y1, X0:X1] <= 3
    if sel.sum() < 20:
        return None
    return tuple(float(v) for v in np.median(plate[Y0:Y1, X0:X1][sel], axis=0))


def nest(containers, tolerance=2):
    """Parent = smallest container whose box holds the child box."""
    ordered = sorted(containers, key=lambda c: -c.area)
    roots = []
    for i, c in enumerate(ordered):
        x0, y0, x1, y1 = c.box
        parent = None
        for p in ordered[:i][::-1]:
            px0, py0, px1, py1 = p.box
            if (px0 - tolerance <= x0 and py0 - tolerance <= y0 and
                    x1 <= px1 + tolerance and y1 <= py1 + tolerance and p.area > c.area):
                parent = p
                break
        c.parent = parent
        (parent.children if parent else roots).append(c)
    return roots


def prune_redundant(roots, tol=4):
    """Drop plain child boxes painted in their parent's own colour."""
    def visit(c):
        keep = []
        for ch in c.children:
            visit(ch)
            x0, y0, x1, y1 = ch.box
            here = c.fill.colour_at((x0 + x1) / 2, (y0 + y1) / 2, c.box)
            plain = ch.kind == "box" and not ch.children and ch.border is None and ch.shadow is None
            if plain and np.abs(np.array(ch.fill.color) - here).max() <= tol:
                continue
            keep.append(ch)
        c.children = keep
    for r in roots:
        visit(r)
    return roots


def body_background(plate, containers, busy, surfaces):
    """The page colour: the flat surface that best explains uncovered pixels.

    Candidates are the fills of large flat components. Each is scored by a
    truncated L1 error over the smooth pixels no container covers, so photo
    pixels (which become images later) cannot drag the choice.
    """
    h, w = plate.shape[:2]
    free = busy <= 4
    for c in containers:
        x0, y0, x1, y1 = c.box
        free[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    px = plate[free].astype(np.float32)
    if len(px) < 500 or not surfaces:
        return None
    if len(px) > 50000:
        px = px[np.random.default_rng(0).choice(len(px), 50000, replace=False)]
    best, best_err = None, None
    for fill in surfaces:
        err = np.minimum(np.abs(px - np.array(fill.color, np.float32)).max(axis=1), 30).sum()
        if best is None or err < best_err:
            best, best_err = fill, err
    return best


def patch_containers(plate, render, busy, band, roots, rasters=(), min_area=400, min_rect=0.6):
    """Flat areas the render gets wrong become extra plain boxes.

    This is the analysis-by-synthesis fallback for surfaces the component pass
    missed (a card split by its own children, a strip without clean edges):
    smooth residue stays CSS instead of turning into images.
    """
    diff = np.abs(plate.astype(np.int16) - render.astype(np.int16)).max(axis=2)
    bad = (diff > 10) & (busy <= 4) & ~band
    for x0, y0, x1, y1 in rasters:
        bad[y0:y1, x0:x1] = False
    bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    lab, _ = ndi.label(bad)
    added = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        part = lab[sl] == i
        if part.sum() < min_area:
            continue
        filled = ndi.binary_fill_holes(part)
        tx0, ty0, tx1, ty1 = trim(filled)
        if tx1 - tx0 < 8 or ty1 - ty0 < 8 or filled[ty0:ty1, tx0:tx1].mean() < min_rect:
            continue
        y0, x0 = sl[0].start, sl[1].start
        box = (x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1)
        ys, xs = np.nonzero(part[ty0:ty1, tx0:tx1])
        fill, resid = fit_fill(plate, ys + box[1], xs + box[0], box)
        if resid > 6:
            continue
        added.append(Container(box, fill, (0.0, 0.0, 0.0, 0.0), kind="patch"))
    return added


def analyze_plate(plate):
    lab = components(plate)
    containers, background = find_containers(plate, lab)
    busy = texture(plate)
    h, w = plate.shape[:2]
    for c in containers:
        x0, y0, x1, y1 = c.box
        edge = x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h
        if c.kind == "region" or (edge and c.area >= 5000):
            others = np.zeros(plate.shape[:2], bool)
            base = np.array(c.fill.color)
            for o in containers:
                # Smaller pieces of the same surface (a strip cut off by the
                # search box) do not block; everything else does.
                same = o.area < c.area and np.abs(np.array(o.fill.color) - base).max() <= 12
                if o is not c and o.kind == "box" and not same:
                    ox0, oy0, ox1, oy1 = o.box
                    others[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = True
            others = cv2.dilate(others.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            grow(plate, c, busy, others)
            refit_fill(plate, c, busy, others)
            gx0, gy0, gx1, gy1 = c.box
            touch = (gx0 <= 0 or gy0 <= 0, gx1 >= w or gy0 <= 0, gx1 >= w or gy1 >= h, gx0 <= 0 or gy1 >= h)
            c.radius = tuple(0.0 if t else r for r, t in zip(c.radius, touch))
    for c in containers:
        if c.kind == "box":
            snap_box(plate, c)
    containers = dedupe(containers)
    owner = owner_map(lab, containers)
    roots = nest(containers)
    for c in containers:
        c.radius = regularize(c.radius)
        if c.kind != "box":
            continue
        x0, y0, x1, y1 = c.box
        h, w = plate.shape[:2]
        win = (max(0, y0 - 40), min(h, y1 + 40), max(0, x0 - 40), min(w, x1 + 40))
        owned = np.zeros((h, w), bool)
        owned[win[0]:win[1], win[2]:win[3]] = blockers(
            c, containers, owner[win[0]:win[1], win[2]:win[3]])
        fit_border(plate, c, owned)
        outside = ring_colour(plate, c.box, owned, busy=busy)
        if outside is None:
            outside = c.parent.fill.color if c.parent else background.color
        fit_shadow(plate, c, owned, outside, busy)
    page = body_background(plate, containers, busy, getattr(find_containers, "surfaces", []))
    prune_redundant(roots)
    return roots, page or background, lab


def drop_inside_rasters(roots, raster_boxes, share=0.05, small=3000):
    """Remove small containers that sit inside a picture (flat patches of a photo)."""
    def inside(c, r):
        x0, y0, x1, y1 = c.box
        return r[0] <= x0 and r[1] <= y0 and x1 <= r[2] and y1 <= r[3]

    def keep(c):
        for r in raster_boxes:
            if inside(c, r) and c.area < min(small, share * (r[2] - r[0]) * (r[3] - r[1])):
                return False
        return True

    out = []
    stack = list(roots)
    while stack:
        c = stack.pop()
        if keep(c):
            out.append(c)
        stack.extend(c.children)
    for c in out:
        c.children, c.parent = [], None
    return nest(out)


def merge_boxes(boxes, gap=3, owner=None):
    """Union boxes that overlap or lie within gap pixels of each other.

    With `owner` (box -> innermost container), boxes in different containers
    never merge: an icon inside a tile stays separate from the photo behind it.
    """
    boxes = [list(b) for b in boxes]
    key = (lambda b: owner(tuple(b))) if owner else (lambda b: None)
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                union = (max(a[2], b[2]) - min(a[0], b[0])) * (max(a[3], b[3]) - min(a[1], b[1]))
                area_a = (a[2] - a[0]) * (a[3] - a[1])
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                # Merge only when the union adds little empty area, measured
                # against the smaller box: a big photo must not swallow the
                # strip between it and a distant icon, and chains of loose
                # merges would otherwise grow into one page-sized image.
                extra = union - (area_a + area_b - inter)
                if (a[0] - gap < b[2] and b[0] - gap < a[2] and
                        a[1] - gap < b[3] and b[1] - gap < a[3]
                        and extra <= 0.25 * min(area_a, area_b) + 64
                        and key(a) == key(b)):
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(i)
                    changed = True
                    i = 0
                else:
                    i += 1
            out.append(a)
        boxes = out
    return [tuple(b) for b in boxes]


def reach_edges(boxes, containers, shape, reach=7):
    """Extend raster sides across the edge band to the edge they should meet.

    Raster seeds skip the band around container outlines, so a photo that
    meets a header ends a few pixels short of it and the page shows through.
    A side may meet only an edge it faces: the near edge of a container
    beyond it (whose columns or rows overlap it), the frame, or a side of the
    container that holds the raster. Boxes beside the raster do not count (a
    sliver 300px away once stopped course photos 3px short of their cards),
    nor do cards lying on top of it (their bottoms stopped a header photo
    above its true edge). A side already on such an edge stays, so a second
    call (after patches are added) cannot walk it on to the next edge, and a
    raster never grows out of its holder, where it would be painted under
    the holder's fill.
    """
    h, w = shape[:2]
    out = []
    for box in boxes:
        x0, y0, x1, y1 = box
        holders = [c.box for c in containers if c.box[0] <= x0 and c.box[1] <= y0
                   and x1 <= c.box[2] and y1 <= c.box[3]]
        lx0, ly0, lx1, ly1 = min(holders, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
                                 default=(0, 0, w, h))
        cols = [c.box for c in containers if min(x1, c.box[2]) > max(x0, c.box[0])]
        rows = [c.box for c in containers if min(y1, c.box[3]) > max(y0, c.box[1])]
        tops = {0, ly0} | {b[3] for b in cols if b[3] <= y0 + 1}
        bottoms = {h, ly1} | {b[1] for b in cols if b[1] >= y1 - 1}
        lefts = {0, lx0} | {b[2] for b in rows if b[2] <= x0 + 1}
        rights = {w, lx1} | {b[0] for b in rows if b[0] >= x1 - 1}
        left = [v for v in lefts if max(x0 - reach, lx0) <= v < x0 and x0 not in lefts]
        right = [v for v in rights if x1 < v <= min(x1 + reach, lx1) and x1 not in rights]
        top = [v for v in tops if max(y0 - reach, ly0) <= v < y0 and y0 not in tops]
        bottom = [v for v in bottoms if y1 < v <= min(y1 + reach, ly1) and y1 not in bottoms]
        out.append((max(left) if left else x0, max(top) if top else y0,
                    min(right) if right else x1, min(bottom) if bottom else y1))
    return out


def grow_rasters(boxes, containers, plate, render, glyphs=None, weak=12, share=0.5,
                 reach=64, min_free=0.2, solid=32):
    """Carry raster sides on across residue the containers leave unexplained.

    A photo can fade into the page under cards lying on it (a hero picture
    whose soft lower edge runs behind a row of tiles). The fade has no
    texture, so it never seeds a raster, and the cards break it into pieces
    too ragged to become plain boxes, so the page colour shows instead.

    Each side moves outward while most of the uncovered pixels beyond it
    still differ from the plate by more than `weak` (render is the page with
    containers only). Lines mostly covered by containers are crossed without
    counting either way. A side stops at a solid container ahead (both sides
    at least `solid`) once such containers cover half of it, at the edge of
    the container holding the raster, or after `reach` pixels. The raster is
    cut from the plate, so the pixels it takes over are the design's own.
    Inpainted glyph pixels (`glyphs`) never count as residue: the plate's
    smudges there would otherwise pull a picture over live text.
    """
    h, w = plate.shape[:2]
    resid = np.abs(plate.astype(np.int16) - render.astype(np.int16)).max(axis=2) > weak
    if glyphs is not None:
        resid &= ~cv2.dilate(glyphs.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    boxes_of = [c.box for c in containers]
    out = []
    for box in boxes:
        x0, y0, x1, y1 = box
        holders = [b for b in boxes_of if b[0] <= x0 and b[1] <= y0 and x1 <= b[2] and y1 <= b[3]]
        hx0, hy0, hx1, hy1 = min(holders, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
                                 default=(0, 0, w, h))
        others = [b for b in boxes_of if b not in holders]
        covered = np.zeros((h, w), bool)
        for b in others:
            covered[max(0, b[1]):b[3], max(0, b[0]):b[2]] = True
        bad = resid & ~covered

        def walk(lines, stop):
            last = 0
            for i, (n_bad, n_free, n_len) in enumerate(lines):
                if stop(i):
                    break
                if n_free < min_free * n_len:
                    continue
                if n_bad < share * n_free:
                    break
                last = i + 1
            return last

        def solid_ahead(edges, cross0, cross1):
            # (start, lo, hi): where each solid container ahead begins and what it spans
            return [(s, max(lo, cross0), min(hi, cross1)) for s, lo, hi in edges
                    if min(hi, cross1) > max(lo, cross0)]

        def blocked(ahead, pos, length):
            spans = sorted((lo, hi) for s, lo, hi in ahead if s <= pos)
            run, end = 0, None
            for lo, hi in spans:
                if end is None or lo > end:
                    run += hi - lo
                    end = hi
                elif hi > end:
                    run += hi - end
                    end = hi
            return run >= 0.5 * length

        firm = [b for b in others if b[2] - b[0] >= solid and b[3] - b[1] >= solid]
        # bottom, then top
        ys = range(y1, min(y1 + reach, hy1))
        ahead = solid_ahead([(b[1], b[0], b[2]) for b in firm if b[1] >= y1], x0, x1)
        lines = [(bad[y, x0:x1].sum(), (~covered[y, x0:x1]).sum(), x1 - x0) for y in ys]
        y1n = y1 + walk(lines, lambda i: blocked(ahead, y1 + i, x1 - x0))
        ys = range(y0 - 1, max(y0 - reach, hy0) - 1, -1)
        ahead = solid_ahead([(-b[3], b[0], b[2]) for b in firm if b[3] <= y0], x0, x1)
        lines = [(bad[y, x0:x1].sum(), (~covered[y, x0:x1]).sum(), x1 - x0) for y in ys]
        y0n = y0 - walk(lines, lambda i: blocked(ahead, -(y0 - 1 - i) - 1, x1 - x0))
        # right, then left, over the new height
        xs = range(x1, min(x1 + reach, hx1))
        ahead = solid_ahead([(b[0], b[1], b[3]) for b in firm if b[0] >= x1], y0n, y1n)
        lines = [(bad[y0n:y1n, x].sum(), (~covered[y0n:y1n, x]).sum(), y1n - y0n) for x in xs]
        x1n = x1 + walk(lines, lambda i: blocked(ahead, x1 + i, y1n - y0n))
        xs = range(x0 - 1, max(x0 - reach, hx0) - 1, -1)
        ahead = solid_ahead([(-b[2], b[1], b[3]) for b in firm if b[2] <= x0], y0n, y1n)
        lines = [(bad[y0n:y1n, x].sum(), (~covered[y0n:y1n, x]).sum(), y1n - y0n) for x in xs]
        x0n = x0 - walk(lines, lambda i: blocked(ahead, -(x0 - 1 - i) - 1, y1n - y0n))
        out.append((x0n, y0n, x1n, y1n))
    return out


def edge_band(containers, shape, width=6):
    """Pixels within `width` of a container's outline (borders, unmodelled shadow lips)."""
    band = np.zeros(shape[:2], bool)
    h, w = shape[:2]
    for c in containers:
        x0, y0, x1, y1 = c.box
        X0, Y0, X1, Y1 = max(0, x0 - width), max(0, y0 - width), min(w, x1 + width), min(h, y1 + width)
        band[Y0:Y1, X0:X1] = True
        ix0, iy0, ix1, iy1 = x0 + width, y0 + width, x1 - width, y1 - width
        if ix1 > ix0 and iy1 > iy0:
            band[max(0, iy0):max(0, iy1), max(0, ix0):max(0, ix1)] = False
    return band


def raster_regions(plate, render, busy=None, band=None, weak=12, min_area=12,
                   pad=1, gap=1, owner=None, covered=None):
    """Boxes around what the rendered containers fail to explain.

    Residue is grouped into connected regions (container outlines excluded).
    A region becomes an image only when it holds texture: photographs (whose
    smooth sky is part of the same region), icons and glyphs nobody read.
    Smooth residue (an unmodelled shadow, a slightly-off gradient) stays as
    error, or becomes a plain box in patch_containers.
    """
    if busy is None:
        busy = texture(plate)
    h, w = plate.shape[:2]
    diff = np.abs(plate.astype(np.int16) - render.astype(np.int16)).max(axis=2)
    resid = diff > weak
    if band is not None:
        resid &= ~band
    textured = resid & (busy > 8)
    if covered is not None:
        # Inside a container a slightly-off fill must not glue an icon to the
        # whole card; only outside containers (photos) does smooth residue join.
        resid = textured | (resid & ~covered)
    cand = cv2.morphologyEx(resid.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8)).astype(bool)
    if band is not None:
        cand &= ~band
    lab, _ = ndi.label(cand, structure=np.ones((3, 3)))
    boxes = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        part = lab[sl] == i
        tex = int((part & textured[sl]).sum())
        if part.sum() < min_area or tex < min_area:
            continue
        if tex < 0.1 * part.sum() and tex < 300:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        boxes.append((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
    return merge_boxes(boxes, gap, owner)
