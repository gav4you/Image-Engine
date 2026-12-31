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
    sides: dict = field(default_factory=dict)   # borders of single sides, e.g. {"left": (4, colour)}
    inset: dict = field(default_factory=dict)   # colours of lines of one pixel just inside them
    shadow: Shadow = None
    kind: str = "box"             # "box" (rounded, shadowed) or "region" (layout strip)
    label: int = 0                # component label in the segmentation
    traced: bool = False          # box taken from the drawn outline itself
    settled: bool = False         # its sides are exact already
    cast: bool = False            # found by its shadow, so it has one
    image: str = None             # a photo that fills it, as a data URI
    clear: bool = False           # a part of the box around it: its colour is that box's
    children: list = field(default_factory=list)
    parent: object = None

    def shadows(self):
        """The CSS box-shadow: the lines just inside the borders and the shadow."""
        ways = {"left": "1px 0", "top": "0 1px", "right": "-1px 0", "bottom": "0 -1px"}
        return ",".join([f"inset {ways[side]} {rgb(colour)}" for side, colour in self.inset.items()]
                        + ([self.shadow.css()] if self.shadow else []))

    @property
    def area(self):
        x0, y0, x1, y1 = self.box
        return (x1 - x0) * (y1 - y0)


def rgb(c):
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, round(v)))) for v in c)


def make_plate(source, glyph_mask, sides=None, radius=3):
    """Remove text by inpainting the (slightly dilated) glyph mask.

    The `sides` of boxes beside the text keep the colour that they have above
    and below it, and give none of it to the place where the text was.
    """
    mask = cv2.dilate(glyph_mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    if sides is None or not (sides & (mask > 0)).any():
        return cv2.inpaint(np.ascontiguousarray(source), mask, radius, cv2.INPAINT_TELEA)
    lost = sides & (mask > 0)
    near = cv2.dilate(mask, np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
    plate = cv2.inpaint(np.ascontiguousarray(source), mask | np.where(sides & near, 255, 0).astype(np.uint8),
                        radius, cv2.INPAINT_TELEA)
    plate[sides] = source[sides]
    ys, xs = ndi.distance_transform_edt(~(sides & ~lost), return_distances=False, return_indices=True)
    plate[lost] = source[ys[lost], xs[lost]]
    return plate


def sides_beside(source, glyphs, step=3, least=2, beyond=8, gap=15, even=16):
    """Straight colour steps that run past the text on both ends.

    A word can touch the side of a field or a button. Taken out with the word,
    the side has a hole, and the box is not found. A letter ends with the text,
    but the side of a box goes on above and below it, `least` pixels or more at
    each end and `beyond` in all. Where a letter runs into
    the side, there is no step for up to `gap` pixels. A line with letters on
    both sides runs behind the text. In a photo, colours
    change along such a line, by more than `even` levels.
    """
    near = glyphs.astype(bool)
    out = np.zeros(near.shape, bool)
    for turn in (False, True):
        f = source.astype(np.int16)
        zone, found = (near.T, out.T) if turn else (near, out)       # out.T is a view
        if turn:
            f = f.transpose(1, 0, 2)
        d = f[:, 1:] - f[:, :-1]
        if not d.size:
            continue
        d = np.take_along_axis(d, np.abs(d).argmax(axis=2)[..., None], axis=2)[..., 0]
        here = zone[:, 1:] | zone[:, :-1]
        for sign in (1, -1):
            run = cv2.morphologyEx((sign * d > step).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
            # Down each column: where a run starts and ends.
            edge = np.diff(np.pad(run, ((1, 1), (0, 0))).astype(np.int8), axis=0)
            xs, tops = np.nonzero(edge.T == 1)
            _, ends = np.nonzero(edge.T == -1)
            total = np.pad(np.cumsum(here, axis=0), ((1, 0), (0, 0)))
            some = (ends - tops > beyond) & (total[ends, xs] > total[tops, xs])
            for x, top, end in zip(xs[some], tops[some], ends[some]):
                text = np.flatnonzero(here[top:end, x])
                above, below = text[0], end - top - 1 - text[-1]
                if min(above, below) < least or above + below < beyond:
                    continue
                beside = [zone[top:end, max(0, c):max(0, c + 5)].any(axis=1) for c in (x - 6, x + 3)]
                if (beside[0] & beside[1]).sum() >= 2:
                    continue
                rows = np.r_[top + max(0, above - beyond):top + above, end - below:min(end, end - below + beyond)]
                if (sign * d[rows, x] > step).all() and np.ptp(f[rows, x:x + 2], axis=0).max() <= even:
                    found[top:end, x:x + 2] = True
    return out


def text_zone(glyphs, reach=3, dash=24, sides=None):
    """Pixels whose colour the inpainting of the text made up, or None.

    A flat mark of `dash` pixels or more is no letter: the reader took a piece
    of a box's outline for one, and leaving it out would open that outline.
    The `sides` of boxes beside the text stay as well.
    """
    if glyphs is None:
        return None
    glyphs = glyphs.astype(np.uint8)
    lab, _ = ndi.label(glyphs, structure=np.ones((3, 3)))
    for index, (ys, xs) in enumerate(ndi.find_objects(lab), start=1):
        if xs.stop - xs.start >= dash and ys.stop - ys.start <= 5:
            glyphs[lab == index] = 0
    k = 2 * reach + 1
    zone = cv2.dilate(glyphs, np.ones((k, k), np.uint8)).astype(bool)
    return zone if sides is None else zone & ~sides


def faint_lines(plate, low=0.3, high=1.6, sigma=2.0):
    """Ridges of the smoothed colour slope that join on to a clear edge (Canny).

    A white card on a near-white page can lose its outline for part of a side:
    the step there is no larger than the noise. The steepest line still runs
    on from the clear part, so it is followed down to `low` levels per pixel.
    """
    f = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0) / 8
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1) / 8
    k = (gx * gx + gy * gy).argmax(axis=2)[..., None]
    gx, gy = (np.take_along_axis(g, k, axis=2)[..., 0] for g in (gx, gy))
    unit = 64
    return cv2.Canny((gx * unit).astype(np.int16), (gy * unit).astype(np.int16),
                     low * unit, high * unit, L2gradient=True) > 0


def edge_map(plate, zone=None, step=3, span=5, speck=40):
    """Mark colour steps between neighbours and across two-pixel spans.

    Soft shadows change by 1-3 levels per pixel and stay open; card borders and
    anti-aliased edges, even when WebP chroma subsampling smears them over two
    pixels, close, and faint_lines carries them on where they fade. Steps in
    the text zone come from inpainting and are dropped. A final 3x3 dilation
    seals one-pixel gaps; blots smaller than `speck` are noise.
    """
    f = plate.astype(np.int16)
    h, w = f.shape[:2]
    edge = faint_lines(plate)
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
    if zone is not None:
        edge &= ~zone
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    lab, _ = ndi.label(edge, structure=np.ones((3, 3)))
    small = np.bincount(lab.ravel()) < speck
    small[0] = False
    return edge & ~small[lab]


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


def borders(lab, plate, span=9):
    """How each pair of labels meets: {(a, b): [open, closed, step]}.

    `open` counts the places where the two touch, `closed` those where a thin
    line of edge pixels (up to `span`) lies between them, and `step` adds up
    the colour change across that line.
    """
    out = {}
    for l, p in ((lab, plate), (lab.T, plate.transpose(1, 0, 2))):
        r, c = np.nonzero(l)
        a, b = l[r[:-1], c[:-1]], l[r[1:], c[1:]]
        gap = c[1:] - c[:-1]
        k = (r[1:] == r[:-1]) & (a != b) & (gap <= span)
        change = np.abs(p[r[:-1][k], c[:-1][k]].astype(int) - p[r[1:][k], c[1:][k]]).max(axis=1)
        for x, y, g, s in zip(a[k].tolist(), b[k].tolist(), gap[k].tolist(), change.tolist()):
            v = out.setdefault((min(x, y), max(x, y)), [0, 0, 0])
            if g == 1:
                v[0] += 1
            else:
                v[1] += 1
                v[2] += s
    return out


def join_pieces(pairs, count, ratio=2.0, step=2.5):
    """Join pieces 1..count that meet openly; returns the piece each one ends in.

    Two pieces stay apart when an edge runs between them over at least `ratio`
    times the length of their opening and the colour changes across it by
    `step` levels: that is a box whose outline has a hole, not one surface.
    The most open pair joins first, so a nook joins its card before the card
    is compared with the page.
    """
    near = {}
    for (a, b), v in pairs.items():
        near.setdefault(a, {})[b] = v
        near.setdefault(b, {})[a] = v
    root = np.arange(count + 1)
    while True:
        best = None
        for a, others in near.items():
            for b, (gap, line, change) in others.items():
                if a > b or not gap or (line >= ratio * gap and change >= step * line):
                    continue
                key = (gap / (gap + line), gap, -a, -b)
                if best is None or key > best[0]:
                    best = (key, a, b)
        if best is None:
            break
        _, a, b = best
        root[root == b] = a
        for c, v in near.pop(b).items():
            del near[c][b]
            if c != a:
                near[a][c] = near[c][a] = [m + n for m, n in zip(near[a].get(c, (0, 0, 0)), v)]
    return root


def spread(labels, mask):
    """Grow labels step by step over the mask: each pixel gets the label nearest
    to it on a path inside the mask, so none reaches across an edge."""
    h, w = mask.shape
    out = np.pad(np.where(mask, labels, -1), 1, constant_values=-1).ravel()
    front = np.flatnonzero(out > 0)
    while len(front):
        ahead = np.concatenate([front + d for d in (1, -1, w + 2, -w - 2)])
        label = np.tile(out[front], 4)
        free = out[ahead] == 0
        front, first = np.unique(ahead[free], return_index=True)
        out[front] = label[free][first]
    return np.maximum(out, 0).reshape(h + 2, w + 2)[1:-1, 1:-1]


def split_component(plate, sub, reach=2, min_core=60):
    """Pieces of a component that leaked through a hole in an outline, or None.

    The component is cut at its necks: places where less than `reach` pixels
    are free on either side. join_pieces then undoes every cut that no edge
    backs, so colour alone never splits a surface: a gradient or a soft shadow
    has no edge to cut along.
    """
    free = cv2.distanceTransform(np.pad(sub, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    cores, n = ndi.label(free > reach)
    keep = np.bincount(cores.ravel()) >= min_core
    keep[0] = False
    if keep.sum() < 2:
        return None
    cores[~keep[cores]] = 0
    nearest = spread(cores, sub)
    pieces, count = np.zeros_like(nearest), 0
    for index, sl in enumerate(ndi.find_objects(nearest), start=1):
        if sl is None:
            continue
        parts, k = ndi.label(nearest[sl] == index)
        pieces[sl] += np.where(parts > 0, parts + count, 0)
        count += k
    root = join_pieces(borders(pieces, plate), count)
    pieces = root[pieces]
    return pieces if len(np.unique(pieces[sub])) > 1 else None


def components(plate, zone=None, min_area=300):
    lab, n = ndi.label(~edge_map(plate, zone))
    next_label = n + 1
    for index, sl in enumerate(ndi.find_objects(lab), start=1):
        sub = lab[sl] == index
        if sub.sum() < min_area * 4:
            continue
        pieces = split_component(plate[sl], sub)
        if pieces is not None:
            lab[sl][sub] = pieces[sub] + next_label
            next_label += int(pieces.max()) + 1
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
    # Pixels in one part of the box say nothing about the rest: past them the
    # colour stays as it is there, however steeply it was changing.
    along = ((xs + 0.5 - cx) * d[0] + (ys + 0.5 - cy) * d[1]) / length + 0.5
    lo, hi = float(along.min()), float(along.max())
    if hi - lo < 0.4:
        ends = [(tuple(float(v) for v in np.clip(centre + rate * length * (t - 0.5), 0, 255)), t) for t in (lo, hi)]
        return Fill("linear", mean, math.degrees(theta) % 360, tuple(ends)), resid
    start = tuple(float(v) for v in np.clip(centre - rate * length / 2, 0, 255))
    end = tuple(float(v) for v in np.clip(centre + rate * length / 2, 0, 255))
    return Fill("linear", mean, math.degrees(theta) % 360, (start, end)), resid


def clear_of(zone, ys, xs, least=60):
    """The pixels outside the text zone, when enough of them are left."""
    k = ~zone[ys, xs]
    return (ys[k], xs[k]) if k.sum() >= least else (ys, xs)


def surface_fill(plate, ys, xs, box, limit):
    """A plane fill, or a multi-stop gradient where a plane misses by more than `limit`."""
    fill, resid = fit_fill(plate, ys, xs, box)
    if resid > limit:
        angles = [90.0, 180.0] + ([fill.angle] if fill.kind == "linear" else [])
        profile, err = profile_fill(plate, ys, xs, box, angles)
        if err < 0.8 * resid:
            return profile, err
    return fill, resid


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


def measure_radius(plate, c, least=12):
    """Corner radii from how much of each corner the box leaves free.

    A corner of radius r leaves (1 - pi/4) r^2 pixels to what lies around, with
    blended pixels counted by their share. Outlines are smoothed before they
    are traced, which makes small corners look rounder than they are.
    """
    x0, y0, x1, y1 = c.box
    h, w = plate.shape[:2]
    half = min(x1 - x0, y1 - y0) / 2
    radius = list(c.radius)
    for i, (right, low) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        cx, cy = (x1 - 1 if right else x0), (y1 - 1 if low else y0)
        ox, oy = cx + (1 if right else -1), cy + (1 if low else -1)
        if radius[i] <= 0 or not (0 <= ox < w and 0 <= oy < h):
            continue
        size = int(min(half, np.ceil(1.3 * radius[i]) + 3))
        xs, ys = np.arange(size), np.arange(size)
        px = plate[np.ix_(cy - ys if low else cy + ys, cx - xs if right else cx + xs)].astype(np.float32)
        out = plate[oy, ox].astype(np.float32)
        own = np.array(c.fill.colour_at(cx + (-size if right else size) * 0.4, cy + (-size if low else size) * 0.4, c.box))
        step = out - own
        if np.abs(step).max() < least:
            continue
        share = np.clip((px - own) @ step / (step @ step), 0, 1)
        off = np.abs(px - own - share[..., None] * step).max(axis=2)
        if (off <= max(10, 0.12 * np.abs(step).max())).mean() < 0.9:
            continue                # something else is in this corner
        share[share < 0.08] = 0
        radius[i] = float(np.sqrt(share.sum() / (1 - np.pi / 4)))
    # A pill or a circle is round all the way.
    c.radius = tuple(half if r > 0.92 * half else r for r in radius)


def square_corners(plate, c):
    """A bordered box's radii, 0 where the border's own colour fills the corner pixel."""
    x0, y0, x1, y1 = c.box
    h, w = plate.shape[:2]
    colour, inside = np.array(c.border[1]), np.array(c.fill.color)
    out = []
    for r, (x, y) in zip(c.radius, ((x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1))):
        full = 0 <= x < w and 0 <= y < h and np.abs(plate[y, x] - colour).max() <= 0.25 * np.abs(inside - colour).max()
        out.append(0.0 if full else r)
    return tuple(out)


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
    # A header row can be broken by a search box and still reach end to end.
    full = mask.mean(axis=1)
    ends = mask[:, :max(1, mask.shape[1] // 20)].any(axis=1) & mask[:, -max(1, mask.shape[1] // 20):].any(axis=1)
    for r0, r1 in runs((full >= 0.6) | (ends & (full >= 0.35))):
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


def flat_colour(px, tol=12, share=0.8):
    """The median colour of some pixels when most of them are close to it."""
    if len(px) < 12:
        return None
    mid = np.median(px.astype(np.float32), axis=0)
    return mid if (np.abs(px - mid).max(axis=1) <= tol).mean() >= share else None


def closed_shapes(lines, min_side=6, min_area=60):
    """Closed outlines in a map of thin lines that look like rounded boxes.

    Returns {box: (mask, radius)}. Both sides of each outline are tried: the
    area inside it, and the hole it leaves in the area around it. The hole is
    what finds a box holding a photo or a bar of two colours, whose insides
    the lines divide further.
    """
    lab, _ = ndi.label(~lines)
    shapes = {}
    for index, sl in enumerate(ndi.find_objects(lab), start=1):
        if min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < min_side:
            continue
        sub = lab[sl] == index
        if sub.sum() < min_area:
            continue
        filled = ndi.binary_fill_holes(sub)
        # What the picture's own edge cuts off is a hole too, if the area goes
        # on around it: a card that runs out of the picture.
        reach = [(int(sl[a].start == 0), int(sl[a].stop == lines.shape[a])) for a in (0, 1)]
        framed = ndi.binary_fill_holes(np.pad(sub, reach, constant_values=True))
        framed = framed[reach[0][0]:framed.shape[0] - reach[0][1], reach[1][0]:framed.shape[1] - reach[1][1]]
        parts, _ = ndi.label(framed & ~sub)
        whole = (slice(0, sub.shape[0]), slice(0, sub.shape[1]))
        masks = [(filled, whole)] + [(parts[at] == k, at) for k, at in enumerate(ndi.find_objects(parts), start=1)]
        for mask, at in masks:
            if min(mask.shape) < min_side:
                continue
            # Opening takes off loose ends of lines.
            mask = cv2.morphologyEx(np.pad(mask.astype(np.uint8), 2), cv2.MORPH_OPEN,
                                    np.ones((3, 3), np.uint8))[2:-2, 2:-2] > 0
            rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            if len(rows) < min_side or len(cols) < min_side:
                continue
            mask = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            radius, iou = shape_fit(mask)
            # A ragged pixel along the rim weighs more the smaller the shape is.
            if iou < 1 - min(0.15, 0.04 + sum(mask.shape) / mask.size):
                continue
            x0, y0 = sl[1].start + at[1].start + int(cols[0]), sl[0].start + at[0].start + int(rows[0])
            shapes[(x0, y0, x0 + mask.shape[1], y0 + mask.shape[0])] = (mask, radius)
    return shapes


def box_shapes(plate, zone=None):
    """Rounded-box outlines in the plate, sharpest first, near-copies dropped.

    Lines are drawn at two scales, and with two sizes of gap closed (lines
    break where three areas meet), so an outline can turn up several times and
    with its shadow's rim around it. Of shapes that overlap, the one with the
    sharpest colour change along its rim is the drawn edge.

    Lines in the text zone come from inpainting. Text can also stand so close to
    an outline that the zone cuts it, so an outline that lies mostly outside counts.
    """
    def rim_of(mask):
        return mask & ~cv2.erode(np.pad(mask, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1].astype(bool)

    shapes = {}
    for sigma in (1.0, 1.5):
        lines = faint_lines(plate, sigma=sigma)
        for some in (lines,) if zone is None else (lines & ~zone, lines):
            for gap in (3, 5):
                closed = cv2.morphologyEx(some.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8)) > 0
                for box, shape in closed_shapes(closed).items():
                    if some is not lines or zone is None or \
                            zone[box[1]:box[3], box[0]:box[2]][rim_of(shape[0])].mean() <= 0.5:
                        shapes.setdefault(box, shape)
    f = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 0.7)
    slope = np.sqrt((cv2.Sobel(f, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(f, cv2.CV_32F, 0, 1) ** 2).max(axis=2)) / 8
    # A shape ends beside its line, not on it.
    slope = cv2.dilate(slope, np.ones((3, 3), np.uint8))
    ranked = []
    for box, (mask, radius) in shapes.items():
        x0, y0, x1, y1 = box
        rim = rim_of(mask)
        # Next to the drawn edge the box's own surface begins; an outline that
        # took in something beside the box has that in between.
        calm = 1.0
        if min(x1 - x0, y1 - y0) >= 24:
            for side in ("top", "bottom", "left", "right"):
                line = side_line(plate, box, side, -5)
                calm = min(calm, float((np.abs(line - np.median(line, axis=0)).max(axis=1) <= 14).mean()))
        sharp = float(np.minimum(slope[y0:y1, x0:x1][rim], 12).mean())
        ranked.append((sharp * (0.5 + 0.5 * calm), box, mask, radius))
    kept, sharps, boxes = [], [], np.zeros((len(ranked), 4), int)
    for sharp, box, mask, radius in sorted(ranked, key=lambda s: (-s[0], s[1])):
        close = np.flatnonzero(np.abs(boxes[:len(kept)] - box).max(axis=1) <= 10)
        if not any(overlap(box, kept[i][0]) >= 0.75 for i in close) and not shadow_rim(sharp, box, sharps, boxes[:len(kept)]):
            boxes[len(kept)] = box
            kept.append((box, mask, radius))
            sharps.append(sharp)
    boxes = boxes[:len(kept)]
    return [k for k in kept if not joined(plate, k[0], boxes)]


def shadow_rim(sharp, box, sharps, boxes, reach=24, least=40, faint=6.0):
    """Whether a faint outline is only the outer end of the shadow of a card found within it.

    Such a shadow ends well below its card, so the two are not near-copies. A
    real second box around the first, such as the card around a photo, has an
    edge about as sharp.
    """
    if sharp > faint or not len(boxes) or min(box[2] - box[0], box[3] - box[1]) < least:
        return False
    beyond = (boxes - box) * (1, 1, -1, -1)
    within = (beyond.min(axis=1) >= 0) & (beyond.max(axis=1) <= reach)
    return any(sharp <= 0.72 * sharps[i] and overlap(box, boxes[i]) >= 0.7 for i in np.flatnonzero(within))


def joined(plate, box, boxes, tol=4, gap=3):
    """Whether a shape is only a row of other shapes with gaps closed between them.

    The page shows through such a gap, unlike the line between the two parts
    of a progress bar.
    """
    x0, y0, x1, y1 = box
    row = boxes[(np.abs(boxes[:, 1] - y0) <= tol) & (np.abs(boxes[:, 3] - y1) <= tol) & (boxes[:, 0] >= x0 - tol) &
                (boxes[:, 2] <= x1 + tol) & (boxes[:, 2] - boxes[:, 0] < x1 - x0 - tol)]
    row = sorted(tuple(int(v) for v in b) for b in row)
    at, count = None, 0
    for b in row:
        if at is None:
            if b[0] > x0 + tol:
                return False
        elif not gap <= b[0] - at <= 12:
            continue
        else:
            column = plate[max(0, y0 - 4):y1 + 4, (at + b[0]) // 2].astype(np.float32)
            if np.abs(np.median(column[4:-4], axis=0) - np.median(column[[0, 1, -2, -1]], axis=0)).max() > 6:
                return False
        at, count = b[2], count + 1
    return count > 1 and at >= x1 - tol


def overlap(a, b):
    """Intersection over union of two boxes."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def bar_track(plate, box, radius, tall=28, least=5):
    """The whole bar that a filled part belongs to, or None.

    The empty part of a progress bar is often too faint, or too close to the
    filled part, to have a closed outline of its own. It is followed from the
    end of the filled part for as long as its colour lasts.
    """
    x0, y0, x1, y1 = box
    height = y1 - y0
    if height > tall or x1 - x0 < height or y0 < 4 or y1 + 4 > plate.shape[0]:
        return None

    def follow(px):
        """How far the empty part runs in px, which starts at the filled part's end."""
        rows = px.astype(np.float32)
        middle = np.median(rows[4 + height // 3:4 + height - height // 3], axis=0)
        if len(middle) < 12:
            return 0
        own = np.median(middle[3:9], axis=0)
        around = np.median(np.concatenate([rows[:2, 3:9], rows[-2:, 3:9]]).reshape(-1, 3), axis=0)
        if np.abs(own - around).max() < 8 or (np.abs(middle[:3] - around).max(axis=1) < 6).any():
            return 0                # nothing there, or a gap and then another box
        off = np.abs(middle - own).max(axis=1) > min(12, 0.5 * np.abs(own - around).max())
        off[:3] = False
        return int(off.argmax()) if off.any() else 0

    right = follow(plate[y0 - 4:y1 + 4, x1:])
    left = follow(plate[y0 - 4:y1 + 4, :x0][:, ::-1])
    if max(left, right) < max(least, height):
        return None
    if right >= left:
        return (x0, y0, x1 + right, y1), (radius[0], radius[0], radius[3], radius[3])
    return (x0 - left, y0, x1, y1), (radius[1], radius[1], radius[2], radius[2])


def tracks(plate, shapes):
    """Shapes for the whole bars around filled parts."""
    out = []
    for box, _, radius in shapes:
        bar = bar_track(plate, box, radius)
        if bar:
            (x0, y0, x1, y1), radius = bar
            out.append((bar[0], round_rect_mask(y1 - y0, x1 - x0, radius), radius))
    return out


def flat_around(plate, box, mask, near=2, far=5, tol=14, share=0.75):
    """The colour of the surface around a shape, or None where there is no single one.

    Small smooth patches of a photo or an icon can pass for boxes; a real
    badge or chip lies on a flat card.
    """
    x0, y0, x1, y1 = box
    h, w = plate.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - far), max(0, y0 - far), min(w, x1 + far), min(h, y1 + far)
    grown = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    grown[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = mask
    ring = [cv2.dilate(grown, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
            for r in (near, far)]
    return flat_colour(plate[Y0:Y1, X0:X1][ring[1] & ~ring[0]], tol, share)


def rough(px, step=8):
    """Pixels where the colour jumps to a neighbour."""
    f = px.astype(np.int16)
    out = np.zeros(px.shape[:2], np.uint8)
    out[:, 1:] |= (np.abs(f[:, 1:] - f[:, :-1]).max(axis=2) > step)
    out[1:] |= (np.abs(f[1:] - f[:-1]).max(axis=2) > step)
    return out


def side_line(plate, box, side, d, whole=False, radius=0):
    """The pixels d outside one side of a box (-1 is its own last line), middle half or whole."""
    x0, y0, x1, y1 = box
    qx, qy = (x1 - x0) // 4, (y1 - y0) // 4
    if whole:                       # all but the corners, which may be round
        qx, qy = min(qx, max(10, qx // 2)), min(qy, max(10, qy // 2))
    if radius:
        qx, qy = (max(q, min(int(radius) + 1, int(0.4 * long))) for q, long in ((qx, x1 - x0), (qy, y1 - y0)))
    if side in ("top", "bottom"):
        return plate[y0 - 1 - d if side == "top" else y1 + d, x0 + qx:x1 - qx].astype(np.float32)
    return plate[y0 + qy:y1 - qy, x0 - 1 - d if side == "left" else x1 + d].astype(np.float32)


def fades(lines, share=0.75):
    """Whether lines of pixels going outwards from a box show a shadow, not a border.

    A border is over at once. A shadow is as dark beside its card, but fades.
    """
    whole = max(np.abs(p - lines[0]).max() for p in lines)
    return max(np.abs(q - p).max() for p, q in zip(lines, lines[2:])) < share * whole


def drawn_border(plate, box, radius=0, least=6, widest=3):
    """The thin line of one colour that runs around a box: (box, width, colour) or None.

    An input field or a plain card can have the colour of the page around it.
    Then only the line shows that it is there.
    """
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = box
    if min(x1 - x0, y1 - y0) < 12:
        return None
    room = {"top": y0, "bottom": h - y1, "left": x0, "right": w - x1}
    ends, widths, colours, back = {}, [], [], []
    for side in room:
        if room[side] <= 1:
            continue                # cut off by the picture's edge
        lines = {d: np.median(side_line(plate, box, side, d), axis=0) for d in range(-6, min(5, room[side]))}
        inside, last = lines[-6], max(lines)
        run = []
        for d in range(-4, last):
            off = lines[d] - inside, lines[d] - lines[min(last, d + widest)]
            # Halfway from one colour to the other is a soft edge, not a line.
            if min(np.abs(o).max() for o in off) >= least and off[0] @ off[1] > 0:
                run.append(d)
            elif run:
                break
        if not run or len(run) > widest:
            return None
        middle = max(run, key=lambda d: np.abs(lines[d] - inside).max())
        out = [np.median(side_line(plate, box, side, d), axis=0) for d in range(middle, min(middle + 7, room[side]))]
        if len(out) > 3:
            back.append(fades(out))
        px = side_line(plate, box, side, middle, whole=True, radius=radius)
        if (np.abs(px - lines[middle]).max(axis=1) <= max(10, 0.15 * np.abs(lines[middle] - inside).max())).mean() < 0.85:
            return None
        ends[side] = run[-1] + 1
        widths.append(len(run))
        colours.append((lines[middle], lines[middle] - inside))
    if len(ends) < 3:
        return None
    if back and np.mean(back) > 0.5:
        return None                 # a shadow
    # A card can have one side in a stronger colour. The other three count.
    force = [np.linalg.norm(s) for _, s in colours]
    if len(colours) == 4 and max(force) > 2.5 * sorted(force)[2]:
        del colours[int(np.argmax(force))]
    # A line between two rows of pixels shows as two faint ones, so the sides
    # are compared by the direction of their colour. The strongest is the truest.
    steps = np.array([s / np.linalg.norm(s) for _, s in colours])
    if (steps @ steps.T).min() < 0.85:
        return None
    colour = max(colours, key=lambda c: np.linalg.norm(c[1]))[0]
    box = (x0 - ends.get("left", 0), y0 - ends.get("top", 0), x1 + ends.get("right", 0), y1 + ends.get("bottom", 0))
    return box, int(min(widths)), tuple(float(v) for v in colour)


def side_rule(plate, box, side, least=6, widest=3):
    """A thin line of its own colour along one side of a box: (box, colour) or None."""
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = box
    room = {"top": y0, "bottom": h - y1, "left": x0, "right": w - x1}[side]
    if room < 6 or min(x1 - x0, y1 - y0) < 12:
        return None
    lines = {d: np.median(side_line(plate, box, side, d), axis=0) for d in range(-6, 6)}
    run = []
    for d in range(-3, 3):
        off = lines[d] - lines[-6], lines[d] - lines[5]
        if min(np.abs(o).max() for o in off) >= least and off[0] @ off[1] > 0:
            run.append(d)
        elif run:
            break
    if not run or len(run) > widest:
        return None
    middle = max(run, key=lambda d: np.abs(lines[d] - lines[-6]).max())
    px = side_line(plate, box, side, middle, whole=True)
    if (np.abs(px - lines[middle]).max(axis=1) <= 10).mean() < 0.85:
        return None
    a, b = run[0], run[-1]
    rect = {"top": (x0, y0 - 1 - b, x1, y0 - a), "bottom": (x0, y1 + a, x1, y1 + b + 1),
            "left": (x0 - 1 - b, y0, x0 - a, y1), "right": (x1 + a, y0, x1 + b + 1, y1)}[side]
    return rect, tuple(float(v) for v in lines[middle])


def accent(plate, box, side, widest=8, strong=30):
    """A thick border in a strong colour on one side of a card: (width, colour) or None."""
    x0, y0, x1, y1 = box
    if min(x1 - x0, y1 - y0) < 32:
        return None
    lines = [np.median(side_line(plate, box, side, d), axis=0) for d in range(-1, -13, -1)]
    inside = lines[-1]
    off = [np.abs(l - inside).max() > strong for l in lines]
    start = off.index(True) if any(off[:2]) else None
    if start is None:
        return None
    end = next((i for i in range(start, 12) if not off[i]), 12)
    if not 2 <= end - start <= widest or any(off[end:]):
        return None
    colour = lines[(start + end) // 2]
    px = side_line(plate, box, side, -1 - (start + end) // 2, whole=True)
    if (np.abs(px - colour).max(axis=1) <= 10).mean() < 0.85 or \
            np.abs(colour - side_line(plate, box, side, 1).mean(axis=0)).max() <= strong:
        return None
    return end, tuple(float(v) for v in colour)


SIDES = ("left", "top", "right", "bottom")


def border_width(plate, c, side, widest=6):
    """How wide a box's border is on one side: a table's header can have a thicker line under it."""
    width, colour = c.border
    if np.abs(np.array(c.fill.color) - colour).max() < 8:
        return width
    for d in range(width, widest + 1):
        if np.abs(np.median(side_line(plate, c.box, side, -1 - d), axis=0) - colour).max() > 4:
            return d
    return width                    # not a line: the box is this colour there


def sharp_line(plate, c, side, strong=40, widest=4):
    """A bright border's own rows on one side: (faint rows outside them, width, colour) or None.

    A line that does not lie on whole pixels is spread over two or three rows,
    differently on each side. One width and colour for all four sides would
    draw it too heavy on one side and almost lose it on another.
    """
    least = min(c.box[2] - c.box[0], c.box[3] - c.box[1])
    if c.sides.get(side, c.border)[0] not in range(1, widest) or least < 24 or max(c.radius) > 0.25 * least + 1:
        return None                 # no line there, or its middle half is not straight
    lines = [np.median(side_line(plate, c.box, side, -1 - d), axis=0) for d in range(widest + 3)]
    inside, outside = lines[-1], np.median(side_line(plate, c.box, side, 1), axis=0)
    force = [min(np.abs(p - inside).max(), np.abs(p - outside).max()) for p in lines[:widest]]
    if max(force) < strong:
        return None
    keep = [d for d, f in enumerate(force) if f >= 0.5 * max(force)]
    if keep != list(range(keep[0], keep[-1] + 1)) or keep[-1] == widest - 1:
        return None                 # not one line, or a bar
    return keep[0], len(keep), tuple(float(v) for v in np.mean([lines[d] for d in keep], axis=0))


def round_line(plate, c, reach=4):
    """The (width, colour, out) of a line around a very round box, such as a ring, or None.

    No side of it is straight, so a row of pixels beside the box crosses the
    line instead of following it. Here it is measured across, all the way
    round. The line's whole strength counts: one that lies between two rows of
    pixels is as strong as both together. Of the lines that could be drawn, the
    one that comes nearest to the picture counts, `out` pixels outside the box.
    """
    x0, y0, x1, y1 = c.box
    h, w = plate.shape[:2]
    if x0 < reach or y0 < reach or x1 > w - reach or y1 > h - reach:
        return None
    r = max(0.5, float(np.median(c.radius)))
    turns = np.linspace(0, 2 * np.pi, max(32, int(4 * r)), endpoint=False)
    nx, ny = np.cos(turns), np.sin(turns)
    px = np.where(nx < 0, x0 + r, x1 - r) + nx * r - 0.5
    py = np.where(ny < 0, y0 + r, y1 - r) + ny * r - 0.5
    step = 0.25
    across = np.arange(-reach - 2, reach - 1 + step, step)          # from the inside out
    look = cv2.remap(plate.astype(np.float32), (px[:, None] + nx[:, None] * across).astype(np.float32),
                     (py[:, None] + ny[:, None] * across).astype(np.float32), cv2.INTER_LINEAR)
    inside, outside = np.median(look[:, :3], axis=1), np.median(look[:, -3:], axis=1)
    box = np.ones(int(1 / step)) * step
    soft = np.convolve(np.convolve(box, box), (0.5, 0.5))

    def miss(line):
        """How far the box's outline is from the picture with this line drawn."""
        width, colour, out = line
        # A pixel is the average of its area, and it is read between pixels.
        outer, inner = (np.convolve(np.pad(np.clip((across - edge) / step + 0.5, 0, 1), 8, "edge"), soft, "same")
                        [8:-8][None, :, None] for edge in (out, out - width))
        drawn = inside[:, None] * (1 - inner) + np.array(colour) * (inner - outer) + outside[:, None] * outer
        return np.abs(drawn - look).mean() * (1 + 0.2 * width)      # rather thin and strong than wide and pale

    lines = [c.border + (0,)] if c.border else []
    for out in (0, 1, 2):
        over = look - np.where((across < out)[None, :, None], inside[:, None], outside[:, None])
        totals = over.sum(axis=1) * step
        total = np.median(totals, axis=0)
        k = int(np.abs(total).argmax())
        peak = np.percentile(np.abs(over[..., k]).max(axis=1), 90)
        if peak >= 8 and abs(total[k]) >= 0.4 * peak:
            lines += [(n, tuple(float(v) for v in np.clip(np.median(inside + totals / n, axis=0), 0, 255)), out)
                      for n in (1, 2, 3, 4) if abs(total[k]) <= 1.5 * n * peak]
    return min(lines, key=miss, default=None)


def add_lines(plate, roots):
    """Lines that run along one side of a box only.

    A header has a line under it only, and some cards have one thick coloured side.
    They become borders of those sides.
    """
    h, w = plate.shape[:2]

    def visit(c):
        for k in c.children:
            visit(k)
        if c.kind == "line":
            return
        frame = c.parent.box if c.parent else (0, 0, w, h)
        shared = [abs(p - q) <= 2 for p, q in zip(c.box, frame)]
        lines = [k.box for k in c.parent.children if k.kind == "line"] if c.parent else []
        if sum(shared) >= 2 and c.border is None:
            for i, side in enumerate(SIDES):
                rule = None if shared[i] else side_rule(plate, c.box, side)
                if rule and not any(overlap(rule[0], b) > 0.3 for b in lines):
                    beyond = (rule[0][i] - c.box[i]) * (1 if i > 1 else -1)
                    if beyond >= 0:
                        c.sides[side] = (rule[0][2 + i % 2] - rule[0][i % 2], rule[1])
                        c.box = tuple(v if j != i else rule[0][i] for j, v in enumerate(c.box))
                    else:           # the surface goes on past the line
                        c.children.append(Container(rule[0], Fill("solid", rule[1]), kind="line", parent=c))
        # A box that runs out of the picture has no border at the picture's edge.
        if c.border:
            for side, cut in zip(SIDES, (c.box[0] <= 0, c.box[1] <= 0, c.box[2] >= w, c.box[3] >= h)):
                width = 0 if cut else border_width(plate, c, side)
                if width != c.border[0]:
                    c.sides[side] = (width, c.border[1])
        if c.kind == "box" and c.area >= 3000 and not any(shared):
            for side in SIDES:
                bar = accent(plate, c.box, side)
                if bar:
                    c.sides[side] = bar
        least = min(c.box[2] - c.box[0], c.box[3] - c.box[1])
        if c.border and c.kind == "box" and not c.sides and least >= 12 and min(c.radius) > 0.4 * least:
            width, colour, out = round_line(plate, c) or c.border + (0,)
            c.border = width, colour
            c.box = tuple(v + (out if j > 1 else -out) for j, v in enumerate(c.box))
            c.radius = tuple(r + out for r in c.radius)
        if c.border and c.kind == "box":
            for i, side in enumerate(SIDES):
                line = sharp_line(plate, c, side)
                if line:
                    off, width, colour = line
                    c.box = tuple(v if j != i else v + (off if i < 2 else -off) for j, v in enumerate(c.box))
                    c.sides[side] = (width, colour)
    for r in roots:
        visit(r)
    return roots


def whole_cards(plate, roots, tol=4, gap=1):
    """Pieces of one surface that lines divide get the box they are parts of.

    A line from side to side parts the head of a card or of a sidebar from the
    rest, and each part is found alone. Together they fill a rectangle in one
    colour that is not the colour around it: returned are these new boxes. Tiles
    stand apart, if only by 2 pixels, or have round corners where they meet.
    """
    h, w = plate.shape[:2]

    def beside(a, b):
        across = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return max(across) > 8 and min(across) >= -gap

    def like(line, colour):
        return (np.abs(line.reshape(-1, 3).astype(np.float32) - colour).max(axis=1) <= tol).mean() >= 0.9

    def visit(parent, siblings):
        for c in list(siblings):
            visit(c, c.children)
        frame = parent.box if parent else (0, 0, w, h)
        parts = [c for c in siblings if c.kind == "box" and c.fill.kind == "solid" and c.area >= 1000 and c.border is None
                 and (parent is None or np.abs(np.array(c.fill.color) - np.array(parent.fill.color)).max() > tol)]
        while parts:
            group = [parts.pop(0)]
            colour = np.array(group[0].fill.color)
            for c in group:
                more = [k for k in parts if beside(c.box, k.box) and np.abs(np.array(k.fill.color) - colour).max() <= tol]
                group += more
                parts = [k for k in parts if not any(k is m for m in more)]
            if len(group) < 2:
                continue
            box = [f(c.box[i] for c in group) for i, f in enumerate((min, min, max, max))]
            x0, y0, x1, y1 = box
            wide = [c for c in group if c.box[0] <= x0 + 2 and c.box[2] >= x1 - 2]
            tall = [c for c in group if c.box[1] <= y0 + 2 and c.box[3] >= y1 - 2]
            seen = np.zeros((y1 - y0, x1 - x0), bool)
            for a, b, c, d in (c.box for c in group):
                seen[b - y0:d - y0, a - x0:c - x0] = True
            if not wide and not tall or seen.mean() < 0.97 or x1 - x0 < 24 or y1 - y0 < 24:
                continue
            if wide:                        # its margins can go on beside a picture
                while y1 < h and like(plate[y1, x0 + 2:x0 + 8], colour) and like(plate[y1, x1 - 8:x1 - 2], colour):
                    y1 += 1
                while y0 > 0 and like(plate[y0 - 1, x0 + 2:x0 + 8], colour) and like(plate[y0 - 1, x1 - 8:x1 - 2], colour):
                    y0 -= 1
            box = (x0, y0, x1, y1)
            if all(abs(p - q) <= 3 for p, q in zip(box, frame)) or (x1 - x0) * (y1 - y0) > 0.9 * w * h:
                continue
            held = [c for c in siblings if overlap(c.box, box) > 0 and c.box[0] >= x0 - 2 and c.box[1] >= y0 - 2
                    and c.box[2] <= x1 + 2 and c.box[3] <= y1 + 2]
            if any(overlap(c.box, box) > 0.02 and not any(c is k for k in held) for c in siblings):
                continue
            if any(round_inside(c, box) for c in group):
                continue
            joints = {int(v) for c in group for v in (c.box[1], c.box[3]) if y0 + 3 < v < y1 - 3}, \
                {int(v) for c in group for v in (c.box[0], c.box[2]) if x0 + 3 < v < x1 - 3}
            if any(shows_behind(plate, box, v, way) for way in (0, 1) for v in joints[way]):
                continue
            corner = [next((c.radius[i] for c in group if abs(c.box[a] - box[a]) <= 2 and abs(c.box[b] - box[b]) <= 2), 0.0)
                      for i, (a, b) in enumerate(((0, 1), (2, 1), (2, 3), (0, 3)))]
            card = Container(box, Fill("solid", tuple(float(v) for v in colour)), tuple(corner), children=held, parent=parent)
            for c in held:
                c.parent = card
                c.clear = any(c is k for k in group) and np.abs(np.array(c.fill.color) - colour).max() <= 1.5
            siblings[:] = [c for c in siblings if not any(c is k for k in held)] + [card]
            cards.append(card)

    cards = []
    visit(None, roots)
    return cards


def round_inside(c, box, least=2, off=2):
    """Is c round at a corner that is not a corner of box?"""
    return any(r > least and (abs(c.box[a] - box[a]) > off or abs(c.box[b] - box[b]) > off)
               for r, (a, b) in zip(c.radius, ((0, 1), (2, 1), (2, 3), (0, 3))))


def shows_behind(plate, box, at, way, tol=3):
    """Two lines of the surface around box go right through it near `at`: a gap between tiles."""
    if way:
        plate, box = plate.transpose(1, 0, 2), (box[1], box[0], box[3], box[2])
    h, w = plate.shape[:2]
    x0, _, x1, _ = box
    ends = [x for x in (x0 - 3, x1 + 2) if 0 <= x < w]
    rows = range(max(0, at - 5), min(h, at + 5))
    same = [bool(ends) and all(np.abs(np.median(plate[y, x0 + 3:x1 - 3], axis=0) - plate[y, x]).max() <= tol for x in ends)
            for y in rows]
    return any(a and b for a, b in zip(same, same[1:]))


def drop_groups(plate, containers):
    """The outline around tiles that stand close together is no box: (containers without those).

    One that is round at its own corners alone is a card, with lines in the colour of the page.
    """
    def like(a, b):
        return a.kind == b.kind == "box" and a.fill.kind == b.fill.kind == "solid" and \
            np.abs(np.array(a.fill.color) - np.array(b.fill.color)).max() <= 2

    kept = []
    for c in containers:
        x0, y0, x1, y1 = c.box
        tiles = [] if c.border else [k for k in containers if k is not c and like(k, c) and k.area >= 300 and k.area < 0.9 * c.area and
                                     all(p >= q - 1 for p, q in zip(k.box[:2], c.box[:2])) and
                                     all(p <= q + 1 for p, q in zip(k.box[2:], c.box[2:]))]
        seen = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), bool)
        for a, b, d, e in (k.box for k in tiles):
            seen[max(0, b - y0):e - y0, max(0, a - x0):d - x0] = True
        one = min(c.radius) >= 6 and not any(round_inside(k, c.box, 0.4 * min(c.radius), 4) for k in tiles)
        if len(tiles) >= 2 and not one and seen.mean() >= 0.9 and any(
                shows_behind(plate, c.box, int(k.box[i]), way) for k in tiles for way, i in ((0, 3), (1, 2))
                if k.box[i] < c.box[i] - 3):
            continue
        kept.append(c)
    return kept


def close_gaps(plate, containers, gap=6):
    """Stacked strips of the same width that miss each other by a few pixels are joined.

    Not tiles: between those the surface behind them shows, as it does at both ends of the gap.
    """
    h, w = plate.shape[:2]
    big = [c for c in containers if c.area >= 5000]
    for a in big:
        for b in big:
            if a is b:
                continue
            for lo, hi in ((0, 2), (1, 3)):
                cross = 1 - lo
                if abs(a.box[cross] - b.box[cross]) > 2 or abs(a.box[cross + 2] - b.box[cross + 2]) > 2:
                    continue
                if not 0 < b.box[lo] - a.box[hi] <= gap:
                    continue
                x0, y0, x1, y1 = a.box
                strip = (plate[a.box[3]:b.box[1], x0:x1] if lo else plate[y0:y1, a.box[2]:b.box[0]]).reshape(-1, 3)
                colour = np.median(strip, axis=0)
                if lo:
                    ends = [plate[a.box[3]:b.box[1], x] for x in (x0 - 3, x1 + 2) if 0 <= x < w]
                else:
                    ends = [plate[y, a.box[2]:b.box[0]] for y in (y0 - 3, y1 + 2) if 0 <= y < h]
                if len(ends) == 2 and all(np.abs(e - colour).max() <= 3 for e in ends) and \
                        min(np.abs(colour - np.array(c.fill.color)).max() for c in (a, b)) >= 3:
                    continue
                off = [np.abs(colour - np.array(c.fill.color)).max() for c in (a, b)]
                near = a if off[0] <= off[1] else b
                if min(off) <= 12:
                    side = list(near.box)
                    side[hi if near is a else lo] = b.box[lo] if near is a else a.box[hi]
                    near.box = tuple(side)


def outlined(plate, lab, zone=None, limit=6.5, min_area=300):
    """Boxes from closed outlines alone, whatever they hold.

    A box that holds a picture, an icon or a bar of two colours has no flat
    component of its own size, and a small one is all edge. Its outline still
    shows. The box is kept when one surface lines it: a flat or gradient area
    inside, or two flat colours side by side (a progress bar).
    """
    found = []
    frame = plate.shape[0] * plate.shape[1]
    bars = []
    shapes = box_shapes(plate, zone)
    for box, mask, radius in tracks(plate, shapes) + shapes:
        x0, y0, x1, y1 = box
        size = (x1 - x0) * (y1 - y0)
        bar_shaped = mask.shape[1] >= 4 * mask.shape[0]
        if any(overlap(box, b) >= 0.75 or (b[0] - 3 <= x0 and b[1] - 3 <= y0 and
                                           x1 <= b[2] + 3 and y1 <= b[3] + 3) for b in bars):
            continue
        sides = (x0 <= 1, y0 <= 1, x1 >= plate.shape[1] - 1, y1 >= plate.shape[0] - 1)
        if sum(sides) > 1 or size > 0.8 * frame and (any(sides) or not drawn_border(plate, box, max(radius))):
            continue                # the page itself, unless a line is drawn around it
        if any(sides):
            x0, y0, x1, y1 = box = (0 if sides[0] else x0, 0 if sides[1] else y0, plate.shape[1] if sides[2] else x1,
                                    plate.shape[0] if sides[3] else y1)
            radius = tuple(0.0 if sides[a] or sides[b] else r for r, (a, b) in zip(radius, ((0, 1), (2, 1), (2, 3), (0, 3))))
            mask = round_rect_mask(y1 - y0, x1 - x0, radius)
        if size < min_area and not (bar_shaped and size >= min_area / 2):
            continue
        fit = shape_fit(mask)[1] if size < 1600 else 1.0
        if fit < 0.94:
            continue                # part of an icon
        if fit < 0.96 and any(sum(abs(p - q) <= 3 for p, q in zip(box, b)) == 3 and overlap(box, b) < 0.75 for b, _, _ in shapes):
            continue                # one end of a switch, up to its knob
        if reaches_past(plate, box, shapes):
            continue
        around = flat_around(plate, box, mask) if size < 5000 else None
        if around is None and size < 5000 and max(radius) - min(radius) <= 2:
            line = drawn_border(plate, box, max(radius))
            if line:                    # what lies around it begins past its line
                bx0, by0, bx1, by1 = line[0]
                around = flat_around(plate, line[0], round_rect_mask(
                    by1 - by0, bx1 - bx0, tuple(r + x0 - bx0 if r else 0.0 for r in radius)))
        if around is None and size < 5000:
            continue
        depth = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        margin = 2.5 if min(mask.shape) >= 14 else 1.5
        px = plate[y0:y1, x0:x1]
        clean = depth > margin
        if zone is not None and (clean & ~zone[y0:y1, x0:x1]).sum() >= 0.25 * clean.sum():
            clean &= ~zone[y0:y1, x0:x1]
        lining = clean & (depth <= margin + 3)
        # The surface is the largest smooth area along the outline; pixels next
        # to an icon carry its halo.
        smooth = texture(px) <= 3
        ys = ()
        for allowed in (clean & smooth, clean & ~cv2.dilate(rough(px), np.ones((3, 3), np.uint8)).astype(bool)):
            areas, _ = ndi.label(allowed)
            touch = np.bincount(areas[clean & (depth <= margin + 8)], minlength=areas.max() + 1)
            touch[0] = 0
            if touch.max() >= 12:
                ys, xs = np.nonzero(np.isin(areas, np.flatnonzero(touch >= 0.2 * touch.max())))
                break
        if len(ys) < 12:
            continue
        bar = two_tone(px, clean) if bar_shaped and y1 - y0 <= 28 else None
        if bar is None and min(mask.shape) < 8:
            continue
        label = int(np.bincount(lab[y0:y1, x0:x1][ys, xs]).argmax())
        fill, resid = surface_fill(plate, ys + y0, xs + x0, box, limit)
        ly, lx = np.nonzero(lining)
        if resid > limit and size > 0.8 * frame:
            # What a frame around the whole page holds is no single surface. What lies along it may be.
            colour = flat_colour(px[(depth > 6) & (depth <= 12) & clean], 14)
            if colour is not None:
                fill, resid = Fill("solid", tuple(float(v) for v in colour)), 0.0
        some = slice(None, None, max(1, len(ly) // 400))
        own = np.array([fill.colour_at(x + x0, y + y0, box) for y, x in zip(ly[some], lx[some])])
        near = (np.abs(px[ly[some], lx[some]] - own).max(axis=1) <= 14).mean()
        line = drawn_border(plate, box, max(radius)) if bar is None else None
        if line:
            if resid <= limit:
                c = Container(line[0], fill, radius, border=line[1:], label=label, traced=True, settled=True)
                bx0, by0, bx1, by1 = c.box
                if min(radius) > 0.4 * min(mask.shape) and abs((bx1 - bx0) - (by1 - by0)) <= 1:
                    # A circle has no straight side, so its line is measured all the way round.
                    c.radius = (min(bx1 - bx0, by1 - by0) / 2,) * 4
                    ring = round_line(plate, c)
                    if ring and ring[2] == 0:           # one that lies further out has a glow
                        c.border = ring[:2]
                found.append(c)
        elif bar is None:
            if resid > limit:
                continue
            c = Container(box, fill, radius, label=label, traced=True)
            if around is None or np.abs(np.array(fill.color) - around).max() >= 4:
                if near >= (0.8 if fit < 0.96 else 0.6 if len(ys) < 0.45 * clean.sum() else 0.4):
                    found.append(c)
            elif min(mask.shape) >= 12 and min(radius) > 0.4 * min(mask.shape):
                # It has the colour of the page, but there may be a line around it.
                ring = round_line(plate, c)
                deep = np.abs(px[clean & (depth > margin + 3)] - np.array(fill.color)).max(axis=1)
                if ring and np.abs(np.array(ring[1]) - around).max() >= 14 and len(deep) and (deep <= 14).mean() >= 0.8:
                    c.border = ring[:2]
                    found.append(c)
        else:
            split, left, right = bar
            bars.append(box)
            found.append(Container(box, Fill("solid", right), radius, label=label, traced=True))
            found.append(Container((x0, y0, x0 + split, y1), Fill("solid", left), radius, label=label, traced=True))
    return found


def reaches_past(plate, box, shapes, tol=3, step=10):
    """Whether an outline runs past the side of a box that has the other three sides.

    A faint line beside a field can close with the lines above and below it.
    Between the field's side and that line lies what is around the field, open at
    both ends. The head of a card in the colour of the page has lines around it.
    """
    for b, _, _ in shapes:
        off = [abs(p - q) for p, q in zip(box, b)]
        side = int(np.argmax(off))
        if off[side] <= tol or sum(o <= tol for o in off) != 3 or overlap(box, b) < 0.75 or \
                (box[side] < b[side]) != (side < 2):
            continue
        x0, y0, x1, y1 = box
        if side % 2:
            strip = (x0, min(box[side], b[side]), x1, max(box[side], b[side]))
            past = (x0, 2 * box[side] - b[side], x1, box[side]) if side == 1 else (x0, box[side], x1, 2 * box[side] - b[side])
        else:
            strip = (min(box[side], b[side]), y0, max(box[side], b[side]), y1)
            past = (2 * box[side] - b[side], y0, box[side], y1) if side == 0 else (box[side], y0, 2 * box[side] - b[side], y1)
        parts = [plate[max(0, y0):max(0, y1), max(0, x0):max(0, x1)].reshape(-1, 3) for x0, y0, x1, y1 in (strip, past, b)]
        own = [np.median(part, axis=0) if len(part) else None for part in parts]      # nothing is past the picture's edge
        if own[1] is not None and np.abs(own[0] - own[1]).max() < step / 2 and np.abs(own[0] - own[2]).max() >= step \
                and runs_on(plate, strip, side):
            return True
    return False


def runs_on(plate, strip, side, step=3, reach=5):
    """Whether what lies around runs on across both ends of a strip: no line or edge closes it there."""
    x0, y0, x1, y1 = strip
    if side % 2:
        plate, (x0, y0, x1, y1) = plate.transpose(1, 0, 2), (y0, x0, y1, x1)
    quarter = (x1 - x0) // 4
    lines = plate[:, x0 + quarter:x1 - quarter].astype(np.float32)
    inside = np.median(lines[y0:y1].reshape(-1, 3), axis=0)
    return all(np.abs(np.median(lines[max(0, e - reach):e + reach], axis=1) - inside).max() < step for e in (y0, y1))


def set_apart(plate, c, around, least=5, near=6):
    """Whether a box inside another shows an edge of its own on every side."""
    h, w = plate.shape[:2]
    if any(abs(p - q) <= near for p, q in zip(c.box, around)) or min(c.box) < 3 or c.box[2] > w - 3 or c.box[3] > h - 3:
        return False                # a part between two lines, from side to side
    return all(max(np.abs(np.median(side_line(plate, c.box, side, -4), axis=0) -
                          np.median(side_line(plate, c.box, side, d), axis=0)).max() for d in (1, 2)) >= least
               for side in ("top", "bottom", "left", "right"))


def add_outlined(plate, found, shapes, tol=8):
    """Boxes from outlines replace the components that are parts of them."""
    def part(c, s):
        x0, y0, x1, y1 = s.box
        inside = c.box[0] >= x0 - 3 and c.box[1] >= y0 - 3 and c.box[2] <= x1 + 3 and c.box[3] <= y1 + 3
        if not inside or c.area < 0.1 * s.area:
            return False
        cx, cy = (c.box[0] + c.box[2]) / 2, (c.box[1] + c.box[3]) / 2
        there = np.abs(np.array(c.fill.colour_at(cx, cy, c.box)) - s.fill.colour_at(cx, cy, s.box)).max()
        return c.area >= 0.85 * s.area or there <= tol and not set_apart(plate, c, s.box)
    kept = [c for c in found if c.kind != "box" or not any(part(c, s) or halo(plate, c.box, s.box) for s in shapes)]
    return kept + shapes


def halo(plate, box, inner, widest=14, step=8, fade=5):
    """Whether a box is only the shadow around another: a thin rim that fades out."""
    gaps = [inner[0] - box[0], inner[1] - box[1], box[2] - inner[2], box[3] - inner[3]]
    if min(gaps) < 0 or max(gaps) < 3 or max(gaps) > widest or min(box[:2]) < 3 or \
            box[2] + 3 > plate.shape[1] or box[3] + 3 > plate.shape[0]:
        return False
    def change(side, a, b):
        return np.abs(np.median(side_line(plate, box, side, a), axis=0) -
                      np.median(side_line(plate, box, side, b), axis=0)).max()
    sides = ("left", "top", "right", "bottom")
    return (max(change(side, 1, -2) for side in sides) <= step and
            max(change(side, -1, -gap) for side, gap in zip(sides, gaps) if gap) >= fade)


def two_tone(px, clean):
    """Where a bar changes from one flat colour to another: (column, left, right)."""
    cols = [i for i in range(px.shape[1]) if clean[:, i].any()]
    if len(cols) < 12:
        return None
    line = np.array([np.median(px[clean[:, i], i], axis=0) for i in cols], np.float32)
    steps = np.abs(line[4:] - line[:-4]).max(axis=1)
    k = int(steps.argmax()) + 2
    sides = [flat_colour(line[:max(0, k - 2)], 25), flat_colour(line[k + 3:], 25)]
    if len(line) - k < 12 or any(s is None for s in sides):
        sides = [flat_colour(part, 25) if len(part) >= 12 else (np.median(part, axis=0) if len(part) >= 3 else None)
                 for part in (line[:max(0, k - 2)], line[k + 3:])]
    if any(s is None for s in sides) or np.abs(sides[0] - sides[1]).max() < 25:
        return None
    return cols[k], *(tuple(float(v) for v in s) for s in sides)


def strips(plate, filled, sub, corner, zone=None, label=0, limit=None, least=300):
    """The rectangles that make up a component, each with a fill of its own.

    With a `limit`, those that no fill comes within `limit` of are left out.
    """
    x0, y0 = corner
    found = []
    for bx0, by0, bx1, by1 in rectangles(filled):
        ys, xs = np.nonzero(sub[by0:by1, bx0:bx1])
        if len(xs) < least:
            continue
        box = (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)
        ys, xs = ys + box[1], xs + box[0]
        if zone is not None:
            ys, xs = clear_of(zone, ys, xs)
        fill, resid = fit_fill(plate, ys, xs, box)
        if limit is None or resid <= limit:
            found.append(Container(box, fill, kind="region", label=label))
    return found


def darkening(light, span=5, least=3.5):
    """Where a box may begin: what lies to the left gets darker towards it, then there is a step.

    That is a soft shadow, seen from outside. It shows a box of any colour, also a
    white one on white.
    """
    h, w = light.shape
    step = np.diff(light, axis=1, prepend=light[:, :1])
    before = np.stack([np.pad(step, ((0, 0), (k, 0)))[:, :w] for k in range(1, span + 1)])
    found = (before <= 0.4).all(axis=0) & (before >= -5).all(axis=0) & (before.sum(axis=0) <= -least) & \
        (np.abs(step) >= np.maximum(5, 1.8 * np.abs(before[0]) + 2))
    found[:, :span + 1] = False
    return found


def straight(mask, least, gap=6):
    """The upright lines in a mask: (x, top, bottom)."""
    found = []
    for x in np.flatnonzero(mask.any(axis=0)):
        ys = np.flatnonzero(mask[:, x])
        cut = np.flatnonzero(np.diff(ys) > gap + 1)
        for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(ys) - 1]):
            if b - a + 1 >= max(least, 0.8 * (ys[b] - ys[a] + 1)):
                found.append((int(x), int(ys[a]), int(ys[b]) + 1))
    return found


def shadowed(plate, round_most=40):
    """Boxes that show by the soft shadow around them: (box, radius)."""
    light = plate.astype(np.float32).mean(axis=2)
    h, w = light.shape
    left, right = straight(darkening(light), 4), straight(darkening(light[:, ::-1]), 4)
    top, bottom = straight(darkening(light.T), 8), straight(darkening(light[::-1].T), 8)
    right = [(w - x, a, b) for x, a, b in right]
    bottom = [(h - y, a, b) for y, a, b in bottom]

    def ends(gap, r):
        return -3 <= gap <= max(3, 1.6 * r + 4)

    found = []
    for x0, a, b in left:
        for x1, c, d in sorted(right):
            if x1 - x0 < 16 or abs(a - c) > 6 or abs(b - d) > 6:
                continue
            low = [(y, x0 - p, x1 - q) for y, p, q in bottom if -2 <= p - x0 <= round_most and -2 <= x1 - q <= round_most]
            low = [(y, max(-p, q, 0)) for y, p, q in low if abs(p + q) <= 8 and ends(y - max(b, d), max(-p, q))]
            if min(b, d) >= h - 1:
                low = [(h, 0)]              # it runs out of the picture
            if not low:
                continue
            y1, r = min(low)
            high = [y for y, p, q in top if ends(min(a, c) - y, max(r, p - x0)) and min(q, x1) - max(p, x0) >= 0.6 * (x1 - x0 - 2 * r)]
            if high:
                y0 = min(high)
            else:                           # its shadow falls downwards, so its top is only an edge
                lo, hi = max(1, min(a, c) - int(1.6 * r) - 4), min(a, c) + 3
                quarter = (x1 - x0) // 4
                rows = np.median(light[lo - 1:hi, x0 + quarter:x1 - quarter], axis=1)
                steps = [lo + int(i) for i in np.flatnonzero(np.abs(np.diff(rows)) >= 3)]
                y0 = next((y for y in steps if reaches_sides(light, x0, x1, y, r)), None)
                if y0 is None and steps:    # what shows is only the edge of something in the box
                    y0 = above(light, x0, y1, steps[0], min(a, c))
                if y0 is None:
                    continue
            if y1 - y0 >= 12:
                found.append(((x0, y0, x1, y1), r))
            break
    return found


def reaches_sides(light, x0, x1, y, r):
    """Is what begins at row y as wide as the box, and not a tile or a picture inside it?"""
    low = min(y + max(r, 4) + 2, light.shape[0] - 3)
    quarter = (x1 - x0) // 4
    middle = np.median(light[y + 1:y + 4, x0 + quarter:x1 - quarter])
    return all(abs(np.median(light[low:low + 3, a:b]) - middle) <= 3 for a, b in ((x0 + 2, x0 + 6), (x1 - 6, x1 - 2)))


def above(light, x0, y1, y, most, widest=48):
    """Where a box in the colour of the page begins, whose first content begins at row y, or None.

    Its top can't be seen. Mostly the content is as far from it as from the box's side.
    """
    own = np.median(light[(y + y1) // 2, x0 + 2:x0 + 6])
    row = np.abs(light[min(y + 12, y1 - 1), x0 + 2:x0 + widest] - own) >= 3
    margin = 2 + int(row.argmax())
    top = min(y - margin, most)
    if not row.any() or top < 1 or np.abs(np.median(light[top - 1:y - 1, x0 + margin:x0 + margin + 24]) - own) > 1.5:
        return None
    return top


def sharpest(light, box, side, a, b):
    """The place between a and b, or next to them, with the clearest step along one side of box."""
    lines = light.T if side % 2 == 0 else light
    lo, hi = (box[1], box[3]) if side % 2 == 0 else (box[0], box[2])
    part = lines[:, lo + (hi - lo) // 4:hi - (hi - lo) // 4]
    places = [y for y in range(int(min(a, b)) - 1, int(max(a, b)) + 2) if 1 <= y < len(part)]
    if not places or b in (0, len(part)):
        return b
    return max(places, key=lambda y: (np.median(np.abs(part[y] - part[y - 1])), y == b))


def add_shadowed(plate, found, shapes, most=14):
    """Boxes known by their shadow correct those found together with it, and are added where there is none."""
    light = plate.astype(np.float32).mean(axis=2)
    for box, r in shapes:
        x0, y0, x1, y1 = box
        inner = plate[y0:y1, x0:x1].reshape(-1, 3)[round_rect_mask(y1 - y0, x1 - x0, (r,) * 4).ravel()]
        colour = np.median(inner, axis=0)
        plain = (np.abs(inner - colour).max(axis=1) <= 12).mean() >= 0.5
        # What fills most of a small card can be a tile in it. Along its sides the card shows itself.
        rows = slice(y0 + (y1 - y0) // 4, y1 - (y1 - y0) // 4)
        sides = np.concatenate([plate[rows, x0 + 2:x0 + 5], plate[rows, x1 - 5:x1 - 2]]).reshape(-1, 3)
        side = np.median(sides, axis=0)
        if np.abs(side - colour).max() > 4 and (np.abs(sides - side).max(axis=1) <= 4).mean() >= 0.9:
            colour, plain = side, True
        near = [c for c in found if c.kind == "box" and overlap(c.box, box) >= 0.6 and
                all(abs(p - q) <= most for p, q in zip(c.box, box)) and
                not (plain and all(p >= q + 2 for p, q in zip(c.box[:2], box[:2])) and all(p <= q - 2 for p, q in zip(c.box[2:], box[2:]))
                     and np.abs(np.array(c.fill.color) - colour).max() > 4)]
        if near:
            c = max(near, key=lambda c: overlap(c.box, box))
            if c.settled:
                continue                    # a line is drawn around it
            # A side found twice lies where the step is sharpest: a hard line in the shadow has a step of its own.
            box = tuple(sharpest(light, box, i, p, q) for i, (p, q) in enumerate(zip(c.box, box)))
            if any(abs(p - q) > 1 for p, q in zip(c.box, box)):
                c.radius = (float(r),) * 4
                if plain and np.abs(np.array(c.fill.color) - colour).max() > 4:
                    c.fill = Fill("solid", tuple(float(v) for v in colour))      # that was the shadow's
        elif any(c.kind == "box" and c.area >= (x1 - x0) * (y1 - y0) and
                 sum(abs(p - q) <= 3 for p, q in zip(c.box, box)) >= 3 for c in found):
            continue                        # the box was found, and this is something in it
        elif plain:
            c = Container(box, Fill("solid", tuple(float(v) for v in colour)), (float(r),) * 4)
            found.append(c)
        else:
            continue
        c.box, c.traced, c.settled, c.cast = box, True, True, True
        for k in found:                     # its parts don't reach past it
            if k is not c and overlap(k.box, box) > 0 and k.area < c.area and \
                    all(p >= q - 4 for p, q in zip(k.box[:2], box[:2])) and all(p <= q + 4 for p, q in zip(k.box[2:], box[2:])):
                k.box = tuple(f(p, q) for f, p, q in zip((max, max, min, min), k.box, box))
    return found


def find_containers(plate, lab, zone=None, min_area=300, min_rect=0.75, max_resid=4.5):
    """Flat components become boxes; flat non-rectangular ones become strips.

    Returns the boxes, the largest component's fill, and every large one's.
    """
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
        # Trimmed to one arm, an L of header and sidebar would lose the other.
        whole = area < 5000 or shape_iou >= 0.94 or sub[ty0:ty1, tx0:tx1].sum() >= 0.75 * area
        if zone is not None:
            ys, xs = clear_of(zone, ys, xs)
        fill, resid = surface_fill(plate, ys, xs, (x0, y0, x1, y1), max_resid)
        if resid > (max_resid if area < 20000 else max_resid + 2):
            # A header and sidebar can run on into the dark part of a photo.
            # No one fill fits all of that, but the strips still fit theirs.
            if area >= 100000:
                for c in strips(plate, filled, sub, (x0, y0), zone, index, max_resid + 2, 20000):
                    sides = [abs(p - q) <= 4 for p, q in zip(c.box, (0, 0, plate.shape[1], plate.shape[0]))]
                    narrow = min((c.box[2] - c.box[0]) / plate.shape[1], (c.box[3] - c.box[1]) / plate.shape[0])
                    if sum(sides) >= 2 and narrow <= 0.3:
                        found.append(c)
            continue
        if area > best_area:
            best_area, background = area, fill
        if area >= 2000:
            surfaces.append(fill)
        if whole and rect >= min_rect and min(tx1 - tx0, ty1 - ty0) >= 6:
            if (tx0, ty0, tx1, ty1) != (0, 0, closed.shape[1], closed.shape[0]):
                closed = closed[ty0:ty1, tx0:tx1]
                x0, y0, x1, y1 = x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1
            h, w = plate.shape[:2]
            radius = list(shape_radius if shape_iou >= 0.94 else corner_radius(closed))
            touch = (x0 == 0 or y0 == 0, x1 == w or y0 == 0, x1 == w or y1 == h, x0 == 0 or y1 == h)
            radius = tuple(0.0 if t or r < 1.5 else r + 1 for r, t in zip(radius, touch))
            box = (max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 1), min(h, y1 + 1))
            if area < 5000 and flat_around(plate, box, np.ones((box[3] - box[1], box[2] - box[0]), bool)) is None:
                continue            # a smooth patch of a photo or a fade
            found.append(Container(box, fill, radius, label=index))
        elif area >= 5000:
            found += strips(plate, filled, sub, (x0, y0), label=index, least=min_area)
    found = add_outlined(plate, found, outlined(plate, lab, zone))
    found = add_shadowed(plate, found, shadowed(plate))
    frame = plate.shape[1] * plate.shape[0]
    found = [c for c in found if c.area < 0.98 * frame]
    return found, background, surfaces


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


def settle_box(plate, c, least=4):
    """Move each side of a traced box to the last line of pixels that shows it."""
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = c.box
    if min(x1 - x0, y1 - y0) < 9:
        return

    def middle(line):
        """Of a side that is all curve, only the part where it is not a pixel away yet."""
        r = min(c.radius)
        keep = max(2, int(r ** 0.5))
        return line if r < 0.45 * min(x1 - x0, y1 - y0) or len(line) <= 2 * keep or x1 - x0 != y1 - y0 else \
            line[len(line) // 2 - keep:(len(line) + 1) // 2 + keep]

    room = {"top": y0, "bottom": h - y1, "left": x0, "right": w - x1}
    move = dict.fromkeys(room, 0)
    for side in room:
        if room[side] < 4:
            continue
        lines = {d: np.median(middle(side_line(plate, c.box, side, d)), axis=0) for d in range(-5, 4)}
        inside = lines[-4]
        crisp = np.abs(lines[-5] - inside).max() <= 2 and np.abs(lines[2] - lines[3]).max() <= 2 and \
            np.abs(lines[-3] - inside).max() <= 2
        outside = lines[2] if crisp else lines[1]
        step = outside - inside
        if np.abs(step).max() < (2 if crisp else least):
            continue
        if crisp:
            # A sharp drawing: a line that is a blend of the two is partly the
            # box's. A line of another colour is a border or what lies around.
            move[side] = -2
            for d in range(-2, 2):
                if np.abs(lines[d] - inside).max() <= 0.2 * np.abs(step).max():
                    move[side] = d + 1          # its own colour, or nearly
                    continue
                share = float((lines[d] - inside) @ step / (step @ step))
                if share > 0.9 or np.abs(lines[d] - inside - share * step).max() > max(3, 0.08 * np.abs(step).max()):
                    break
                move[side] = d + 1
        else:
            def own(d):
                return np.abs(lines[d] - inside).max() < np.abs(lines[d] - outside).max()
            move[side] = 1 if own(0) else 0 if own(-1) else -1
    c.box = (x0 - move["left"], y0 - move["top"], x1 + move["right"], y1 + move["bottom"])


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
        if c.label:             # 0 is the pixels of edges, which nobody owns
            lookup[c.label] = i
    return lookup[lab]


def blockers(c, containers, owner, page=None):
    """Pixels that stop c's shadow profiles: other containers, not its ancestors.

    A strip in the page's own colour is the page, whatever found it.
    """
    allowed = [-1, containers.index(c)]
    if page is not None and page.kind == "solid" and c.parent is None:
        allowed += [i for i, k in enumerate(containers) if k is not c and k.fill.kind == "solid" and k.border is None
                    and k.area > c.area and np.abs(np.array(k.fill.color) - np.array(page.color)).max() <= 1.5]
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
        if len(prof) > 3 and fades(prof):
            continue
        if np.abs(ring - fill).max() > 8 and np.abs(ring - outside).max() > 8 and (ring - fill) @ (ring - outside) > 0:
            hits.append(ring)
    if len(hits) >= 3 and np.ptp(np.array(hits), axis=0).max() <= 20:
        x0, y0, x1, y1 = c.box
        c.box = (x0 - 1, y0 - 1, x1 + 1, y1 + 1)
        c.border = (1, tuple(np.median(hits, axis=0)))
        c.radius = tuple(r + 1 if r else 0.0 for r in c.radius)


def fit_shadow(plate, c, owned, outside, busy=None, flat_ground=False):
    """Fit one CSS box-shadow to the side profiles with an erf model.

    For a box much larger than the blur, a shadow's opacity at distance d
    outside a side is alpha * Phi((offset - d) / sigma) with sigma = blur / 2,
    as browsers implement box-shadow blur. The colour term is solved by least
    squares for every grid point of (x, y, blur).
    """
    if min(c.box[2] - c.box[0], c.box[3] - c.box[1]) < 20 and not c.cast:
        return                      # the halo of a small drawing, not a shadow
    profiles = side_profiles(plate, c.box, owned, busy=busy)
    if len(profiles) < (1 if flat_ground else 2):
        return
    # Outward from a box its shadow only fades. Once the surface has stopped
    # getting lighter, later changes have another cause: a neighbour's shadow,
    # a line in a header.
    base = np.array(outside, dtype=np.float64)
    data, deepest = {}, 0.0
    for s, p in profiles.items():
        light = p.mean(axis=1)
        peak = int(light[:3].argmin())
        while peak < len(p) - 1 and light[peak + 1:peak + 5].max() >= light[peak] + 1:
            peak += 1
        if flat_ground:
            # The surface's colour is known, so a shadow that runs into the
            # next box's shadow still says how dark it is up to there.
            data[s] = np.minimum(p[:peak + 1] - base, 0)
            if np.abs(p[peak] - base).max() <= 2:
                data[s] = np.vstack([data[s], np.zeros((len(p) - peak - 1, 3))])
            continue
        data[s] = np.where(np.arange(len(p))[:, None] < peak, np.minimum(p - p[peak], 0), 0)
        if data[s].min() < deepest:         # the surface that the shadow shows on
            deepest, base = data[s].min(), p[peak]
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
    if best is None or best[0] > (0.7 if len(data) > 1 else 0.2) * null:
        return
    _, x, y, blur, k = best
    if k.mean() >= 0:
        return                      # only darkening shadows; glows are not modelled
    alpha = 0.0
    for kc, oc in zip(k, base):
        alpha = max(alpha, -kc / max(oc, 1) if kc < 0 else kc / max(255 - oc, 1))
    if alpha < 0.01 or alpha > 0.85 or (blur <= 2 and (alpha > 0.4 or len(data) < 2)):
        return                      # a sharp dark rim is a line, not a shadow
    alpha = min(alpha, 1.0)
    # The sides that were measured must show it: a large offset can put all of
    # a shadow under the one side that could not be.
    offs = {"top": -y, "bottom": y, "left": -x, "right": x}
    seen = max(ndtr((offs[s] - 0.5) / max(blur / 2, 0.35)) for s in data)
    if seen * np.abs(k).max() < 3:
        return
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


def shared_sides(c, parent, tol=2):
    """Which of a box's sides (left, top, right, bottom) lie on its parent's."""
    return [abs(p - q) <= tol for p, q in zip(c.box, parent.box)]


def flatten_surfaces(plate, containers, min_area=20000):
    """A large surface that is mostly one flat colour gets that colour.

    Shadows of the cards on it, or a header in another colour, otherwise bend
    its fill into a gradient that the page doesn't have.
    """
    for c in containers:
        if c.area < min_area or not (c.children or c.fill.kind == "solid"):
            continue
        x0, y0, x1, y1 = c.box
        free = np.ones((y1 - y0, x1 - x0), bool)
        for k in c.children:
            kx0, ky0, kx1, ky1 = k.box
            free[max(0, ky0 - y0 - 2):max(0, ky1 - y0 + 2), max(0, kx0 - x0 - 2):max(0, kx1 - x0 + 2)] = False
        colour = flat_colour(plate[y0:y1, x0:x1][free], 2, 0.6) if free.any() else None
        if colour is not None:
            c.fill = Fill("solid", tuple(float(v) for v in colour))


def settle_borders(plate, roots):
    """A border belongs to one box.

    A header, or a row of a table, shares sides with its card, and the outline
    of each runs along the same line. The card keeps it. What is left of the
    part's own outline is the line between it and the next part.
    """
    def visit(c):
        lines, kept = [], []
        for k in list(c.children):
            sides = shared_sides(k, c)
            if k.kind != "box" or c.kind != "box" or sum(sides) < 2 or not (sides[0] and sides[2] or sides[1] and sides[3]):
                kept.append(k)
                continue
            if c.border is None and k.border and sum(sides) == 3:
                c.border = k.border
                c.box = tuple(f(p, q) if s else p for p, q, s, f in zip(c.box, k.box, sides, (min, min, max, max)))
            k.shadow = None
            if c.border is None or (k.border and np.abs(np.array(k.border[1]) - np.array(c.border[1])).max() > 12):
                kept.append(k)
                continue
            wide = c.border[0]
            inner = tuple(q + (wide if i < 2 else -wide) if s else p for i, (p, q, s) in enumerate(zip(k.box, c.box, sides)))
            if k.border:
                x0, y0, x1, y1 = inner
                w = k.border[0]
                rims = ((x0, y0, x0 + w, y1), (x0, y0, x1, y0 + w), (x1 - w, y0, x1, y1), (x0, y1 - w, x1, y1))
                for r, s in zip(rims, sides):
                    if not s:
                        rx0, ry0, rx1, ry1 = (int(v) for v in r)
                        px = plate[max(0, ry0):ry1, max(0, rx0):rx1].reshape(-1, 3)
                        lines.append((r, np.median(px, axis=0) if len(px) else k.border[1]))
            k.box, k.border = inner, None
            k.radius = tuple(max(0.0, r - wide) for r in k.radius)
            here = c.fill.colour_at((inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2, c.box)
            if k.fill.kind == "solid" and np.abs(np.array(k.fill.color) - here).max() <= 2:
                kept += k.children
            else:
                kept.append(k)
        done = []
        for box, colour in lines:
            if not any(max(abs(p - q) for p, q in zip(box, d)) <= 1 for d in done):
                done.append(box)
                kept.append(Container(box, Fill("solid", tuple(float(v) for v in colour)), kind="line", label=c.label))
        c.children = kept
        for k in kept:
            k.parent = c
            visit(k)
    for r in roots:
        visit(r)
    return roots


def settle_families(plate, roots, tol=8):
    """A box in two parts is the whole in one part's colour, with the other on it.

    A card with a header, or a button with an icon's half, can come out as a
    whole box and a box for each part. The whole is then hidden under them, or
    painted in a gradient with a step where the parts meet. The larger part's
    colour goes to the whole, and only the smaller part stays a box.
    """
    def visit(c):
        for big in sorted(c.children, key=lambda k: -k.area):
            if c.kind != "box" or big.kind != "box" or big.area < 0.5 * c.area:
                break
            sides = shared_sides(big, c)
            if sum(sides) != 3:
                continue
            x0, y0, x1, y1 = c.box
            bx0, by0, bx1, by1 = big.box
            rest = ((x0, y0, bx0, y1), (x0, y0, x1, by0), (bx1, y0, x1, y1), (x0, by1, x1, y1))[sides.index(False)]
            middle = ((bx0 + bx1) / 2, (by0 + by1) / 2)
            far = ((rest[0] + rest[2]) / 2, (rest[1] + rest[3]) / 2)
            here = np.array(big.fill.colour_at(*middle, big.box))
            if np.abs(here - np.array(c.fill.colour_at(*middle, c.box))).max() > tol:
                continue
            others = [k for k in c.children if k is not big]
            there = c.fill.colour_at(*far, c.box)
            part = next((k for k in others if overlap(k.box, rest) >= 0.75), None)
            if part is None and np.abs(np.array(there) - here).max() >= 4 and min(rest[2] - rest[0], rest[3] - rest[1]) >= 8:
                corners = ((0, 1), (2, 1), (2, 3), (0, 3))
                own = [abs(p - q) <= 2 for p, q in zip(rest, c.box)]
                part = Container(rest, Fill("solid", there), traced=big.traced, parent=c, label=c.label,
                                 radius=tuple(r if own[a] and own[b] else 0.0 for r, (a, b) in zip(c.radius, corners)))
                others.append(part)
            if part is not None:
                part.shadow = None
            c.fill = big.fill if big.fill.kind == "solid" else Fill("solid", tuple(float(v) for v in here))
            # In its own colour, a last line that the parts did not have shows.
            for i, side in enumerate(SIDES):
                room = (c.box[0], c.box[1], plate.shape[1] - c.box[2], plate.shape[0] - c.box[3])[i]
                if room < 3:
                    continue
                last, beyond = (np.median(side_line(plate, c.box, side, d), axis=0) for d in (0, 2))
                if np.abs(last - here).max() <= 4 < np.abs(beyond - here).max():
                    c.box = tuple(v + (0 if j != i else 1 if i > 1 else -1) for j, v in enumerate(c.box))
            c.children = others + big.children
            for k in c.children:
                k.parent = c
            break
        for k in c.children:
            visit(k)
    for r in roots:
        visit(r)
    return roots


def prune_redundant(roots, tol=1.5):
    """Drop plain child boxes painted in their parent's own colour."""
    def visit(c):
        keep = []
        for ch in c.children:
            visit(ch)
            x0, y0, x1, y1 = ch.box
            here = c.fill.colour_at((x0 + x1) / 2, (y0 + y1) / 2, c.box)
            plain = ch.kind == "box" and not ch.children and ch.border is None and ch.shadow is None
            # A circle in the colour around it is the inside of a ring, which
            # the ring's picture brings along.
            circle = abs((x1 - x0) - (y1 - y0)) <= 2 and min(ch.radius) >= 0.4 * (x1 - x0)
            if plain and np.abs(np.array(ch.fill.color) - here).max() <= (6 if circle else tol if not ch.traced else 4 if ch.area < 3000 else 1):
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
    # The page itself may have been found as a region. Its pixels count too,
    # or the dark part of a photo can outvote what little page is left.
    page = max((c for c in containers if c.children and (c.kind == "region" or c.area >= 0.4 * h * w and not max(c.radius))), default=None,
               key=lambda c: sum(ch.area for ch in c.children))
    for c in containers:
        if c is page:
            continue
        x0, y0, x1, y1 = c.box
        free[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    px = plate[free].astype(np.float32)
    if len(px) < 500 or not surfaces:
        return None
    if len(px) > 50000:
        px = px[np.random.default_rng(0).choice(len(px), 50000, replace=False)]
    best, best_err = None, None
    for fill in surfaces + ([page.fill] if page is not None and page.fill.kind == "solid" else []):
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


def analyze_plate(plate, glyphs=None, sides=None):
    zone = text_zone(glyphs, sides=sides)
    lab = components(plate, zone)
    containers, background, surfaces = find_containers(plate, lab, zone)
    busy = texture(plate)
    h, w = plate.shape[:2]
    rooms = []
    for c in containers:
        x0, y0, x1, y1 = c.box
        edge = x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h
        if c.kind == "region" or (edge and c.area >= 5000 and not c.traced):
            others = np.zeros(plate.shape[:2], bool)
            room = (0, 0, w, h)
            base = np.array(c.fill.color)
            for o in containers:
                # Smaller pieces of the same surface (a strip cut off by the
                # search box) do not block; everything else does.
                same = not o.traced and o.area < c.area and np.abs(np.array(o.fill.color) - base).max() <= 12
                # So does a strip that is another surface, such as the header
                # above the page; the arms of one L may grow over each other.
                if o.kind == "region" and (o.label == c.label or np.abs(np.array(o.fill.color) - base).max() < 5):
                    continue
                if o is not c and not same:
                    ox0, oy0, ox1, oy1 = o.box
                    if o.traced and ox0 <= x0 + 1 and oy0 <= y0 + 1 and x1 - 1 <= ox1 and y1 - 1 <= oy1:
                        # The strip lies in this box, so it may not leave it.
                        line = o.border[0] if o.border else 0
                        ox0, oy0, ox1, oy1 = ox0 + line, oy0 + line, ox1 - line, oy1 - line
                        inside = np.zeros_like(others)
                        inside[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = True
                        others |= ~inside
                        room = (max(room[0], ox0), max(room[1], oy0), min(room[2], ox1), min(room[3], oy1))
                        continue
                    others[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = True
            others = cv2.dilate(others.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            grow(plate, c, busy, others)
            rooms.append((c, room))
            c.box = tuple(f(a, b) for f, a, b in zip((max, max, min, min), c.box, room))
            refit_fill(plate, c, busy, others)
            gx0, gy0, gx1, gy1 = c.box
            touch = (gx0 <= 0 or gy0 <= 0, gx1 >= w or gy0 <= 0, gx1 >= w or gy1 >= h, gx0 <= 0 or gy1 >= h)
            c.radius = tuple(0.0 if t else r for r, t in zip(c.radius, touch))
    for c in containers:
        if not c.settled:
            (settle_box if c.traced else snap_box)(plate, c)
    containers = drop_groups(plate, dedupe(containers))
    close_gaps(plate, containers)
    for c, room in rooms:
        c.box = tuple(f(a, b) for f, a, b in zip((max, max, min, min), c.box, room))
    owner = owner_map(lab, containers)
    roots = nest(containers)
    flatten_surfaces(plate, containers)
    page = body_background(plate, containers, busy, surfaces)
    for c in containers:
        c.radius = regularize(c.radius)
        if c.kind != "box":
            continue
        if c.border is None:
            measure_radius(plate, c)
            c.radius = regularize(c.radius)
        else:
            c.radius = square_corners(plate, c)
        x0, y0, x1, y1 = c.box
        h, w = plate.shape[:2]
        win = (max(0, y0 - 40), min(h, y1 + 40), max(0, x0 - 40), min(w, x1 + 40))
        owned = np.zeros((h, w), bool)
        owned[win[0]:win[1], win[2]:win[3]] = blockers(
            c, containers, owner[win[0]:win[1], win[2]:win[3]], page)
        if c.border is None:
            fit_border(plate, c, owned)
        find_shadow(plate, c, owned, page, background, busy)
    prune_redundant(settle_borders(plate, settle_families(plate, roots)))
    add_lines(plate, roots)
    for c in whole_cards(plate, roots):
        for k in c.children:
            if k.clear:                     # what it seemed to cast, the whole box casts
                k.shadow = None
        owned = np.zeros(plate.shape[:2], bool)
        for k in c.parent.children if c.parent else roots:
            if k is not c:
                owned[max(0, k.box[1]):k.box[3], max(0, k.box[0]):k.box[2]] = True
        find_shadow(plate, c, owned, page, background, busy)
    return roots, page or background, lab


def find_shadow(plate, c, owned, page, background, busy):
    outside = ring_colour(plate, c.box, owned, busy=busy)
    if outside is None:
        outside = next((f.color for f in (c.parent and c.parent.fill, page, background) if f),
                       tuple(np.median(plate[::4, ::4].reshape(-1, 3), axis=0)))
    ground = c.parent.fill if c.parent else page
    flat = ground is not None and ground.kind == "solid"
    fit_shadow(plate, c, owned, ground.color if flat else outside, busy, flat)


def photos(plate, roots, raster_boxes, least=(120, 100), noisy=0.25):
    """Photos of which only pieces were found: (box, radius).

    Every pixel of a photo differs a little from the next, and those of a drawn
    surface don't. So a rectangle of such pixels is one photo, also where some of
    it is smooth or lies under a box. That tells nothing in a picture that is noisy
    all over.
    """
    h, w = plate.shape[:2]
    f = plate.astype(np.int16)
    along, down = np.zeros((h, w), bool), np.zeros((h, w), bool)
    along[:, 1:] = (f[:, 1:] != f[:, :-1]).any(axis=2)
    down[1:] = (f[1:] != f[:-1]).any(axis=2)
    dense = cv2.blur((along | down).astype(np.float32), (15, 15)) > 0.5
    # An outline all around says most of it; without one, more must be known to be a picture.
    shapes = [(box, radius, 0.05) for box, mask, radius in box_shapes(plate)
              if box[2] - box[0] >= least[0] and box[3] - box[1] >= least[1] and
              dense[box[1]:box[3], box[0]:box[2]][mask].mean() >= 0.97]
    everything, stack = [], list(roots)
    while stack:
        everything.append(stack.pop())
        stack += everything[-1].children
    whole = np.ones((41, 41), np.uint8)
    rest = cv2.morphologyEx(cv2.morphologyEx(np.pad(dense.astype(np.uint8), 41, mode="edge"), cv2.MORPH_CLOSE, whole),
                            cv2.MORPH_OPEN, whole)[41:-41, 41:-41]
    lab, _ = ndi.label(rest)
    for i, (ys, xs) in enumerate(ndi.find_objects(lab), start=1):
        x0, y0, x1, y1 = xs.start, ys.start, xs.stop, ys.stop
        if x1 - x0 < least[0] or y1 - y0 < least[1]:
            continue
        # The first row past the photo differs from the photo's last one, but not within itself.
        for _ in range(2):
            y1 -= bool(along[y1 - 1, x0:x1].mean() < 0.5 * along[y1 - 6, x0:x1].mean())
            x1 -= bool(down[y0:y1, x1 - 1].mean() < 0.5 * down[y0:y1, x1 - 6].mean())
        if x1 - x0 < least[0] or y1 - y0 < least[1]:
            continue
        box = (x0, y0, x1, y1)
        under = np.zeros((h, w), bool)          # what a box on the photo hides of it
        for c in everything:
            if c.traced and c.kind == "box" and c.area < 0.5 * (x1 - x0) * (y1 - y0):
                under[max(0, c.box[1]):c.box[3], max(0, c.box[0]):c.box[2]] = True
        part, hidden = lab[y0:y1, x0:x1] == i, under[y0:y1, x0:x1]
        filled = (part | hidden).mean()
        if hidden.mean() <= 0.4 and filled >= 0.85 and not parted(plate, box, under) and \
                (filled >= 0.98 or edges_show(plate, box, under)):
            shapes.append((box, (0.0,) * 4, 0.15))
    found = []
    for box, radius, share in shapes:
        x0, y0, x1, y1 = box
        size = (x1 - x0) * (y1 - y0)
        if size > 0.8 * h * w or any(overlap(box, b) > 0 for b, _ in found) or \
                any(overlap(box, c.box) >= 0.9 for c in everything) or any(overlap(box, b) >= 0.9 for b in raster_boxes) or \
                any(runs_under(plate, c, box) for c in everything):
            continue
        around = np.ones((h, w), bool)
        around[y0:y1, x0:x1] = False
        pieces = np.zeros((y1 - y0, x1 - x0), bool)
        for a, b, c, d in raster_boxes:
            pieces[max(0, b - y0):max(0, d - y0), max(0, a - x0):max(0, c - x0)] = True
        if dense[around].mean() <= noisy and pieces.mean() >= share:
            even = min(radius) >= 8 and max(radius) - min(radius) <= max(2.0, 0.25 * max(radius))
            found.append((box, radius if even else (0.0,) * 4))
    return found


def runs_under(plate, c, box, near=3):
    """Does the edge of c run under the photo? One picture would then be painted before c, and hidden by it.

    A card that lies half on the photo shows its own colour there.
    """
    x0, y0, x1, y1 = (int(f(p, q)) for f, p, q in zip((max, max, min, min), c.box, box))
    out = [p < q - near for p, q in zip(c.box[:2], box[:2])] + [p > q + near for p, q in zip(c.box[2:], box[2:])]
    holds = all(p <= q + near for p, q in zip(c.box[:2], box[:2])) and all(p >= q - near for p, q in zip(c.box[2:], box[2:]))
    if min(x1 - x0, y1 - y0) <= near or not any(out) or holds:
        return False
    ys, xs = (v.ravel() for v in np.mgrid[y0:y1:4, x0:x1:4])
    own = np.array([c.fill.colour_at(x, y, c.box) for y, x in zip(ys, xs)])
    return (np.abs(plate[ys, xs] - own).max(axis=1) <= 12).mean() < 0.5


def parted(plate, box, under):
    """Is there a gap right through box, as between two photos side by side?"""
    x0, y0, x1, y1 = box
    for part, hidden in ((plate[y0:y1, x0:x1], under[y0:y1, x0:x1]),
                         (plate[y0:y1, x0:x1].transpose(1, 0, 2), under[y0:y1, x0:x1].T)):
        light = np.ma.array(part.astype(np.float32).mean(axis=2), mask=hidden)
        middle = np.ma.median(light, axis=0).filled(np.nan)
        spread = np.ma.median(np.abs(light - middle), axis=0).filled(np.nan)
        flat = (np.abs(light - middle) <= 6).filled(True).mean(axis=0) >= 0.95
        flat &= (~hidden).mean(axis=0) >= 0.3
        for x in np.flatnonzero(flat[8:-8] & flat[9:-7]) + 8:
            if max(np.abs(middle[x] - middle[x - 8]), np.abs(middle[x] - middle[x + 8])) >= 12 and spread[x] <= 3:
                return True
    return False


def edges_show(plate, box, under, least=8):
    """Does every side of box that isn't the picture's own have a clear edge?"""
    h, w = plate.shape[:2]
    x0, y0, x1, y1 = box
    f = plate.astype(np.int16)
    for inside, outside, hidden, there in ((f[y0 + 1, x0:x1], f[max(0, y0 - 2), x0:x1], under[y0, x0:x1], y0 >= 2),
                                           (f[y1 - 2, x0:x1], f[min(h - 1, y1 + 1), x0:x1], under[y1 - 1, x0:x1], y1 <= h - 2),
                                           (f[y0:y1, x0 + 1], f[y0:y1, max(0, x0 - 2)], under[y0:y1, x0], x0 >= 2),
                                           (f[y0:y1, x1 - 2], f[y0:y1, min(w - 1, x1 + 1)], under[y0:y1, x1 - 1], x1 <= w - 2)):
        step = np.abs(inside - outside).max(axis=1)[~hidden]
        if there and (len(step) < 20 or (step >= least).mean() < 0.9):
            return False
    return True


def make_whole(roots, raster_boxes, shapes, wrong=None, near=3):
    """Put each photo in the place of its pieces: (roots, picture boxes).

    `wrong` marks where the boxes alone differ from the picture. Of a picture that
    held the photo and more, only what it is needed for beside the photo is left.
    """
    def within(b, box):
        return all(p >= q - near for p, q in zip(b[:2], box[:2])) and all(p <= q + near for p, q in zip(b[2:], box[2:]))

    kept, stack = [], list(roots)
    while stack:
        c = stack.pop()
        stack += c.children
        # What was found in a photo without an outline of its own is a smooth part of it.
        if not any(within(c.box, box) and (c.kind == "region" or not c.traced or
                                           sum(abs(p - q) <= near for p, q in zip(c.box, box)) >= 2) for box, _ in shapes):
            kept.append(c)
    # A card on the photo keeps its own pictures.
    cards = [c for c in kept if c.kind == "box"]
    boxes = [b for b in raster_boxes if not any(
        within(b, box) and not any(within(c.box, box) and within(b, c.box) for c in cards) for box, _ in shapes)]
    if wrong is not None:
        for box, _ in shapes:
            boxes = [part for b in boxes for part in (beside(b, box, wrong) if within(box, b) else [b])]
    boxes += [box for box, _ in shapes]
    for c in kept:
        c.children, c.parent = [], None
    return nest(kept), boxes


def beside(box, photo, wrong, least=12):
    """What is wrong in box above, below, left and right of the photo in it, as pictures of their own."""
    (x0, y0, x1, y1), (a, b, c, d) = box, photo
    parts = []
    for u0, v0, u1, v1 in ((x0, y0, x1, b), (x0, d, x1, y1), (x0, b, a, d), (c, b, x1, d)):
        ys, xs = np.nonzero(wrong[max(0, v0):max(0, v1), max(0, u0):max(0, u1)])
        if len(ys) >= least:
            u0, v0 = max(0, u0), max(0, v0)
            parts.append((u0 + int(xs.min()), v0 + int(ys.min()), u0 + int(xs.max()) + 1, v0 + int(ys.max()) + 1))
    return parts


def under_photo(roots, background, shapes, size):
    """A photo can be most of the page, and its colour was then taken for the page's.

    The box that fills the rest is the page: (roots, background).
    """
    w, h = size
    for c in [c for c in roots if c.fill.kind == "solid" and c.border is None and not c.cast and max(c.radius) < 4]:
        seen = np.zeros((h, w), bool)
        for x0, y0, x1, y1 in [c.box] + [box for box, _ in shapes]:
            seen[max(0, y0):y1, max(0, x0):x1] = True
        if seen.mean() >= 0.98:
            for k in c.children:
                k.parent = None
            return [k for k in roots if k is not c] + c.children, c.fill
    return roots, background


def hold_photos(plate, roots, raster_boxes, shapes, glyphs=None, whole=None, least=(120, 100)):
    """Photos with something on them are boxes of the page, filled with a picture: (roots, those boxes).

    `whole` says of each picture that it has no see-through pixels. Pictures are
    drawn first and boxes over them, so one that lies half on another stays a picture.
    """
    everything, stack = [], list(roots)
    while stack:
        everything.append(stack.pop())
        stack += everything[-1].children

    def inside(b, box):
        return all(p >= q - 1 for p, q in zip(b[:2], box[:2])) and all(p <= q + 1 for p, q in zip(b[2:], box[2:]))

    cards = []
    for i, box in enumerate(raster_boxes):
        x0, y0, x1, y1 = (int(v) for v in box)
        if x1 - x0 < least[0] or y1 - y0 < least[1] or whole is not None and not whole[i]:
            continue
        others = [b for b in raster_boxes if b is not box and overlap(b, box) > 0]
        size = (x1 - x0) * (y1 - y0)
        if any(not inside(b, box) for b in others) or \
                any(c.area >= size and overlap(box, c.box) > 0 and not inside(box, c.box) for c in everything):
            continue
        shape = next((radius for b, radius in shapes if overlap(box, b) >= 0.97), None)
        written = glyphs is not None and glyphs[y0:y1, x0:x1].any()
        if shape is None and not written and not any(inside(c.box, box) for c in everything if c.kind == "box"):
            continue
        mean = tuple(float(v) for v in plate[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0))
        cards.append(Container(box, Fill("solid", mean), shape or (0.0,) * 4, traced=True, settled=True))
    if not cards:
        return roots, []
    for c in everything:
        c.children, c.parent = [], None
    return nest(everything + cards), cards


def drop_inside_rasters(roots, raster_boxes, share=0.05, small=3000, vague=12000):
    """Remove small containers that sit inside a picture (flat patches of a photo).

    What lies on a card over the picture belongs to the card and stays. A box
    without an outline of its own has to be larger to stay.
    """
    def inside(c, r):
        x0, y0, x1, y1 = c.box
        return r[0] <= x0 and r[1] <= y0 and x1 <= r[2] and y1 <= r[3]

    def over(card, r):
        """A card on a picture can reach past its edge, but doesn't hold it. A region is a part of the photo itself."""
        x0, y0, x1, y1 = card.box
        shared = max(0, min(x1, r[2]) - max(x0, r[0])) * max(0, min(y1, r[3]) - max(y0, r[1]))
        return inside(card, r) or card.kind == "box" and shared < 0.5 * (r[2] - r[0]) * (r[3] - r[1])

    out = []
    stack = [(c, None) for c in roots]
    while stack:
        c, card = stack.pop()
        if all(not inside(c, r) or c.area >= min(small if c.traced else vague, share * (r[2] - r[0]) * (r[3] - r[1]))
               or (card is not None and over(card, r)) for r in raster_boxes):
            out.append(c)
            card = c
        stack.extend((ch, card) for ch in c.children)
    for c in out:
        c.children, c.parent = [], None
    return nest(out)


def take_in_photos(plate, roots, raster_boxes, off=6, least=24):
    """Cards that begin below their photo begin above it. Returns the picture boxes, cut to their cards.

    A photo across the top of a card hides the card there, so only the rest of it
    is found, without round corners at its top. A photo as wide as the card, right
    on top of it, belongs to it. A shadow measured beside the lower part is
    measured again beside the whole card.
    """
    out = list(raster_boxes)

    def visit(c):
        for k in c.children:
            visit(k)
        x0, y0, x1, y1 = c.box
        if c.kind != "box" or c.border or min(x1 - x0, y1 - y0) < least:
            return
        def like(x, at):
            return np.abs(plate[y0 + 1, x].astype(np.int16) - c.fill.colour_at(at, y0 + 1, c.box)).max() <= 4

        # A top corner in the card's colour isn't round, unless the page beside it has that colour too.
        own = [like(x, x) and not like(min(max(beside, 0), plate.shape[1] - 1), x)
               for x, beside in ((x0 + 2, x0 - 2), (x1 - 3, x1 + 1))]
        if min(c.radius[:2]) > 2 and (min(c.radius[:2]) < 8 or not any(own)):
            return                          # round at its top, so it begins there
        frame = c.parent.box if c.parent else (0, 0, plate.shape[1], plate.shape[0])
        if x0 <= frame[0] + 1 and x1 >= frame[2] - 1:
            return                          # a strip across the page, such as a footer
        for i, r in enumerate(out):
            if abs(r[0] - x0) > off or abs(r[2] - x1) > off or not -2 <= r[3] - y0 <= off or r[3] - r[1] < least:
                continue
            quarter = (x1 - x0) // 4
            rows = plate[max(0, r[1] - 3):r[1] + off + 3, x0 + quarter:x1 - quarter].astype(np.int16)
            step = np.median(np.abs(np.diff(rows, axis=0)).max(axis=2), axis=1)
            top = max(0, r[1] - 3) + int(step.argmax()) + 1
            if step.max() < 8 or top < frame[1]:
                continue
            above = np.median(rows[:top - max(0, r[1] - 3)], axis=(0, 1))
            low = c.radius[3], c.radius[2]
            free = [np.abs(plate[top + 1, x].astype(np.int16) - above).max() <= 12 for x in (x0 + 1, x1 - 2)]
            c.box = (x0, top, x1, y1)
            c.radius = tuple(k if f else 0 for k, f in zip(low, free)) + tuple(c.radius[2:])
            left, right = (c.sides.get(s, (0,))[0] for s in ("left", "right"))
            for kept in (c.sides, c.inset):
                kept.pop("top", None)
            out[i] = (x0 + left, top, x1 - right, max(r[3], y0))
            if c.shadow:
                others = np.zeros(plate.shape[:2], bool)
                for a, b, d, e in [k.box for k in (c.parent.children if c.parent else roots) if k is not c] + out[:i] + out[i + 1:]:
                    if min(d, x1) <= max(a, x0) or min(e, y1) <= max(b, top):       # not in the card itself
                        others[max(0, b):e, max(0, a):d] = True
                ground = c.parent.fill if c.parent else None
                flat = ground is not None and ground.kind == "solid"
                around = ground.color if flat else ring_colour(plate, c.box, others)
                c.shadow = None
                fit_shadow(plate, c, others, above if around is None else around, None, flat)
            return

    for r in roots:
        visit(r)
    return out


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


def reach_edges(boxes, containers, shape, reach=7, wrong=None):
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
    the holder's fill. Where `wrong` (pixels the containers don't explain) is
    given, a side stays short of its holder's own edge if nothing is wrong in
    between: an icon in a small button isn't the whole button.
    """
    h, w = shape[:2]
    out = []

    def needed(edge, own, ax0, ay0, ax1, ay1):
        return wrong is None or edge != own or wrong[ay0:ay1, ax0:ax1].mean() > 0.1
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
        nx0 = max(left) if left and needed(max(left), lx0, max(left), y0, x0, y1) else x0
        ny0 = max(top) if top and needed(max(top), ly0, x0, max(top), x1, y0) else y0
        nx1 = min(right) if right and needed(min(right), lx1, x1, y0, min(right), y1) else x1
        ny1 = min(bottom) if bottom and needed(min(bottom), ly1, x0, y1, x1, min(bottom)) else y1
        out.append((nx0, ny0, nx1, ny1))
    return out


def painted(roots):
    """The containers in the order in which the page paints them."""
    for c in sorted(roots, key=lambda k: -k.area):
        yield c
        yield from painted(c.children)


def on_top(roots, shape):
    """Per pixel the number of the container seen there in painted(roots), -1 for the page."""
    h, w = shape[:2]
    top = np.full((h, w), -1, np.int32)
    for i, c in enumerate(painted(roots)):
        x0, y0, x1, y1 = c.box
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        mask = round_rect_mask(y1 - y0, x1 - x0, c.radius)[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        top[Y0:Y1, X0:X1][mask] = i
    return top


def edge_rows(picture, box, side, radius, reach=4):
    """Lines of pixels along one side of a box, from `reach` inside it to as many outside, in a padded picture."""
    box = tuple(v + reach for v in box)
    return np.array([side_line(picture, box, side, d, whole=True, radius=radius) for d in range(-reach, reach)])


def edge_error(rows, now, weak=12, most=80):
    """How wrong lines of pixels look. Small differences count nothing and large ones no more than `most`."""
    off = np.abs(rows - now).max(axis=-1)
    return np.where(off > weak, np.minimum(off, most), 0)


def seen_there(roots, shape, rasters):
    """on_top, with -3 where a picture is seen instead."""
    top, order = on_top(roots, shape), list(painted(roots))
    number = {id(c): i for i, c in enumerate(order)}
    out = top.copy()
    for box in rasters:
        x0, y0, x1, y1 = (max(0, v) for v in box)
        over = np.array([number[id(c)] for c in lying_over(roots, box)], int)
        out[y0:y1, x0:x1][~np.isin(top[y0:y1, x0:x1], over)] = -3
    return out


def correct_edges(plate, roots, rasters, render, least=12, reach=4, line=2, better=0.8, worth=8):
    """Move the sides of boxes that are off by a pixel or two, and draw the lines that run along them.

    In a picture an edge can be softer than the edge of a CSS box, or have a
    faint line in a colour that differs from side to side. For each side the
    pixels beside it are compared with the page as it is and as it would be
    with the side moved and up to two lines of one pixel, a border and one
    inside it. The best of these is taken where it is clearly better and hardly
    any pixel gets worse. `render` gives the page with boxes only. It is asked
    again for the page with all changes, and those that did not help are taken
    back. Returns the last page and the picture boxes, cut where the side of the
    box that holds them moved in.
    """
    shown = render()
    held = [holder(roots, box) for box in rasters]
    held = [(c, c.box if c else None) for c in held]
    h, w = plate.shape[:2]
    pad = ((reach, reach), (reach, reach))
    top = seen_there(roots, plate.shape, rasters)
    was = np.where(top == -3, 0, edge_error(plate.astype(np.float32), shown.astype(np.float32)))
    covered = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in rasters:
        covered[max(0, y0):y1, max(0, x0):x1] = True
    top, covered = np.pad(top, pad, constant_values=-2), np.pad(covered, pad)
    now, want = (np.pad(p.astype(np.float32), pad + ((0, 0),), mode="edge") for p in (shown, plate))
    ds, changes = np.arange(-reach, reach)[:, None], []
    for i, c in enumerate(painted(roots)):
        x0, y0, x1, y1 = c.box
        if c.kind == "line" or min(x1 - x0, y1 - y0) < least:
            continue
        for k, side in enumerate(SIDES):
            curve = max(c.radius)
            if (y1 - y0 if k % 2 == 0 else x1 - x0) - 2 * curve < 8 or (x0 <= 1, y0 <= 1, x1 >= w - 1, y1 >= h - 1)[k]:
                continue
            who = edge_rows(top, c.box, side, curve)
            own = who[reach - 1] == i
            if own.mean() < 0.5:
                continue                                # another box or a picture covers this side
            who, rows, page, picture = (edge_rows(p, c.box, side, curve)[:, own] for p in (top, want, now, covered))
            error = np.where(who == -3, 0, edge_error(rows, page)).sum(axis=0)
            before = error.mean()
            if before < worth:
                continue
            width = (c.sides.get(side) or c.border or (0,))[0]
            best = before, 0, ()
            fading = c.shadow is not None and fades([np.median(p, axis=0) for p in rows[reach:]])
            for move in range(-2, 1 if fading else 3):          # a shadow is no part of the box
                right = np.where(ds < move, (who == -3) & (ds < 0), (who == -3) | (picture > 0) & (ds < 0))
                moved = page[np.clip(np.arange(2 * reach) - move, 0, 2 * reach - 1)]
                for n in range(3 if width <= 1 else 1):
                    lines = tuple(np.median(rows[reach + move - 1 - j], axis=0) for j in range(n))
                    for j, colour in enumerate(lines):
                        moved[reach + move - 1 - j] = colour
                    then = np.where(right, 0, edge_error(rows, moved)).sum(axis=0)
                    cost = then.mean() + line * (n + abs(move))
                    if cost < best[0] and (then > error + 2 * worth).mean() <= 0.1:
                        best = cost, move, lines
            cost, move, lines = best
            if cost > better * before or before - cost < worth:
                continue
            changes.append((c, k, c.box, c.sides.get(side), c.inset.get(side)))
            box = list(c.box)
            box[k] += move if k > 1 else -move
            c.box = tuple(box)
            if lines:
                c.sides[side] = 1, tuple(float(v) for v in lines[0])
            if len(lines) > 1:
                c.inset[side] = tuple(float(v) for v in lines[1])
    if not changes:
        return shown, list(rasters)
    shown = render()
    top = seen_there(roots, plate.shape, rasters)
    still = np.where(top == -3, 0, edge_error(plate.astype(np.float32), shown.astype(np.float32)))
    undone = False
    for c, k, box, border, inset in changes:
        strip = list(box)
        strip[k], strip[(k + 2) % 4] = (box[k] - reach, box[k] + reach) if k < 2 else (box[k] + reach, box[k] - reach)
        spot = slice(max(0, strip[1]), strip[3]), slice(max(0, strip[0]), strip[2])
        if still[spot].sum() < was[spot].sum():
            continue
        undone = True
        c.box = tuple(box[k] if j == k else v for j, v in enumerate(c.box))
        for kept, old in ((c.sides, border), (c.inset, inset)):
            kept.pop(SIDES[k], None)
            if old is not None:
                kept[SIDES[k]] = old
    boxes = []
    for box, (c, old) in zip(rasters, held):
        if c and c.box != old and any(a > 1 for a in (c.box[0] - box[0], c.box[1] - box[1], box[2] - c.box[2], box[3] - c.box[3])):
            box = max(box[0], c.box[0]), max(box[1], c.box[1]), min(box[2], c.box[2]), min(box[3], c.box[3])
        boxes.append(box)
    return render() if undone else shown, boxes


def tight(mask, x=0, y=0, long=64, full=0.3):
    """Boxes around the pixels of a mask; a long thin or slanted shape is cut into several."""
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(ys):
        return []
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    part, high, wide = mask[y0:y1, x0:x1], y1 - y0, x1 - x0
    x, y = int(x + x0), int(y + y0)
    if max(high, wide) <= long or min(high, wide) <= 8 or part.mean() >= full:
        return [(x, y, x + int(wide), y + int(high))]
    if high > wide:
        return tight(part[:high // 2], x, y, long, full) + tight(part[high // 2:], x, y + high // 2, long, full)
    return tight(part[:, :wide // 2], x, y, long, full) + tight(part[:, wide // 2:], x + wide // 2, y, long, full)


def touch_ups(plate, shown, roots, glyphs=None, weak=12, plain=24, least=360, long=40, most=0.25):
    """What still looks wrong once boxes and pictures are drawn: [(box, container, picture)].

    `shown` is the page without its text. Pictures stay clear of the outlines
    of boxes, so a thin line that runs along a card, the edge of a photo beside
    it or a line that a box covers can be missing. Each such place gets a small
    picture in the container that is seen there, clear where nothing is wrong.
    A difference of more than `plain` levels counts, or of `weak` where it is
    at least `long` pixels long. A box whose colour is off as a whole stays a
    box: it isn't painted over.
    """
    diff = np.abs(plate.astype(np.int16) - shown.astype(np.int16)).max(axis=2)
    wrong = diff > weak
    if glyphs is not None:
        wrong &= ~cv2.dilate(glyphs.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    top, order = on_top(roots, plate.shape), list(painted(roots))
    out = []
    for i in np.unique(top[wrong]):
        c = order[i] if i >= 0 else None
        X0, Y0, X1, Y1 = c.box if c else (0, 0, plate.shape[1], plate.shape[0])
        X0, Y0 = max(0, X0 - 4), max(0, Y0 - 4)
        spot = slice(Y0, Y1 + 4), slice(X0, X1 + 4)
        here, off = wrong[spot] & (top[spot] == i), diff[spot]
        near = cv2.morphologyEx(here.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        lab, _ = ndi.label(near, structure=np.ones((3, 3)))
        for k, sl in enumerate(ndi.find_objects(lab), start=1):
            part = (lab[sl] == k) & here[sl]
            strong = part & (off[sl] > plain)
            # A line is seen at half that difference, if it is long.
            if max(part.shape) < long and (strong.sum() < 6 or off[sl][strong].sum() < least):
                continue
            if c is not None and part.sum() > most * c.area:
                continue
            for x0, y0, x1, y1 in tight(part, sl[1].start, sl[0].start):
                seen = part[y0 - sl[0].start:y1 - sl[0].start, x0 - sl[1].start:x1 - sl[1].start]
                clear = np.where(seen, 255, 0).astype(np.uint8)
                box = (x0 + X0, y0 + Y0, x1 + X0, y1 + Y0)
                picture = np.dstack([plate[box[1]:box[3], box[0]:box[2]] * (clear > 0)[..., None], clear])
                out.append((box, c, picture))
    return out


def as_line(picture, thick=4, short=12, tol=10, share=0.9, gap=2):
    """The CSS background that draws a touch-up which is a straight line of even colour, or None."""
    h, w = picture.shape[:2]
    if min(h, w) > thick or max(h, w) < short:
        return None
    if h > w:
        picture = picture.transpose(1, 0, 2)
    pixels, clear = picture[..., :3].astype(np.float32), picture[..., 3] == 0
    if clear.mean() > 1 - share:
        return None
    rows = [np.median(row[~gone], axis=0) if not gone.all() else None for row, gone in zip(pixels, clear)]
    if any(r is None for r in rows):
        return None
    off = np.abs(pixels - np.array(rows)[:, None]).max(axis=2) > tol
    if (off & ~clear).mean() > 1 - share:
        return None
    # A longer piece in another colour, a gap or an end that fades is seen.
    if ndi.binary_opening((off | clear).any(axis=0), np.ones(gap + 1)).any():
        return None
    if len(rows) == 1:
        return rgb(rows[0])
    stops = ", ".join(f"{rgb(c)} {i}px {i + 1}px" for i, c in enumerate(rows))
    return f"linear-gradient({'to right' if h > w else 'to bottom'}, {stops})"


def holder(roots, box):
    """The smallest box that holds a picture, or None. The picture may stick out by one pixel, as in emit.inner."""
    holds = [c for c in painted(roots) if c.box[0] - 1 <= box[0] and c.box[1] - 1 <= box[1]
             and box[2] <= c.box[2] + 1 and box[3] <= c.box[3] + 1]
    return min(holds, key=lambda c: c.area) if holds else None


def lying_over(roots, box):
    """The boxes that are painted over a picture in box and cover less than all of it."""
    # In the order in which they are painted, with the box that holds the picture.
    order, under = list(painted(roots)), holder(roots, box)
    start = next(i for i, c in enumerate(order) if c is under) + 1 if under else 0
    size = (box[2] - box[0]) * (box[3] - box[1])
    for c in order[start:]:
        w = min(box[2], c.box[2]) - max(box[0], c.box[0])
        h = min(box[3], c.box[3]) - max(box[1], c.box[1])
        if w > 0 and h > 0 and c.kind != "patch" and w * h < 0.9 * size:
            yield c


def lift(plate, box, roots, beneath, same=12, share=0.15, loose=3, largest=100 * 100):
    """The picture in a box, see-through where it shows what lies beneath it.

    The picture of an icon also holds the colour of its button. Then the button is
    there twice, and the icon keeps the old colour when the button gets another one.
    beneath is the page without pictures. Laid over it, the result looks as the design does.
    """
    picture = cut_out(plate, box, roots)
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) > largest:
        return picture                  # part of a photo: `loose` would wash out its dark places
    under = beneath[y0:y1, x0:x1].astype(np.float32)
    off = picture.astype(np.float32) - under
    far = np.abs(off).max(axis=2)
    if (far <= same).mean() < share or not (far > same).any() or any(lying_over(roots, box)):
        return picture
    # The least of its own colour that a pixel can have; the icon's full colour has all of it.
    # On a pale button even a slight stain would need all of it, so that is off by `loose`.
    least = (np.maximum(np.abs(off) - loose, 0) / np.maximum(np.where(off > 0, 255 - under, under), 1)).max(axis=2)
    alpha = np.ceil(255 * np.minimum(least / np.percentile(least[far > same], 90), 1))
    deep = cv2.erode((far > same).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if (deep & (alpha < 200)).sum() > (0.4 if deep.size < 2500 else 0.3) * (far > same).sum():
        return picture                  # a photo with a margin: it has no colour of its own
    colour = under + off * (255 / np.maximum(alpha, 1))[..., None]
    return np.dstack([np.clip(np.rint(colour), 0, 255), alpha]).astype(np.uint8)


def lift_all(plate, boxes, roots, beneath):
    """The pictures in some boxes. One that lies over an earlier one of the same box stays whole:
    see-through, it would mix with that one and not with the box. A pixel or two don't matter."""
    out = []
    held = [holder(roots, b) for b in boxes]
    for i, (box, c) in enumerate(zip(boxes, held)):
        x0, y0, x1, y1 = box
        over = any(o is c and min(x1, b[2]) > max(x0, b[0]) + 2 and min(y1, b[3]) > max(y0, b[1]) + 2
                   for b, o in zip(boxes[:i], held))
        out.append(cut_out(plate, box, roots) if over else lift(plate, box, roots, beneath))
    return out


def cut_out(plate, box, roots):
    """The picture in a box, without the boxes that lie on top of it.

    A button on a photo is drawn as a button. If the photo still showed it,
    it would be there twice, and stay behind when the button moves or changes.
    """
    x0, y0, x1, y1 = box
    picture = plate[y0:y1, x0:x1].copy()
    hole = np.zeros(picture.shape[:2], bool)
    for c in lying_over(roots, box):
        cx0, cy0, cx1, cy1 = c.box
        ax0, ay0, ax1, ay1 = max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)
        shape = round_rect_mask(cy1 - cy0, cx1 - cx0, c.radius)
        hole[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] |= shape[ay0 - cy0:ay1 - cy0, ax0 - cx0:ax1 - cx0]
    if not hole.any() or hole.mean() > 0.9:
        return picture
    # The surroundings run on smoothly under the box. That is found on a small
    # copy, since the hole can be large.
    wide = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8))
    scale = max(1, min(8, min(picture.shape[:2]) // 40))
    small = (max(1, (x1 - x0) // scale), max(1, (y1 - y0) // scale))
    known = 1.0 - wide.astype(np.float32)
    weight = cv2.resize(known, small, interpolation=cv2.INTER_AREA)
    colour = cv2.resize(picture.astype(np.float32) * known[..., None], small, interpolation=cv2.INTER_AREA)
    colour = np.clip(colour / np.maximum(weight, 1e-3)[..., None], 0, 255).astype(np.uint8)
    filled = cv2.inpaint(colour, (weight < 0.05).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    picture[hole] = filled[hole]
    return picture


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


def cover(containers, shape):
    """The pixels that lie in a container. A frame around the page holds photos as the page does."""
    out = np.zeros(shape[:2], bool)
    for c in containers:
        if c.border and c.area > 0.8 * out.size:
            continue
        x0, y0, x1, y1 = c.box
        out[max(0, y0):y1, max(0, x0):x1] = True
    return out


def cloudy(plate, sl, part, share=0.004, limit=6):
    """Whether a smooth area is part of a photo, such as a sky: large, and no fill comes close."""
    if part.sum() < share * plate.shape[0] * plate.shape[1]:
        return False
    ys, xs = np.nonzero(part)
    box = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
    return fit_fill(plate, ys + box[1], xs + box[0], box)[1] > limit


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
        if part.sum() < min_area:
            continue
        if (tex < min_area or tex < 0.1 * part.sum() and tex < 300) and not cloudy(plate, sl, part):
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        boxes.append((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
    return merge_boxes(boxes, gap, owner)
