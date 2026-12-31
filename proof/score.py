"""Count the faults that a person sees in a page made from a picture.

`compare(truth, page)` takes two scenes (scene.py): what the design holds, and what
the page made from it holds. Every fault has a kind, a place and a short text:

words     misread     another word stands in its place, or a joined or cut one
          picture     it can be read, but only as part of an image: not real text
          missing     it is gone
          moved       right, but visibly out of place or of another size
          colour      right, but in another colour
          digit       right in the code, but a digit in it is drawn like another one
          letter      the same for a letter: "Pay" that looks like "Poy"
          drawn       right in the code, but its letters look wrong: garbled, mixed or badly spaced
          extra       a word that the design doesn't have
          icon        an icon, emoji or control that became a word
boxes     split       several pieces cover it
          edges       one box covers it, with a side in the wrong place
          picture     it looks right, but it is no box of its own: it can't be used or restyled
          lost        it is gone, or it looks different
pictures  damaged     a photo, drawing, icon or emoji looks different
          patch       it looks right, but an image was laid where the design has none, to cover
                      a line, border or colour that the page got wrong
page      blemish     any other patch that looks different, such as a stripe or a gap;
                      several along one box's outline or in one picture are one

A thing counts once, with its worst fault. `seen` says whether a person would notice
it in the page. The others look right but are built wrong, such as a word that is only
part of an image: it can't be selected, translated or read aloud. The three shares are right things of all
things; a page is clean when it has no fault of any kind. Extra boxes are listed as
`extra_boxes` and are not faults by themselves: one that can be seen where it
shouldn't is a blemish.

For designs without code (`words_known`, `boxes_known` or `pictures_known` false in
the truth) the kinds without right answers are left out, not counted as right.
"""
import cv2
import numpy as np

import letters
from scene import area, iou, overlap, whole

FOUND_IOU, FOUND_PX = 0.9, 2      # a box is found at this overlap, or with every edge this close
# A difference is seen when, softened by sigma pixels, it reaches a colour difference (CIE76)
# over at least this many pixels: a detail, a stripe, a large area.
SEEN = ((1.0, 10.0, 1), (1.5, 4.0, 250), (4.0, 3.0, 600))
# Likeness of a word whose letters are drawn right. By eye, at full size, half of the words
# between 0.5 and 0.6 look damaged and one in six of those between 0.6 and 0.71, so there a
# piece of a letter has to be missing or too many as well.
ALIKE, DOUBTFUL, BROKEN = 0.6, 0.71, 0.17
LINE = 41                         # pixels along which a faint line is followed
MOVES = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))     # not at all, or a pixel down or right
SMALLEST = 40                     # pixels in a blemish
DOT = 4                           # a mark no larger than this, such as the "·" in "SKU · 12"
NEAR = 40                         # marks this close in one picture are one blemish
ON_LINE = 16                      # a mark is on the outline of a box when it stays this close to it


def lab_image(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def moved(picture, down, right):
    """The picture a pixel further down or to the right; its edge is repeated."""
    h, w = picture.shape[:2]
    return cv2.copyMakeBorder(picture, 1, 1, 1, 1, cv2.BORDER_REPLICATE)[1 - down:1 - down + h, 1 - right:1 - right + w]


def visible(a, b, without=None):
    """Where two pictures differ so that a person sees it.

    Both are softened a little first, so noise and a slightly other edge don't count.
    A large area counts at a smaller difference than a detail does. Places in `without`
    are taken as equal, so their difference doesn't run out over their edges. What is gone
    when one of the pictures moves by a pixel is not seen: an edge may be a pixel off.
    """
    a, b = lab_image(a), lab_image(b)
    out = np.zeros(a.shape[:2], bool)
    if (a == b).all():
        return out
    for still, other in ((a, b), (b, a)):
        always = np.ones_like(out)
        for down, right in MOVES:
            d = still - moved(other, down, right)
            if without is not None:
                d[without] = 0
            always &= differing(d)
            if not always.any():
                break
        out |= always
    return out if without is None else out | thin(a, b, without)


def differing(d):
    out = np.zeros(d.shape[:2], bool)
    for sigma, least, size in SEEN:
        far = (np.sqrt((cv2.GaussianBlur(d, (0, 0), sigma) ** 2).sum(axis=2)) >= least).astype(np.uint8)
        _, lab, stats, _ = cv2.connectedComponentsWithStats(far)
        out |= np.concatenate([[False], stats[1:, cv2.CC_STAT_AREA] >= size])[lab]
    return out


def thin(a, b, without):
    """Lines a pixel or two wide that are there in one picture only, however faint.

    Softening wipes such a line out. Here the colour difference is averaged along it
    instead, and has to be larger than on both sides of it. The other picture must not
    have that line a pixel further either.
    """
    def along(d, turn):
        d[without] = 0
        e = d.transpose(1, 0, 2) if turn else d
        return np.sqrt((cv2.blur(e, (LINE, 1), borderType=cv2.BORDER_REPLICATE) ** 2).sum(axis=2))

    out = np.zeros(a.shape[:2], bool)
    strong = (np.sqrt(((a - b) ** 2).sum(axis=2)) >= 4) & ~without
    for turn in (False, True):
        size = along(a - b, turn)
        # The least of 2 to 4 pixels away: the same line a bit further must not hide this one.
        up, down = (np.min([np.roll(size, s * k, axis=0) for k in (2, 3, 4)], axis=0) for s in (1, -1))
        line = (size >= 5) & (np.maximum(up, down) < 0.4 * size) & (strong.T if turn else strong)
        if not line.any():
            continue
        line &= np.any([np.all([along(still - moved(other, *m), turn) >= 5 for m in MOVES], axis=0)
                        for still, other in ((a, b), (b, a))], axis=0)
        _, lab, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8))
        line = np.concatenate([[False], stats[1:, cv2.CC_STAT_WIDTH] >= LINE])[lab]
        out |= line.T if turn else line
    return out


def explained(d, where):
    """The pixels of a lost box whose difference is just its missing colour, flat or a gradient."""
    ys, xs = np.nonzero(where)
    if len(ys) < 30:
        return where
    grid = np.stack([np.ones(len(ys)), xs / d.shape[1], ys / d.shape[0]], axis=1)
    values = d[ys, xs]
    off = np.abs(values - np.median(values, axis=0)).max(axis=1)
    keep = off <= max(8, np.median(off))
    for _ in range(3):
        plane, *_ = np.linalg.lstsq(grid[keep], values[keep], rcond=None)
        off = np.sqrt(((values - grid @ plane) ** 2).sum(axis=1))
        keep = off <= max(4, 1.5 * np.median(off))
    out = np.zeros_like(where)
    out[ys, xs] = off < 10
    return out


def fill(mask, boxes, size, pad=0, value=True):
    for b in boxes:
        x0, y0, x1, y1 = whole(b, size, pad)
        mask[y0:y1, x0:x1] = value
    return mask


def found(a, b):
    return iou(a, b) >= FOUND_IOU or max(abs(p - q) for p, q in zip(a, b)) <= FOUND_PX


def middle(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def inside(p, b, pad=0):
    return b[0] - pad <= p[0] <= b[2] + pad and b[1] - pad <= p[1] <= b[3] + pad


def colour_gap(a, b):
    a, b = (lab_image(np.array([[c]], np.uint8))[0, 0] for c in (a, b))
    return float(np.linalg.norm(a - b))


def fault(group, kind, box, text="", seen=True):
    return dict(group=group, kind=kind, box=[int(v) for v in box], text=text, seen=bool(seen))


def match_words(truth, page):
    """Pair each true word with a live word in its place: the same text first, then the nearest."""
    pairs = []
    for i, t in enumerate(truth):
        for j, p in enumerate(page):
            over = overlap(t["box"], p["box"])
            if over <= 0 and not inside(middle(p["box"]), t["box"], 4):
                continue
            share = over / max(min(area(t["box"]), area(p["box"])), 1)
            same = t["text"] == p["text"]
            if share >= 0.4 or same:
                pairs.append((not same, -iou(t["box"], p["box"]), i, j))
    right, used, best = {}, set(), {}
    for differs, _, i, j in sorted(pairs):
        if i in right or i in best or j in used:
            continue
        (best if differs else right)[i] = j
        used.add(j)
    return right, best, used


def drawn(truth, page, a, b, reach, soft):
    """The ink of two words as shares, brought to one size and one weight, and the window that slides over them."""
    def ink(frame, box):
        x0, y0, x1, y1 = box
        ys = np.clip(np.arange(y0 - reach - 1, y1 + reach + 1), 0, frame.shape[0] - 1)
        xs = np.clip(np.arange(x0 - reach - 1, x1 + reach + 1), 0, frame.shape[1] - 1)
        crop = frame[ys][:, xs].astype(np.float32)
        ground = np.median(np.concatenate([crop[0], crop[-1]]), axis=0)
        crop = np.abs(crop - ground).max(axis=2)
        return (cv2.GaussianBlur(crop, (0, 0), 1.0) if soft else crop) / max(np.percentile(crop, 98), 1)

    want, have = ink(truth["frame"], a), ink(page["frame"], b)
    have = cv2.resize(have, (want.shape[1], want.shape[0]), interpolation=cv2.INTER_LINEAR)
    # The same word a little bolder or thinner is not a fault: give both as much ink.
    want, have = np.clip(want, 0, 1), np.clip(have, 0, 1)
    have = have ** min(np.linspace(1 / 1.6, 1.6, 25), key=lambda g: abs((have ** g).sum() - want.sum()))
    window = np.ones(min(max(6, int(0.8 * (a[3] - a[1]))), want.shape[1]), np.float32)
    return want, have, window


def moves(m, reach):
    return [np.roll(m, (dy, dx), axis=(0, 1)) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]


def likeness(truth, page, a, b, reach=2):
    """How alike two drawn words look at their worst letter: 1 the same, 0 nothing in common.

    A window about a letter wide slides over the word. In each place the two
    drawings may move against each other by a few pixels, so another typeface,
    weight or spacing still looks alike, and a hole, a blot or a wrong letter doesn't.
    """
    want, have, window = drawn(truth, page, a, b, reach, soft=True)
    best = []
    for moved in moves(have, reach):
        both = np.convolve(np.minimum(want, moved).sum(axis=0), window, "valid")
        either = np.convolve(np.maximum(want, moved).sum(axis=0), window, "valid")
        best.append(np.where(either > 0.12 * either.max(), both / np.maximum(either, 1e-6), 1))
    return float(np.max(best, axis=0).min())


def broken(truth, page, a, b, reach=2):
    """The largest share of a letter's ink that has none near it in the other drawing."""
    want, have, window = drawn(truth, page, a, b, reach, soft=False)
    worst = 0
    for one, two in ((want, have), (have, want)):
        ink = np.convolve(one.sum(axis=0), window, "valid")
        lost = [np.convolve(np.maximum(one - moved, 0).sum(axis=0), window, "valid") / np.maximum(ink, 1e-6)
                for moved in moves(cv2.dilate(two, np.ones((3, 3), np.uint8)), reach)]
        worst = max(worst, float(np.where(ink > 0.12 * ink.max(), np.min(lost, axis=0), 0).max()))
    return worst


def tiny(b):
    return max(b[2] - b[0], b[3] - b[1]) <= DOT


def blank(truth, page, b):
    """True where the page has nothing in the place of a dot: softening hides so small a loss."""
    x0, y0, x1, y1 = whole(b, truth["size"], 2)
    want, have = (np.ptp(q["frame"][y0:y1, x0:x1].astype(int), axis=(0, 1)).max() for q in (truth, page))
    return have < 0.3 * want


def damaged(truth, page, a, b):
    if tiny(a):                                # it has no shape to compare
        return False
    alike = likeness(truth, page, a, b)
    return alike < ALIKE or alike < DOUBTFUL and broken(truth, page, a, b) > BROKEN


def spacing(t, T, P):
    """True where every letter was read right and only a space is missing or too many."""
    def text(words, b):
        return "".join(w["text"] for w in sorted((w for w in words if overlap(b, w["box"]) > 0.6 * area(w["box"])),
                                                 key=lambda w: w["box"][0]))
    joined = [p for p in P if overlap(t["box"], p["box"]) > 0.6 * area(t["box"])]
    return text(P, t["box"]) == t["text"] or any(text(T, p["box"]) == p["text"] for p in joined)


def words(truth, page, seen, faults):
    T, P, size = truth["words"], page["words"], truth["size"]
    right, best, used = match_words(T, P)
    known = letters.Known(truth, [(t, P[right[i]] if i in right else None) for i, t in enumerate(T)])
    wrong = []
    good = 0
    for i, t in enumerate(T):
        b = t["box"]
        if i in right:
            p = P[right[i]]
            (tx, ty), (px, py) = middle(b), middle(p["box"])
            h, w = b[3] - b[1], b[2] - b[0]
            far = max(3, 0.2 * h)
            wide = abs((p["box"][2] - p["box"][0]) - w) > max(4, 0.15 * w)
            tall = abs((p["box"][3] - p["box"][1]) - h) > max(3, 0.25 * h)
            if abs(tx - px) > far or abs(ty - py) > far or wide or tall:
                faults.append(fault("words", "moved", b, t["text"]))
            elif colour_gap(t["colour"], p["colour"]) > 20:
                faults.append(fault("words", "colour", b, t["text"]))
            elif odd := letters.wrong(truth, page, t, p, known):
                faults.append(fault("words", "digit" if odd[0].isdigit() else "letter", b, f"{t['text']}: {odd}"))
            elif damaged(truth, page, b, p["box"]):
                faults.append(fault("words", "drawn", b, t["text"]))
            else:
                good += 1
            continue
        wrong.append(b)
        x0, y0, x1, y1 = b
        gone = seen[y0:y1, x0:x1].mean() > 0.15 or tiny(b) and blank(truth, page, b)
        if spacing(t, T, P):                   # "Jan 7" as "Jan7": wrong text that can look right
            faults.append(fault("words", "misread", b, f"{t['text']} (space)", seen=gone))
        elif i in best:
            faults.append(fault("words", "misread", b, f"{t['text']} -> {P[best[i]]['text']}"))
        elif any(overlap(b, p["box"]) > 0.5 * area(b) for p in P):
            faults.append(fault("words", "misread", b, f"{t['text']} -> (joined)"))
        else:
            faults.append(fault("words", "missing" if gone else "picture", b, t["text"], seen=gone))
    for j, p in enumerate(P):
        b = p["box"]
        if j in used or any(overlap(b, w) > 0.4 * area(b) for w in wrong):
            continue
        if any(overlap(b, g) > 0.3 * area(b) for g in truth["ignore"]):
            continue
        over = [q for q in truth["pictures"] if inside(middle(b), q["box"], 2)]
        x0, y0, x1, y1 = b
        if over:
            q = min(over, key=lambda q: area(q["box"]))
            if q.get("text") == p["text"]:
                continue                       # an emoji that is real text
            if q["kind"] in ("photo", "drawing") and seen[y0:y1, x0:x1].mean() < 0.15:
                continue                       # lettering inside a picture, read well
            faults.append(fault("words", "icon" if q["kind"] not in ("photo", "drawing") else "extra", b, p["text"]))
        else:
            faults.append(fault("words", "extra", b, p["text"]))
    return good


def boxes(truth, page, differs, faults):
    T, P = [b["box"] for b in truth["boxes"]], [b["box"] for b in page["boxes"]]
    images = [q["box"] for q in page["pictures"]]
    good, used = 0, set()
    for t in T:
        hits = [j for j, p in enumerate(P) if found(t, p)]
        if hits:
            used.update(hits)
            good += 1
            continue
        # A piece lies within the box and is not one of the boxes that belong in it.
        own = [p for p in P if overlap(t, p) >= 0.8 * area(p) and area(p) < 0.95 * area(t)
               and not any(found(o, p) for o in T)]
        cover = np.zeros((max(1, int(t[3] - t[1])), max(1, int(t[2] - t[0]))), bool)
        for x0, y0, x1, y1 in own:
            cover[max(0, y0 - t[1]):max(0, y1 - t[1]), max(0, x0 - t[0]):max(0, x1 - t[0])] = True
        near = max(P, key=lambda p: iou(t, p), default=None)
        share = max((overlap(t, q) / max(area(t), 1) for q in images), default=0)
        if near is not None and iou(t, near) >= 0.6 and not any(found(o, near) for o in T):
            kind = "edges"
        elif len(own) >= 2 and cover.mean() >= 0.4:
            kind = "split"
        elif share >= 0.7:
            kind = "picture"
        elif own and cover.mean() >= 0.2:
            kind = "split"
        else:
            kind = "lost"
        shows = differs(t)
        if kind == "lost" and not shows:
            kind = "picture"
        faults.append(dict(fault("boxes", kind, t, seen=shows), near=near if kind == "edges" else None))
    return good, sum(j not in used for j in range(len(P)))


def largest(bad, corner, shape):
    """The largest group of damaged pixels that lie near each other, with a small margin."""
    near = cv2.morphologyEx(np.pad(bad, 26).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(near)
    group = cv2.dilate((lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    ys, xs = np.nonzero(group)
    ys, xs = ys - 26 + corner[1], xs - 26 + corner[0]
    ok = (ys >= 0) & (xs >= 0) & (ys < shape[0]) & (xs < shape[1])
    out = np.zeros(shape, bool)
    out[ys[ok], xs[ok]] = True
    return out


def gather(blemishes, truth, text):
    """One blemish for several marks that are one mistake; yields (box, pixels).

    That is so for marks right on the outline of one box (four corners that are too round),
    for marks near each other in one picture, and for one line in pieces: cut by words, or with
    gaps shorter than its longest piece. Lines along or inside two boxes in a row are two.
    Marks further apart in a picture are separate mistakes, however large the picture is.
    """
    outlines = [q["box"] for q in truth["boxes"]]
    pictures = [q["box"] for q in truth["pictures"]]
    marks = [b for b, _ in blemishes]
    group = list(range(len(marks)))

    def on_outline(b, box):
        x0, y0, x1, y1 = box
        beside = b[2] <= x0 + ON_LINE or b[0] >= x1 - ON_LINE or b[3] <= y0 + ON_LINE or b[1] >= y1 - ON_LINE
        return beside and overlap(b, (x0 - 5, y0 - 5, x1 + 5, y1 + 5)) >= 0.9 * area(b)

    def beside(b):
        return [k for k, box in enumerate(outlines) if on_outline(b, box) or overlap(b, box) >= 0.9 * area(b)]

    def one_line(a, b):
        for i in (0, 1):                       # i: across the line, 1 - i: along it
            if abs(a[i] + a[i + 2] - b[i] - b[i + 2]) <= 6 and max(a[i + 2] - a[i], b[i + 2] - b[i]) <= 20:
                lo, hi = min(a[3 - i], b[3 - i]), max(a[1 - i], b[1 - i])
                across = slice(min(a[i], b[i]), max(a[i + 2], b[i + 2]))
                gap = text[lo:hi, across] if i == 0 else text[across, lo:hi]
                if hi <= lo:
                    return True
                longer = max(a[3 - i] - a[1 - i], b[3 - i] - b[1 - i])
                if longer < 3 * max(a[i + 2] - a[i], b[i + 2] - b[i]):
                    return False                   # two spots, not a line
                return (hi - lo <= longer and beside(a) == beside(b)) or gap.mean() >= 0.5
        return False

    def one_mistake(a, b):
        apart = max(max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3]))
        both = lambda box: min(overlap(m, box) / area(m) for m in (a, b)) >= 0.9     # noqa: E731
        return ((apart <= NEAR and any(both(p) for p in pictures)) or one_line(a, b)
                or any(on_outline(a, o) and on_outline(b, o) for o in outlines))

    for i in range(len(marks)):
        for j in range(i):
            if group[i] != group[j] and one_mistake(marks[i], marks[j]):
                old, new = group[i], group[j]
                group = [new if g == old else g for g in group]
    for g in dict.fromkeys(group):
        some = [blemishes[i] for i in range(len(marks)) if group[i] == g]
        yield (min(b[0] for b, _ in some), min(b[1] for b, _ in some),
               max(b[2] for b, _ in some), max(b[3] for b, _ in some)), sum(p for _, p in some)


def patches(truth, page, faults):
    """The places where the page shows an image and the design has no picture.

    Those that are counted already, as a word or box left in an image, are left out, and
    so are the edges of real pictures. Images that touch cover one mistake.
    """
    size = truth["size"]
    known = [q["box"] for q in truth["pictures"]] + [f["box"] for f in faults if f["kind"] in ("picture", "icon", "split", "lost")]
    ours = np.zeros((size[1], size[0]), bool)
    for q in page["pictures"]:
        b = q["box"]
        if q["kind"] not in ("emoji", "control") and max((overlap(b, whole(k, size, 3)) for k in known), default=0) < 0.5 * area(b):
            fill(ours, [b], size, 1)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ours.astype(np.uint8))
    return [(int(x) + 1, int(y) + 1, int(x + w) - 1, int(y + h) - 1) for x, y, w, h, _ in stats[1:]]


def compare(truth, page):
    size = truth["size"]
    if tuple(size) != tuple(page["size"]):
        raise ValueError(f"the design is {size} and the page {page['size']}")
    known = {k: truth.get(k + "_known", True) for k in ("words", "boxes", "pictures")}
    text = fill(np.zeros((size[1], size[0]), bool), [w["box"] for w in truth["words"] + page["words"]], size, 3)
    seen = visible(truth["frame"], page["frame"], text)
    faults, out = [], {}

    if known["words"]:
        good = words(truth, page, visible(truth["frame"], page["frame"]), faults)
        out["words"] = dict(right=good, all=len(truth["words"]))
    if known["boxes"]:
        def differs(b):
            """Can the difference be seen along the outline of b, or in its fill?"""
            x0, y0, x1, y1 = whole(b, size, 2)
            ring = np.ones((y1 - y0, x1 - x0), bool)
            ring[6:-6, 6:-6] = False
            part, free = seen[y0:y1, x0:x1], ~text[y0:y1, x0:x1]
            return (part & ring & free).sum() > 0.03 * ring.sum() or (part & free).sum() > 0.05 * free.sum()

        good, extra = boxes(truth, page, differs, faults)
        out["boxes"] = dict(right=good, all=len(truth["boxes"]))
        out["extra_boxes"] = extra
    out["images"] = len(page["pictures"])
    out["image_share"] = round(float(fill(np.zeros(seen.shape, bool),
                                          [q["box"] for q in page["pictures"]], size).mean()), 4)

    done = text.copy()                         # places whose fault is already counted
    if known["pictures"]:
        good = 0
        became = [f["box"] for f in faults if f["kind"] == "icon"]
        for q in sorted(truth["pictures"], key=lambda q: area(q["box"])):
            x0, y0, x1, y1 = q["box"]
            free = ~done[y0:y1, x0:x1]
            if q["kind"] in ("icon", "emoji", "control"):
                free = np.ones_like(free)
                fill(free, [(w["box"][0] - x0, w["box"][1] - y0, w["box"][2] - x0, w["box"][3] - y0)
                            for w in truth["words"]], (x1 - x0, y1 - y0), 1, False)
            bad = seen[y0:y1, x0:x1] & free
            live = q.get("text") and any(w["text"] == q["text"] and iou(w["box"], q["box"]) > 0.4 for w in page["words"])
            as_word = any(inside(middle(b), q["box"], 2) for b in became) and max(x1 - x0, y1 - y0) <= 64
            small = max(x1 - x0, y1 - y0) <= 64
            limit = max(0.15 * free.sum(), 8) if small else max(0.01 * free.sum(), 60)
            if bad.sum() > limit and not live:
                if not as_word:                # its fault is counted as a word already
                    faults.append(fault("pictures", "damaged", q["box"], f"{q['kind']} {bad.sum() / max(free.sum(), 1):.0%}"))
                if small:
                    done[y0:y1, x0:x1] = True
                else:                          # its largest damaged place; others inside are blemishes
                    done |= largest(bad, (x0, y0), done.shape)
            elif not as_word:
                good += 1
        out["pictures"] = dict(right=good, all=len(truth["pictures"]))
        faults += [fault("pictures", "patch", b, seen=False) for b in patches(truth, page, faults)]

    # The outline and shadow of a box that is wrong already.
    d = lab_image(truth["frame"]) - lab_image(page["frame"])
    for f in faults:
        if f["group"] == "boxes" and not f["seen"]:
            f.pop("near", None)                # nothing to see, so nothing to leave out
        elif f["group"] == "boxes":
            x0, y0, x1, y1 = whole(f["box"], size, 6)
            ring = np.zeros(seen.shape, bool)
            ring[y0:y1, x0:x1] = True
            if f["kind"] == "edges":           # where only one of the two boxes is
                both = [(max(a[0], b[0]) + 6, max(a[1], b[1]) + 6, min(a[2], b[2]) - 6, min(a[3], b[3]) - 6)
                        for a, b in [(f["box"], f.pop("near"))]]
                fill(ring, [b for b in both if area(b)], size, 0, False)
            elif f["kind"] == "split" and x1 - x0 > 24 and y1 - y0 > 24:
                ring[y0 + 12:y1 - 12, x0 + 12:x1 - 12] = False
            elif f["kind"] in ("lost", "picture"):   # its outline and its missing colour, not what stands in it
                if x1 - x0 > 30 and y1 - y0 > 30:
                    inner = np.zeros(seen.shape, bool)
                    inner[y0 + 12:y1 - 12, x0 + 12:x1 - 12] = True
                    ring &= ~inner
                    part = np.s_[y0:y1, x0:x1]
                    ring[part] |= explained(d[part], (seen & inner & ~text)[part])
            f.pop("near", None)
            done |= ring
    rest = visible(truth["frame"], page["frame"], done) & ~done
    near = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(near)
    found_here = []
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k, :4])
        real = int((rest[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == k)).sum())
        if real >= SMALLEST:
            found_here.append(((x, y, x + w, y + h), real))
    faults += [fault("page", "blemish", b, f"{pixels} px") for b, pixels in gather(found_here, truth, text)]
    out["blemishes"] = sum(f["group"] == "page" for f in faults)
    out["visible_share"] = round(float(seen.mean()), 4)
    out["faults"] = faults
    out["clean"] = not faults
    return out


def total(results):
    """The sum over pages: shares, the worst page of each kind, and how many pages are clean."""
    out = dict(pages=len(results), clean=sum(r.get("clean", False) for r in results),
               faults=sum(len(r.get("faults", [])) for r in results),
               seen=sum(f["seen"] for r in results for f in r.get("faults", [])))
    for g in ("words", "boxes", "pictures"):
        have = [r[g] for r in results if g in r and r[g]["all"]]
        out[g] = dict(right=sum(h["right"] for h in have), all=sum(h["all"] for h in have),
                      worst=round(min((h["right"] / h["all"] for h in have), default=1), 4))
    kinds = {}
    for r in results:
        for f in r.get("faults", []):
            key = f"{f['group']}: {f['kind']}"
            kinds[key] = kinds.get(key, 0) + 1
    out["kinds"] = dict(sorted(kinds.items(), key=lambda kv: -kv[1]))
    return out
