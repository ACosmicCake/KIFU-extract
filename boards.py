"""Finding go diagrams on a page and reading what is printed on them.

read_boards(page) returns one dict per diagram:

  box      (x0, y0, x1, y1) on the page, in points
  size     9, 13 or 19
  region   (column, row, columns, rows): the part of the board it shows
  fold     True if it runs into the dark fold of a scanned book
  sure     False if it is a guess where on the board that part lies
  stones   {(col, row): {color, num, marked, labelled}}; marked is False or a
           shape, labelled means there is a number, num is None if unreadable
  letters  {(col, row): "a"}
  shapes   {(col, row): "square"} on empty points

Every diagram is brought to the same scale (GRID pixels between lines) before
it is read, whatever the size of the book or the resolution of the scan.
"""
import os

# Pages are read in parallel, one process each; threads inside them only fight.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import cv2
import fitz
import numpy as np

cv2.setNumThreads(1)

DPI = 360   # for finding diagrams on the page
GRID = 44   # pixels between grid lines when reading one

GLYPHS = list("0123456789abcdefghk") + ["triangle", "square", "circle", "cross", "junk"]
SHAPES = ("triangle", "square", "circle", "cross")
DIGITS = "0123456789"
LETTERS = "abcdefghk"


# ---------------------------------------------------------------------------
# Ink and lines
# ---------------------------------------------------------------------------

def render(page, zoom, clip=None):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def darkness(gray):
    """Ink darkness relative to the local paper colour (0 = paper)."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    paper = cv2.dilate(small, np.ones((25, 25), np.uint8))  # brightest nearby pixel
    paper = cv2.GaussianBlur(paper, (0, 0), 5)
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(paper.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)


def ink_level(dark):
    """The darkness that counts as ink; lower for faint print."""
    marks = dark[dark > 25]
    return float(np.clip(0.5 * np.percentile(marks, 75), 28, 60)) if marks.size > 50 else 60.0


def line_masks(ink, length, bridge=1):
    """Long horizontal / vertical runs of ink. `bridge` closes gaps of up to
    that many pixels along the line first (faint scans break thin lines up)."""
    h = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8)) if bridge > 1 else ink
    v = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((bridge, 1), np.uint8)) if bridge > 1 else ink
    h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    v = cv2.morphologyEx(v, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    return h, v


def projection_peaks(proj, threshold):
    idx = np.where(proj > threshold)[0]
    if not len(idx):
        return []
    return [g.mean() for g in np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)]


def estimate_step(projections, lo=18, hi=130):
    """Distance between grid lines, from the line profiles of both axes: folded
    at the right distance, all lines fall together and the space between them
    stays empty. Returns (step, score)."""
    best = (0.0, 0.0)
    for step in np.concatenate([np.arange(lo, 60, 0.5), np.arange(60, hi, 1.0)]):
        score = 0
        for proj in projections:
            n = int(round(step))
            if len(proj) < 3 * n:
                return best
            phase = ((np.arange(len(proj)) % step) / step * n).astype(int)
            fold = np.bincount(phase, proj, n) / np.maximum(1, np.bincount(phase, minlength=n))
            fold = np.maximum(fold, np.roll(fold, 1))  # a line may straddle two bins
            k = int(fold.argmax())
            away = np.abs((np.arange(n) - k + n / 2) % n - n / 2) > 0.22 * n
            score += fold[k] - 1.5 * fold[away].max()
        if score > best[1] * 1.02:
            best = (float(step), float(score))
    return best


def fit_lattice(proj, step, lo, hi, cover):
    """Positions of the evenly spaced grid lines along one axis of a board.
    `proj` is the fraction of each pixel row/column covered by line pixels;
    only lines within lo..hi (the board's own extent) count. `cover` is the
    share of any ink: a line can be hidden under a full row of stones."""
    best = None
    for offset in np.arange(0, step, 0.5):
        pos = np.arange(offset, len(proj) - 1, step)
        score = np.interp(pos, np.arange(len(proj)), proj).sum()
        if best is None or score > best[0]:
            best = (score, pos)
    pos = best[1]
    present = [p for p in pos if lo - 8 <= p <= hi + 8 and (proj[max(0, int(p) - 2):int(p) + 3].max() > 0.2 or cover[max(0, int(p) - 1):int(p) + 2].min() > 0.4)]
    if len(present) < 2:
        return None
    pos = np.arange(present[0], present[-1] + step / 2, step)
    # Refine offset and spacing on the measured lines. The printed grid is
    # uniform, so fit one straight lattice: snapping lines one by one can lock
    # onto a row of stones instead.
    peaks = np.array(projection_peaks(proj, 0.2))
    k = np.arange(len(pos))
    for _ in range(2):
        if not len(peaks):
            break
        nearest = peaks[np.abs(peaks[None, :] - pos[:, None]).argmin(axis=1)]
        ok = np.abs(nearest - pos) < step * 0.25
        if ok.sum() < 3:
            break
        slope, icpt = np.polyfit(k[ok], nearest[ok], 1)
        fitted = icpt + slope * k
        # drop outliers (e.g. a stone row next to a faint line) and refit
        ok &= np.abs(nearest - fitted) < 3
        if ok.sum() >= 3:
            slope, icpt = np.polyfit(k[ok], nearest[ok], 1)
        pos = icpt + slope * k
    return pos


def has_stubs(lines_mask, ink, at, direction, step, crossing):
    """True if the crossing lines run on past the outermost line at `at`
    (the diagram is cut off there) rather than stopping (a board edge).
    Lines that end under a stone say nothing."""
    lo, hi = sorted((at + direction * 0.08 * step, at + direction * 0.25 * step))
    lo, hi = int(max(0, lo)), int(min(lines_mask.shape[0], hi))
    if hi <= lo:
        return False
    line = (lines_mask[lo:hi] > 0).all(axis=0)
    beside = ink[lo:hi].any(axis=0)
    off = int(round(0.17 * step))
    seen = runs_on = 0
    for c in crossing:
        c = int(round(c))
        sides = [beside[c + d] for d in (-off, off) if 0 <= c + d < len(beside)]
        if len(sides) < 2 or any(sides):
            continue
        seen += 1
        runs_on += line[max(0, c - 3):c + 4].any()
    return runs_on >= max(1, 0.1 * seen)  # a real edge shows none at all


# ---------------------------------------------------------------------------
# Diagrams
# ---------------------------------------------------------------------------

def deskewed_crop(dark, contour, level):
    """Crop a board out of the page, rotated so that its grid is axis-aligned."""
    x, y, w, h = cv2.boundingRect(contour)
    m = int(0.05 * max(w, h)) + 6
    x0, y0 = max(0, x - m), max(0, y - m)
    crop = dark[y0:y + h + m, x0:x + w + m]
    offset = (x - x0, y - y0)

    def rotated(img, angle):
        if angle == 0:
            return img
        rot = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1.0)
        return cv2.warpAffine(img, rot, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)

    small = cv2.resize(crop, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)

    def sharpness(angle):  # straight grid lines give a peaky row/column profile
        ink = (rotated(small, angle) > 0.75 * level).astype(np.float32)
        return sum(float((cv2.reduce(ink, axis, cv2.REDUCE_SUM) ** 2).sum()) for axis in (0, 1))

    best = max(np.arange(-2.4, 2.41, 0.6), key=sharpness)
    best = max((best + d for d in (-0.4, -0.2, 0, 0.2, 0.4)), key=sharpness)
    best = 0.0 if abs(best) < 0.05 else float(best)
    return rotated(crop, best), offset


def board_grid(img, offset, w, hgt, level, length, bridge):
    """Fit the grid of one (deskewed) board crop, or return None. The board
    occupies w x hgt pixels at `offset` in the crop (which has some margin)."""
    ink = (img > level).astype(np.uint8) * 255
    h, v = line_masks(ink, length, bridge)
    # Thicken the lines across their direction: the scan is not perfectly
    # straight, so one grid line wanders over a few pixel rows.
    hb = cv2.dilate(h, np.ones((7, 1), np.uint8))
    vb = cv2.dilate(v, np.ones((1, 7), np.uint8))
    hproj, vproj = (hb > 0).sum(axis=1) / w, (vb > 0).sum(axis=0) / hgt
    span = lambda proj, a, n: proj[max(0, int(a) - 4):int(a + n) + 4]
    step, score = estimate_step([span(hproj, offset[1], hgt), span(vproj, offset[0], w)])
    if score < 0.25:
        return None
    body = ink[offset[1]:offset[1] + hgt, offset[0]:offset[0] + w] > 0
    cover_x, cover_y = np.zeros(ink.shape[1]), np.zeros(ink.shape[0])
    cover_x[offset[0]:offset[0] + w], cover_y[offset[1]:offset[1] + hgt] = body.mean(axis=0), body.mean(axis=1)
    xs = fit_lattice(vproj, step, offset[0], offset[0] + w, cover_x)
    ys = fit_lattice(hproj, step, offset[1], offset[1] + hgt, cover_y)
    if xs is None or ys is None or not (4 <= len(xs) <= 19 and 4 <= len(ys) <= 19) or len(xs) + len(ys) < 10:
        return None
    sx, sy = (xs[-1] - xs[0]) / (len(xs) - 1), (ys[-1] - ys[0]) / (len(ys) - 1)
    if not 0.8 < sx / sy < 1.25:
        return None
    return {"img": img, "xs": xs, "ys": ys, "step": (sx + sy) / 2, "level": level,
            "cut": (has_stubs(hb.T, ink.T, xs[0], -1, step, ys), has_stubs(vb, ink, ys[0], -1, step, xs),
                    has_stubs(hb.T, ink.T, xs[-1], 1, step, ys), has_stubs(vb, ink, ys[-1], 1, step, xs))}


def board_outlines(dark, level, fold, length):
    """Outlines of everything on the page that hangs together with grid lines."""
    ink = (dark > level).astype(np.uint8) * 255
    ink[fold > 0] = 0
    h, v = line_masks(ink, length)
    grid = cv2.dilate(h | v, np.ones((11, 11), np.uint8))
    # Stones interrupt the lines, but everything on a board touches something
    # else on it: add all ink that hangs together with the lines.
    n, blobs, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((3, 3), np.uint8)), connectivity=8)
    lines_in = np.bincount(blobs[(h | v) > 0], minlength=n)
    big = [0] + [255 * bool(lines_in[i] > 4 * length and min(stats[i, 2:4]) > DPI * 0.5 and max(stats[i, 2:4]) < 0.9 * max(dark.shape)) for i in range(1, n)]
    if any(big):
        grid |= np.array(big, np.uint8)[blobs]
    return cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def find_grids(dark, level):
    """Every board grid in an image: dicts with its lines and the crop `img`."""
    length = int(DPI * 0.2)
    # The shadow in the fold of a book is one solid area, larger than any stone.
    # Diagrams run into it, so take it away.
    ink = (cv2.resize(dark, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) > level).astype(np.uint8) * 255
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((75, 6), np.uint8))
    fold = cv2.resize(cv2.dilate(solid, np.ones((9, 9), np.uint8)), dark.shape[::-1], interpolation=cv2.INTER_NEAREST)
    # Where lines are printed faintly a board falls apart, so look for faint ones
    # first; the clear ones alone find boards that then run into something else.
    found, left_over = look(dark, 0.6 * level, level, fold, length)
    if left_over:
        more, _ = look(dark, level, level, fold, length)
        found += [m for m in more if not any(overlap(m["box"], b["box"]) for b in found)]
    return found


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def look(dark, line_level, level, fold, length):
    """(The boards among the outlines at `line_level`, how many are none)."""
    found, left_over = [], 0
    for c in board_outlines(dark, line_level, fold, length):
        x, y, w, hgt = cv2.boundingRect(c)
        if w < DPI * 0.5 or hgt < DPI * 0.5:  # narrow strips of a board are used too
            continue
        img, offset = deskewed_crop(dark, c, level)
        # Some diagrams are printed with broken (dotted) grid lines; bridging the
        # gaps only as a fallback keeps nearby caption text from turning into lines.
        own = ink_level(img)
        board = board_grid(img, offset, w, hgt, own, length, 1) or board_grid(img, offset, w, hgt, own, length, 9)
        if not board or min(np.ptp(board["xs"]) / w, np.ptp(board["ys"]) / hgt) < 0.8:  # faint lines at one side?
            faint = board_grid(img, offset, w, hgt, 0.6 * own, length, 1)
            if faint and (not board or np.ptp(faint["xs"]) * np.ptp(faint["ys"]) > 1.05 * np.ptp(board["xs"]) * np.ptp(board["ys"])):
                board = faint
        if board:
            board["box"] = (x, y, x + w, y + hgt)
            # Lines that vanish in the shadow look like the board's edge. If the
            # diagram is not cut off on the other side, it is on this one.
            cut = board["cut"]
            left, right = fold[y:y + hgt, max(0, x - 170):x + w // 4].any(), fold[y:y + hgt, x + 3 * w // 4:x + w + 170].any()
            board["fold"] = bool((left or right) and len(board["xs"]) < 19 and not cut[0] and not cut[2])
            if board["fold"]:
                board["cut"] = (left, cut[1], right and not left, cut[3])
            found.append(board)
        else:
            left_over += 1
    return found, left_over


def read_boards(page):
    zoom = min(DPI / 72, 5200 / max(page.rect.width, page.rect.height))
    dark = darkness(render(page, zoom))
    out = []
    for grid in find_grids(dark, ink_level(dark)):
        x0, y0, x1, y1 = box = [v / zoom for v in grid["box"]]
        fold = grid["fold"]
        if not 0.82 * GRID < grid["step"] < 1.2 * GRID:  # look again at reading scale
            z = zoom * GRID / grid["step"]
            m = 0.7 * grid["step"] / zoom
            near = darkness(render(page, z, fitz.Rect(x0 - m, y0 - m, x1 + m, y1 + m) & page.rect))
            again = [g for g in find_grids(near, ink_level(near)) if len(g["xs"]) >= len(grid["xs"]) - 1 and len(g["ys"]) >= len(grid["ys"]) - 1]
            if again:
                grid = max(again, key=lambda g: len(g["xs"]) * len(g["ys"]))
            else:  # stretch what we have
                f = GRID / grid["step"]
                grid = dict(grid, img=cv2.resize(grid["img"], None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR),
                            xs=grid["xs"] * f, ys=grid["ys"] * f, step=GRID)
        board = read_board(grid)
        board["box"], board["fold"] = tuple(box), fold
        out.append(board)
    return out


# ---------------------------------------------------------------------------
# Numbers, letters and shapes
# ---------------------------------------------------------------------------

_net = None


def glyph_features(mask):
    """A glyph's ink mask as the recogniser sees it: 24 x 24, shape kept."""
    h, w = mask.shape
    side = max(h, w)
    square = np.zeros((side, side), np.float32)
    square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = mask > 0
    return cv2.resize(square, (24, 24), interpolation=cv2.INTER_AREA if side > 24 else cv2.INTER_LINEAR).ravel()


def glyph_odds(masks):
    """Probability of every entry of GLYPHS for each mask."""
    global _net
    if _net is None:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "glyphs.npz")) as f:
            _net = [(f[f"w{i}"].astype(np.float32), f[f"b{i}"].astype(np.float32)) for i in range(len(f.files) // 2)]
    x = np.array([glyph_features(m) for m in masks])
    for i, (w, b) in enumerate(_net):
        x = x @ w + b
        if i < len(_net) - 1:
            x = np.maximum(x, 0)
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def pick(odds, names):
    """Best of some glyphs: (name, probability)."""
    i = max((GLYPHS.index(n) for n in names), key=lambda k: odds[k])
    return GLYPHS[i], float(odds[i])


def tight(mask):
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def label_glyphs(label, radius):
    """Split a label mask into glyphs (masks, left to right), dropping specks
    and leftover slivers of the stone's outline."""
    n, cc, stats, _ = cv2.connectedComponentsWithStats(label, connectivity=8)
    c = (label.shape[1] - 1) / 2.0
    yy, xx = np.mgrid[:label.shape[0], :label.shape[1]]
    reach = np.hypot(xx - c, yy - c)
    boxes = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 10 or reach[cc == i].min() > 0.55 * radius:
            continue
        x, y, w, h = stats[i, :4]
        boxes.append([x, y, x + w, y + h, [i]])
    boxes.sort()
    glyphs = []
    for b in boxes:  # merge pieces of one broken digit (overlapping columns)
        if glyphs and min(glyphs[-1][2], b[2]) - max(glyphs[-1][0], b[0]) > 0.5 * min(b[2] - b[0], glyphs[-1][2] - glyphs[-1][0]):
            g = glyphs[-1]
            glyphs[-1] = [min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3]), g[4] + b[4]]
        else:
            glyphs.append(b)
    masks = [np.isin(cc[g[1]:g[3], g[0]:g[2]], g[4]).astype(np.uint8) for g in glyphs]
    top = max((m.shape[0] for m in masks), default=0)
    return [m for m in masks if m.shape[0] > 0.4 * top]


def cuts(mask):
    """Ways to cut one blob into digits that touch: lists of pieces."""
    h, w = mask.shape
    ways = [[mask]]
    ink = mask.sum(axis=0)

    def valley(a, b):
        return a + int(np.argmin(ink[a:b])) if b > a else a

    if w > 0.8 * h:
        for a, b in ((0.35, 0.65), (0.25, 0.5), (0.5, 0.75)):
            c = valley(int(a * w), int(b * w))
            ways.append([mask[:, :c], mask[:, c:]])
    if w > 1.15 * h:
        c, d = valley(int(0.22 * w), int(0.45 * w)), valley(int(0.55 * w), int(0.78 * w))
        ways.append([mask[:, :c], mask[:, c:d], mask[:, d:]])
    return [[tight(p) for p in way] for way in ways if all(p.any() and p.shape[1] >= 3 for p in way)]


def read_label(glyphs):
    """What is printed on a stone: (number or None, shape or False, letter)."""
    whole = None
    if len(glyphs) == 1:
        whole = glyph_odds(glyphs)[0]
        shape, sure = pick(whole, SHAPES)
        if sure > 0.5:
            return None, shape, None
        letter, sure = pick(whole, LETTERS)
        if sure > 0.6 and sure > 2 * pick(whole, DIGITS)[1]:
            return None, False, letter
    text, worst = "", 1.0
    for g in glyphs:
        best = ("", 0.0)
        for way in cuts(g):
            read = [pick(o, DIGITS) for o in glyph_odds(way)]
            odds = min(p for _, p in read) * (1 if len(way) == 1 else 0.93)
            if odds > best[1]:
                best = ("".join(d for d, _ in read), odds)
        text += best[0]
        worst = min(worst, best[1])
    if worst > 0.45 and text and text[0] != "0" and len(text) <= 3:
        return int(text), False, None
    if whole is not None and pick(whole, SHAPES)[1] > 0.3:
        return None, pick(whole, SHAPES)[0], None
    return None, False, None


def read_mark(ink, cx, cy, step):
    """The letter or shape printed on an empty point, or None. The grid lines
    stop short of it, so it stands free of everything around it."""
    half = int(round(step * 0.5))
    patch = ink[cy - half:cy + half + 1, cx - half:cx + half + 1].astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
    size = patch.shape[0]
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        free = x > 0 and y > 0 and x + w < size and y + h < size
        central = abs(x + w / 2 - size / 2) < 0.2 * step and abs(y + h / 2 - size / 2) < 0.2 * step
        if free and central and 0.22 * step < h < 0.85 * step and 0.15 * step < w < 0.85 * step:
            if best is None or area > best[1]:
                best = (i, area)
    if best is None:
        return None
    x, y, w, h, area = stats[best[0]]
    glyph = cc[y:y + h, x:x + w] == best[0]
    # A bit of broken grid line: nearly all of it on the lines themselves.
    ys, xs = np.nonzero(glyph)
    on_lines = (np.abs(xs + x - half) <= 3) | (np.abs(ys + y - half) <= 3)
    if on_lines.mean() > 0.8:
        return None
    name, sure = pick(glyph_odds([glyph.astype(np.uint8)])[0], tuple(LETTERS) + SHAPES)
    return name if sure > 0.7 else None


# ---------------------------------------------------------------------------
# Stones
# ---------------------------------------------------------------------------

CIRCLE = np.linspace(0, 2 * np.pi, 64, endpoint=False)
REACH = {r: np.array([(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]) for r in (5, 9)}


def stone_outline(ink, cx, cy, step, color, reach=5):
    """Locate a stone's printed circle near (cx, cy): returns (cx, cy, radius).
    The radius is fixed: letting it vary makes touching neighbours win."""
    r = (0.48 if color == "B" else 0.46) * step
    spots = REACH[reach]

    def on(rr):  # share of ink on a circle of radius rr around every spot
        ys = np.round(cy + spots[:, 1:2] + rr * np.sin(CIRCLE)).astype(int)
        xs = np.round(cx + spots[:, 0:1] + rr * np.cos(CIRCLE)).astype(int)
        return ink[ys, xs].mean(axis=1)

    if color == "B":  # solid disc: ink inside the edge, paper outside
        score = on(r - 2) - on(r + 3)
    else:             # thin ring
        score = on(r) - 0.5 * (on(r - 3) + on(r + 3))
    dx, dy = spots[int(np.argmax(np.round(score, 9)))]
    return cx + int(dx), cy + int(dy), r


def read_board(grid):
    """Read every intersection of a grid."""
    dark, xs, ys, step = grid["img"], grid["xs"], grid["ys"], grid["step"]
    R = int(round(step * 0.7))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    dist = np.hypot(xx, yy)
    disc = dist < 0.42 * step
    # Inside a black stone's rim there is solid ink, apart from the printed
    # number: tall single digits reach into the top and bottom of this ring,
    # wide two-digit numbers into its sides, so test both separately.
    annulus = (dist > 0.30 * step) & (dist < 0.42 * step)
    # Opposite sides count together: a black neighbour can only fill one.
    arcs = [[annulus & (a > 0.7 * dist), annulus & (-a > 0.7 * dist)] for a in (yy, xx)]
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)

    def ring(lo, hi):
        radii = np.linspace(lo, hi, 9) * step
        return (np.round(np.outer(np.sin(angles), radii)).astype(int),
                np.round(np.outer(np.cos(angles), radii)).astype(int))

    def ring_fraction(x, y, offsets):  # share of directions crossing an outline
        return ink[y + offsets[0], x + offsets[1]].any(axis=1).mean()

    # A wide band finds outlines even when the stone sits a few pixels off
    # the intersection; the narrow one confirms it around the located stone.
    wide_ring, narrow_ring = ring(0.30, 0.62), ring(0.38, 0.54)

    ink = cv2.copyMakeBorder(dark, 2 * R, 2 * R, 2 * R, 2 * R, cv2.BORDER_CONSTANT, value=0) > grid["level"]
    stones, letters, shapes, stars = {}, {}, {}, []
    d = int(round(0.085 * step))

    def empty(i, j, cx, cy):
        near = ink[cy - 3:cy + 4, cx - 3:cx + 4]
        corners = [near[3 + a, 3 + b] and ink[cy + a * d // 3, cx + b * d // 3] for a in (-3, 3) for b in (-3, 3)]
        mark = read_mark(ink, cx, cy, step)
        if mark in SHAPES:
            shapes[(i, j)] = mark
        elif mark:
            letters[(i, j)] = mark
        elif all(corners):
            stars.append((i, j))

    for j in range(len(ys)):
        for i in range(len(xs)):
            cx, cy = int(round(xs[i])) + 2 * R, int(round(ys[j])) + 2 * R
            patch = ink[cy - R:cy + R + 1, cx - R:cx + R + 1]
            if patch[disc].mean() < 0.5 and ring_fraction(cx, cy, wide_ring) < 0.6:
                empty(i, j, cx, cy)
                continue
            # Stones are not always printed exactly on the intersection, so
            # decide the colour only once the stone itself has been located.
            sx, sy, r = stone_outline(ink, cx, cy, step, "B")
            patch = ink[sy - R:sy + R + 1, sx - R:sx + R + 1]
            if patch[disc].mean() > 0.48 and any(min(a, b) > 0.5 and a + b > 1.4 for a, b in ((patch[m].mean(), patch[n].mean()) for m, n in arcs)):
                color = "B"
            else:
                color = "W"
                sx, sy, r = stone_outline(ink, cx, cy, step, "W")
                if ring_fraction(sx, sy, narrow_ring) < 0.5:  # printed further off the grid?
                    sx, sy, r = stone_outline(ink, cx, cy, step, "W", reach=9)
                # Scanned outlines can have gaps, while an empty point boxed in
                # by four stones only reaches about 0.35 here.
                if ring_fraction(sx, sy, narrow_ring) < 0.5:
                    empty(i, j, cx, cy)
                    continue
                patch = ink[sy - R:sy + R + 1, sx - R:sx + R + 1]
            stone = {"color": color, "num": None, "marked": False, "labelled": False}

            # Label pixels: paper inside a black stone, ink inside a white one.
            label = (~patch if color == "B" else patch) & (dist < r - 3)
            glyphs = label_glyphs(label.astype(np.uint8), r)
            area = sum(int(g.sum()) for g in glyphs)
            tall = any(g.shape[0] > 0.6 * r for g in glyphs)  # not just a speck
            if area > 0.03 * np.pi * r * r and tall:
                stone["num"], stone["marked"], letter = read_label(glyphs)
                if letter:
                    letters[(i, j)] = letter
                stone["labelled"] = not stone["marked"] and not letter
            stones[(i, j)] = stone

    size, col, row, sure = place(len(xs), len(ys), grid["cut"], stars)
    move = lambda items: {(i + col, j + row): v for (i, j), v in items.items()}
    return {"size": size, "region": (col, row, len(xs), len(ys)), "sure": sure,
            "stones": move(stones), "letters": move(letters), "shapes": move(shapes)}


def place(columns, rows, cut, stars):
    """Where a diagram lies on the board: (size, first column, first row, sure).
    `cut` tells which sides (left, top, right, bottom) are not board edges."""
    left, top, right, bottom = cut
    if not any(cut) and columns == rows and columns < 19:
        return columns, 0, 0, columns in (9, 13)

    def along(n, cut_before, cut_after, dots):
        options = range(0, 20 - n)
        fits = [o for o in options if all(o + s in (3, 9, 15) for s in dots)] if dots else []
        edge = 0 if n == 19 or (cut_after and not cut_before) else 19 - n if cut_before and not cut_after else None
        if edge is not None:
            # Several star points that all disagree beat a misjudged edge.
            if fits and edge not in fits and len(dots) > 1:
                return min(fits, key=lambda o: abs(o - edge)), len(fits) == 1
            return edge, True
        if fits:
            middle = (19 - n) / 2
            return min(fits, key=lambda o: abs(o - middle)), len(fits) == 1
        return (19 - n) // 2 if cut_before else 0, False

    col, sure_col = along(columns, left, right, sorted({i for i, _ in stars}))
    row, sure_row = along(rows, top, bottom, sorted({j for _, j in stars}))
    return 19, col, row, sure_col and sure_row
