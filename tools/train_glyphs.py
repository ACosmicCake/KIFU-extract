"""Train the recogniser for what is printed on stones and empty points.

    python tools/train_glyphs.py [real.pkl]     (needs scikit-learn and Pillow)

real.pkl may hold glyphs cut from real books: a list of (name, mask).

Glyphs are drawn with this computer's fonts, then blurred, shrunk and
thickened the way scans do it. Writes glyphs.npz, which boards.py uses with
numpy alone.
"""
import functools
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from boards import GLYPHS, glyph_features

rng = np.random.default_rng(7)
SKIP = ("wing", "webd", "symbol", "marlett", "mdl2", "icon", "emoji", "bssym", "outlook", "refspcl", "refsan", "mtextra", "sansserifcollection",
        "script", "brush", "vlad", "chiller", "jokerman", "ravie", "curlz", "old", "gigi", "parch", "magneto", "mistral", "freesc", "kuns", "harl",
        "palsc", "viner", "vivald", "playbill", "stencil", "snap", "showg", "ink", "juice", "itc", "bauhs", "broad", "cooper", "algeria", "castel",
        "colon", "felix", "goud", "engr", "impri", "informal", "matura", "niag", "onyx", "poor", "pristina", "rage", "tempsitc", "papyrus", "hatten",
        "javatext", "himalaya", "mmrtext", "monbaiti", "msyi", "ntailu", "phagspa", "taile", "gadugi", "ebrima", "nirmala", "leelaw", "holo", "segoepr", "segoesc")


def fonts():
    out = []
    for f in sorted(glob.glob(r"C:\Windows\Fonts\*.ttf") + glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)):
        if not any(s in os.path.basename(f).lower() for s in SKIP):
            try:
                ImageFont.truetype(f, 40).getbbox("8")
                out.append(f)
            except OSError:
                pass
    return out


@functools.lru_cache(None)
def load(font, size):
    return ImageFont.truetype(font, size)


def draw_text(font, text, size=96):
    f = load(font, size)
    im = Image.new("L", (size * 3, size * 2), 0)
    ImageDraw.Draw(im).text((size, size // 3), text, font=f, fill=255)
    return np.array(im)


def draw_symbol(name):
    im = np.zeros((160, 160), np.uint8)
    t = int(rng.integers(5, 20))
    c, r = 80, 48
    if name == "triangle":
        h = r * rng.uniform(0.85, 1.15)
        pts = np.array([[c, c - h], [c - r, c + h * 0.75], [c + r, c + h * 0.75]], int)
        cv2.polylines(im, [pts], True, 255, t) if rng.random() < 0.85 else cv2.fillPoly(im, [pts], 255)
    elif name == "square":
        cv2.rectangle(im, (c - r, c - r), (c + r, c + r), 255, t if rng.random() < 0.8 else -1)
    elif name == "circle":
        cv2.circle(im, (c, c), r, 255, t if rng.random() < 0.8 else -1)
    else:
        cv2.line(im, (c - r, c - r), (c + r, c + r), 255, t)
        cv2.line(im, (c - r, c + r), (c + r, c - r), 255, t)
    return im


def spoil(im):
    """What printing and scanning do to a glyph: returns its ink mask at the
    size boards.py works at, or None if nothing is left."""
    ys, xs = np.nonzero(im)
    if not len(ys):
        return None
    im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = cv2.copyMakeBorder(im, 24, 24, 24, 24, cv2.BORDER_CONSTANT)
    h, w = im.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.normal(0, 3), 1)
    m[0, 1] += rng.normal(0, 0.05)
    im = cv2.warpAffine(im, m, (w, h))
    if rng.random() < 0.35:
        k = np.ones((int(rng.integers(2, 8)),) * 2, np.uint8)
        im = cv2.dilate(im, k) if rng.random() < 0.6 else cv2.erode(im, k)
    target = rng.uniform(13, 30)  # height at 44 pixels per grid step
    z = target / (h - 48)
    low = z / rng.choice([1, 1, 1.5, 2, 3, 4], p=[.3, .15, .2, .15, .15, .05])
    size = lambda f: (max(3, int(w * f)), max(3, int(h * f)))
    im = cv2.resize(cv2.GaussianBlur(im, (0, 0), max(0.3, 0.45 / low)), size(low), interpolation=cv2.INTER_AREA).astype(np.float32)
    im += rng.normal(0, rng.uniform(0, 22), im.shape)
    im = cv2.resize(im, size(z), interpolation=cv2.INTER_LINEAR if rng.random() < 0.7 else cv2.INTER_CUBIC)
    im = im * rng.uniform(0.7, 1.1)
    mask = (im > rng.uniform(70, 150)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    keep = [i for i in range(1, n) if st[i, 4] >= 0.12 * st[1:, 4].max()]
    mask = np.isin(cc, keep).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return mask if min(mask.shape) >= 3 else None


def junk(all_fonts):
    """Pieces the splitter may cut wrongly: two digits at once, or half of one."""
    f = all_fonts[rng.integers(len(all_fonts))]
    if rng.random() < 0.5:
        return draw_text(f, str(rng.integers(10, 100)))
    im = draw_text(f, str(rng.integers(0, 10)))
    xs = np.nonzero(im.any(axis=0))[0]
    if not len(xs):
        return im
    cut = xs[0] + int((xs[-1] - xs[0]) * rng.uniform(0.35, 0.65))
    im[:, cut:] = 0 if rng.random() < 0.5 else im[:, cut:]
    if im[:, cut:].any():
        im[:, :cut] = 0
    return im


def dataset(n, all_fonts, real=()):
    kinds = {}
    for name, mask in real:
        kinds.setdefault(name, []).append(mask)
    x, y = [], []
    while len(x) < n:
        name = GLYPHS[rng.integers(len(GLYPHS))]
        if name in kinds and rng.random() < 0.35:
            mask = kinds[name][rng.integers(len(kinds[name]))]
            im = cv2.resize(mask * 255, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            if rng.random() < 0.4:  # as it is
                x.append(glyph_features(mask))
                y.append(GLYPHS.index(name))
                continue
        elif name == "junk":
            im = junk(all_fonts)
        elif len(name) > 1:
            im = draw_symbol(name)
        else:
            text = name.upper() if name.isalpha() and rng.random() < 0.5 else name
            im = draw_text(all_fonts[rng.integers(len(all_fonts))], text)
        mask = spoil(im)
        if mask is not None:
            x.append(glyph_features(mask))
            y.append(GLYPHS.index(name))
    return np.array(x, np.float32), np.array(y)


def part(args):
    global rng
    seed, n, real = args
    rng = np.random.default_rng(seed)
    return dataset(n, fonts(), real)


def big_dataset(n, real, seed, workers=6):
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(part, [(seed + i, n // workers, real) for i in range(workers)]))
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])


def main():
    print(len(fonts()), "fonts")
    real = pickle.load(open(sys.argv[1], "rb")) if len(sys.argv) > 1 else []
    x, y = big_dataset(132000, real, 100)
    print("data", x.shape)
    net = MLPClassifier((256, 128), batch_size=256, learning_rate_init=0.0012, alpha=1e-4, max_iter=20, verbose=True, random_state=1)
    net.fit(x, y)
    tx, ty = big_dataset(6000, [], 900)
    print("accuracy on new glyphs:", round(net.score(tx, ty), 4))
    if real:
        x, y = np.array([glyph_features(m) for _, m in real], np.float32), np.array([GLYPHS.index(n) for n, _ in real])
        print("on the real ones:", round(net.score(x, y), 4))
    out = os.path.join(os.path.dirname(__file__), "..", "glyphs.npz")
    np.savez_compressed(out, **{f"w{i}": w.astype(np.float16) for i, w in enumerate(net.coefs_)},
                        **{f"b{i}": b.astype(np.float16) for i, b in enumerate(net.intercepts_)})
    print(os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
