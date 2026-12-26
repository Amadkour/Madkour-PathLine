"""IAM line data: download cache, preprocessing, augmentation, batching, metrics."""

import glob
import io
import os
import sys
import pickle
import random
import re

import editdistance
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# input line height; --height N on the command line (train.py) sets it for the
# whole process, DataLoader workers included (they get the same argv), D97
HEIGHT = int(sys.argv[sys.argv.index("--height") + 1]) if "--height" in sys.argv else 64


# D149 (2026-12-09): a second / third dataset for the paper. Environment variable AHD_DATA picks it; the default "iam" keeps
# every path and cache name of the earlier runs unchanged.
RAW = {"iam": "iam_line", "rimes": "rimes_line", "muharaf": "muharaf"}
DATASET = (sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv   # like --height: DataLoader workers see the same argv
           else os.environ.get("AHD_DATA", "iam"))
assert DATASET in RAW, DATASET
# D158 (2026-12-10): --clean-text 1 = NFC, tab / newline -> space, runs of spaces collapsed (labels only);
# --xscale s = line images stretched in width by s. Both read from argv like --data, applied after the cache.
CLEAN = int(sys.argv[sys.argv.index("--clean-text") + 1]) if "--clean-text" in sys.argv else 0
XSCALE = float(sys.argv[sys.argv.index("--xscale") + 1]) if "--xscale" in sys.argv else 1.0


def clean_text(s):
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", s).split())


def load_split(split, height=HEIGHT, prep="none", clean=None, xscale=None):
    """load_split_cached + the D158 options (defaults: the process argv)."""
    clean = CLEAN if clean is None else clean
    xscale = XSCALE if xscale is None else xscale
    items = load_split_cached(split, height, prep)
    if clean:
        items = [(a, clean_text(t)) for a, t in items]
        items = [(a, t) for a, t in items if t]
    if xscale and abs(xscale - 1.0) > 1e-6:
        items = [(np.asarray(Image.fromarray(a).resize((max(8, round(a.shape[1] * xscale)), a.shape[0]), Image.BILINEAR)), t)
                 for a, t in items]
    return items



def _parquets(split):
    pats = [f"{ROOT}/data/raw/{RAW[DATASET]}/**/{split}-*.parquet",
            f"{ROOT}/data/raw/{RAW[DATASET]}/**/{split}*.parquet"]
    for p in pats:
        files = sorted(glob.glob(p, recursive=True))
        if files:
            return files
    raise FileNotFoundError(f"no parquet for split {split}")


def _contrast(a):
    """Background (20th pct) -> 0, ink (99th pct) -> 255; range floor 40."""
    x = a.astype(np.float32)
    lo, hi = np.percentile(x, 20), np.percentile(x, 99)
    return np.clip((x - lo) * 255.0 / max(hi - lo, 40.0), 0, 255).astype(np.uint8)


def _shear(a, s):
    """Shift row r by s * (r - h/2) columns (s > 0 undoes a right slant)."""
    h, w = a.shape
    pad = int(np.ceil(abs(s) * h / 2)) + 1
    im = Image.fromarray(a).transform(
        (w + 2 * pad, h), Image.AFFINE, (1, s, -pad - s * h / 2, 0, 1, 0), Image.BILINEAR)
    out = np.asarray(im, dtype=np.uint8)
    cols = np.where(out.max(0) > 40)[0]
    return out[:, max(0, cols[0] - 4): cols[-1] + 5] if len(cols) else out


_SHEARS = np.linspace(-1, 1, 21)
_OFFS = {}


def _deslant_shear(a):
    """Shear (search -1..1) that makes strokes most vertical: maximises the
    sum of squared column ink counts (D58). D131: rows that share an offset
    are added first (contiguous ranges, via a row cumsum) in int64, so every
    sum is exact and the choice is the same as the old row-by-row float loop
    (checked on every test and validation line), about 1.7x faster."""
    h, w = a.shape
    if h not in _OFFS:
        _OFFS[h] = [np.array([int(round(s * (r - h / 2))) + h for r in range(h)]) for s in _SHEARS]
    C = np.zeros((h + 1, w), np.int64)
    np.cumsum(a, 0, dtype=np.int64, out=C[1:])
    best, bs = -1, 0.0
    for s, off in zip(_SHEARS, _OFFS[h]):
        col = np.zeros(w + 2 * h, np.int64)
        st = np.flatnonzero(np.r_[True, off[1:] != off[:-1]])
        for i0, i1 in zip(st, np.r_[st[1:], h]):
            o = off[i0]
            col[o: o + w] += C[i1] - C[i0]
        v = int((col * col).sum())
        if v > best:
            best, bs = v, s
    return bs


def _deslant(a):
    bs = _deslant_shear(a)
    return _shear(a, -bs) if abs(bs) > 0.05 else a


def _size(a, target=24.0):
    """Shrink lines whose central 80 % of ink is taller than `target` px and
    put the ink centre on the middle row; never crops (scale <= 1), D58."""
    h, w = a.shape
    rm = a.astype(np.float32).sum(1)
    c = np.cumsum(rm) / max(rm.sum(), 1.0)
    span = max(1, np.searchsorted(c, 0.9) - np.searchsorted(c, 0.1))
    k = float(np.clip(target / span, 0.7, 1.0))
    if k > 0.98:
        return a
    nh, nw = max(8, round(h * k)), max(8, round(w * k))
    small = np.asarray(Image.fromarray(a).resize((nw, nh), Image.BILINEAR))
    centre = np.searchsorted(c, 0.5) * k
    top = int(np.clip(round(h / 2 - centre), 0, h - nh))
    out = np.zeros((h, nw), dtype=np.uint8)
    out[top: top + nh] = small
    return out


def preprocess(a, prep):
    """prep: letters c (contrast), d (deslant), s (size); "" or "none" = raw."""
    if "c" in prep:
        a = _contrast(a)
    if "d" in prep:
        a = _deslant(a)
    if "s" in prep:
        a = _size(a)
    return a


def load_split_cached(split, height=HEIGHT, prep="none"):
    """Returns a list of (uint8 image [h, w] with ink high, text). Cached; the
    cache name holds the height AND the preprocessing (D58)."""
    tag = "" if prep in ("", "none") else f"_{prep}"
    cache = f"{ROOT}/data/processed/{DATASET}_h{height}{tag}_{split}.pkl"
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    if tag:
        items = [(preprocess(a, prep), t) for a, t in load_split_cached(split, height)]
        with open(cache, "wb") as f:
            pickle.dump(items, f)
        return items
    import pyarrow.parquet as pq
    items = []
    for path in _parquets(split):
        table = pq.read_table(path).to_pydict()
        for img, text in zip(table["image"], table["text"]):
            if not text or not text.strip():        # D149: Muharaf has rows without a transcription
                continue
            im = Image.open(io.BytesIO(img["bytes"])).convert("L")
            w = max(8, round(im.width * height / im.height))
            im = im.resize((w, height), Image.BILINEAR)
            items.append((255 - np.asarray(im, dtype=np.uint8), text))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(items, f)
    return items


class Charset:
    """Index 0 is the CTC blank."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_texts(cls, texts):
        return cls(sorted(set("".join(texts))))

    def __len__(self):
        return len(self.chars) + 1

    def encode(self, text):
        return [self.index[c] for c in text if c in self.index]

    def decode(self, ids):
        return "".join(self.chars[i - 1] for i in ids if i > 0)


def augment(img, rng, s=1.0, wx=0.1):
    """Random affine (rotation, shear, width scale) + ink thickness.
    s scales the ranges; s > 1 also shifts the line up/down and adds noise.
    wx: half-range of the width scale (default 0.1 = the original 0.9-1.1;
    Retsinas et al.'s released code uses 0.25), fable_review R3."""
    h, w = img.shape
    im = Image.fromarray(img)
    sx = rng.uniform(1 - wx * s, 1 + wx * s)
    shear = rng.uniform(-0.4 * s, 0.4 * s)
    ang = np.deg2rad(rng.uniform(-3 * s, 3 * s))
    nw = max(8, int(w * sx))
    pad = int(abs(shear) * h) + int(abs(np.sin(ang)) * nw) + 2
    ca, sa = np.cos(ang), np.sin(ang)
    # inverse map: output (u, v) -> input (x, y)
    a, b = ca / sx, (sa + shear) / sx
    c = -sa
    d = ca
    cx, cy = (nw + pad) / 2, h / 2
    ix, iy = w / 2, h / 2
    coeffs = (a, b, ix - a * cx - b * cy, c, d, iy - c * cx - d * cy)
    im = im.transform((nw + pad, h), Image.AFFINE, coeffs, Image.BILINEAR)
    out = np.asarray(im, dtype=np.uint8)
    cols = np.where(out.max(0) > 40)[0]
    if len(cols):
        out = out[:, max(0, cols[0] - 4): cols[-1] + 5]
    if s > 1:
        dy = rng.randint(-int(3 * s), int(3 * s))
        out = np.roll(out, dy, axis=0)
        if dy > 0:
            out[:dy] = 0
        elif dy < 0:
            out[dy:] = 0
        noise = np.random.default_rng(rng.randrange(2**31)).normal(0, 6 * s, out.shape)
        out = np.clip(out + noise, 0, 255).astype(np.uint8)
    return out


# ---- Extra augmentation (Phase 2 of notes/fable_master_plan.md, D69) -------
# Every one is off by default, so older runs train exactly as before.


def _segments(img, min_gap=6):
    """Column spans of ink separated by blank gaps of >= min_gap columns."""
    ink = img.max(0) > 40
    spans, start, gap = [], None, 0
    for x, on in enumerate(ink):
        if on:
            if start is None:
                start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                spans.append((start, x - gap + 1))
                start, gap = None, 0
    if start is not None:
        spans.append((start, len(ink) - gap))
    return spans


def local_stretch(img, rng):
    """Per-word random width (0.8-1.2) and slant (+-0.15): writers vary
    letter width and slant inside one line."""
    h, w = img.shape
    spans = _segments(img)
    if len(spans) < 2:
        return img
    bg = int(np.median(img))
    parts, prev = [], 0
    for a, b in spans:
        parts.append(img[:, prev:a])                     # the gap, unchanged
        seg = Image.fromarray(np.ascontiguousarray(img[:, a:b]))
        sx, sh = rng.uniform(0.8, 1.2), rng.uniform(-0.15, 0.15)
        nw = max(2, int((b - a) * sx))
        pad = int(abs(sh) * h) + 1
        cx, cy = (nw + pad) / 2, h / 2
        # inverse map output (u, v) -> input (x, y), centred on both
        coeffs = (1 / sx, sh / sx, (b - a) / 2 - cx / sx - sh / sx * cy,
                  0, 1, 0)
        parts.append(np.asarray(seg.transform((nw + pad, h), Image.AFFINE,
                                              coeffs, Image.BILINEAR, fillcolor=bg)))
        prev = b
    parts.append(img[:, prev:])
    return np.concatenate(parts, 1).astype(np.uint8)


def perspective(img, rng, p):
    """Keystone: each corner moves by up to p * height."""
    h, w = img.shape
    d = lambda: rng.uniform(-p * h, p * h)
    quad = (d(), d(), d(), h + d(), w + d(), h + d(), w + d(), d())
    return np.asarray(Image.fromarray(img).transform(
        (w, h), Image.QUAD, quad, Image.BILINEAR, fillcolor=int(np.median(img))), dtype=np.uint8)


def warp(img, rng, s):
    """Smooth random elastic warp: displacement N(0, s px) on a grid with a
    control point every ~16 px, interpolated in between (Wigington et al. 2017)."""
    h, w = img.shape
    gx, gy = max(2, w // 16 + 1), 3
    g = np.random.default_rng(rng.randrange(2**31))
    disp = torch.from_numpy(g.normal(0, s, (1, 2, gy, gx)).astype(np.float32))
    disp = torch.nn.functional.interpolate(disp, size=(h, w), mode="bilinear",
                                           align_corners=True)
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32), indexing="ij")
    px = (xs + disp[0, 0]) / max(1, w - 1) * 2 - 1
    py = (ys + disp[0, 1]) / max(1, h - 1) * 2 - 1
    grid = torch.stack([px, py], -1)[None]
    bg = float(np.median(img))
    x = torch.from_numpy(img.astype(np.float32) - bg)[None, None]
    out = bg + torch.nn.functional.grid_sample(x, grid, mode="bilinear",
                                          padding_mode="zeros", align_corners=True)
    return out[0, 0].clamp(0, 255).numpy().astype(np.uint8)


def blots(img, rng):
    """1-3 random blots (Shonenkov et al. 2021): paper-coloured smudges that
    erase part of a stroke, or faint ink spots."""
    from PIL import ImageDraw
    h, w = img.shape
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for _ in range(rng.randint(1, 3)):
        r = rng.uniform(0.05, 0.15) * h
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        e = (cx - r, cy - r * rng.uniform(0.5, 1), cx + r, cy + r * rng.uniform(0.5, 1))
        dr.ellipse(e, fill=0 if rng.random() < 0.5 else rng.randint(60, 140))
    return np.asarray(im, dtype=np.uint8)


def size_jitter(img, rng, lo, hi):
    """Whole-line size change inside the fixed-height canvas (fable_review R3):
    the line is resized by k in [lo, hi] (both axes) and put back on a canvas
    of the same height: a smaller line lands at a random height, a larger one
    is cropped around its ink, and k never grows past what the ink rows allow.
    Our pipeline always stretches a line crop to the full height, so the model
    never sees one writer's letters at two sizes; Retsinas et al.'s code draws
    0.75-1.25 for every training line."""
    h, w = img.shape
    rows = np.where(img.max(1) > 40)[0]
    if not len(rows):
        return img
    ink = rows[-1] - rows[0] + 1
    k = rng.uniform(lo, max(lo, min(hi, h / (ink + 4.0))))
    if abs(k - 1) < 0.02:
        return img
    nh, nw = max(8, round(h * k)), max(8, round(w * k))
    small = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.full((h, nw), int(np.median(img)), dtype=np.uint8)
    if nh <= h:
        top = rng.randint(0, h - nh)
        out[top: top + nh] = small
    else:
        c = (rows[0] + rows[-1] + 1) / 2 * k
        top = int(np.clip(round(c - h / 2), 0, nh - h))
        out[:] = small[top: top + h]
    return out


class StackMix:
    """StackMix-lite (fable_review R1; Shonenkov et al. 2021, arXiv 2108.11667,
    IAM 5.80 -> 4.90 test CER with StackMix alone). New training lines are
    stacked from word pieces cut out of REAL training lines. The cut columns
    come from our own model's forced alignment (src/stackmix_bank.py: the
    path-DP posterior, no CTC), and the bank holds only (line, x0, x1, text,
    margins), so the pixels are always the training set's own. The words come
    in random order: no language prior is taught. Half of the lines take
    their pieces from neighbouring lines (the same form = the same writer),
    half from any writer. A piece runs from the middle of one word gap to the
    middle of the next, so it brings its own paper; a random part of each
    margin is trimmed (spacing varies), the piece is shifted so its line's ink
    centre sits on one row, and its paper level (its median) is moved to the
    first piece's, so no rectangle marks a word."""

    def __init__(self, path, items, prep=None, height=None):
        with open(path, "rb") as f:
            b = pickle.load(f)
        m = b["meta"]
        assert m["n_lines"] >= len(items) and all(
            items[i][0].shape[1] == m["widths"][i] for i in range(0, len(items), 97)),             "stackmix bank was built for other line images (prep / height / split)"
        if prep is not None:
            assert m["prep"] == prep, (m["prep"], prep)
        self.items = items
        self.pieces = [p for p in b["pieces"] if p[0] < len(items)]
        self.centre = b["centre"]
        self.by_line = {}
        for k, p in enumerate(self.pieces):
            self.by_line.setdefault(p[0], []).append(k)
        self.lines = sorted(self.by_line)

    def make(self, rng, target_w):
        if rng.random() < 0.5:                       # one form: lines next to an anchor
            a = rng.choice(self.lines)
            pool = [k for l in range(a - 5, a + 6) for k in self.by_line.get(l, ())]
        else:
            pool = None
        h = self.items[0][0].shape[0]
        parts, texts, w, row, bg = [], [], 0, None, 0
        med = lambda c: int(np.median(c))            # paper level: most pixels are paper
        while w < target_w and len(texts) < 16:
            li, x0, x1, text, ml, mr = self.pieces[rng.choice(pool) if pool else
                                                   rng.randrange(len(self.pieces))]
            # keep at least 2 px of paper on each side, trim up to 60 % of the rest
            x0 += int(max(0, ml - 2) * rng.uniform(0, 0.6))
            x1 -= int(max(0, mr - 2) * rng.uniform(0, 0.6))
            crop = self.items[li][0][:, x0:x1].astype(np.int16)
            if row is None:
                row, bg = self.centre[li], med(crop)
            crop += bg - med(crop)                   # one paper level for the line
            dy = int(np.clip(round(row - self.centre[li]), -10, 10))
            if dy:
                crop = np.roll(crop, dy, axis=0)
                if dy > 0:
                    crop[:dy] = bg
                else:
                    crop[dy:] = bg
            parts.append(np.clip(crop, 0, 255).astype(np.uint8))
            texts.append(text)
            w += crop.shape[1]
        return np.concatenate(parts, 1), " ".join(texts)


def extra_before(img, rng, x):
    """x: dict of the D69 flags (stretch, persp, warp, blots)."""
    if x.get("size") and rng.random() < 0.5:
        img = size_jitter(img, rng, *x["size"])
    if x.get("stretch") and rng.random() < 0.5:
        img = local_stretch(img, rng)
    return img


def extra_after(img, rng, x):
    if x.get("persp") and rng.random() < 0.5:
        img = perspective(img, rng, x["persp"])
    if x.get("warp") and rng.random() < 0.5:
        img = warp(img, rng, x["warp"])
    if x.get("blots") and rng.random() < x["blots"]:
        img = blots(img, rng)
    return img


class Lines(torch.utils.data.Dataset):
    def __init__(self, items, charset, train=False, direction="ltr", seed=0,
                 strength=1.0, extra=None, stackmix=None, stackmix_p=0.0):
        self.items, self.cs, self.train = items, charset, train
        self.strength = strength
        self.extra = {k: v for k, v in (extra or {}).items() if v}
        self.wx = self.extra.pop("wx", 0.1)          # width-scale half-range (R3)
        self.stackmix, self.stackmix_p = stackmix, stackmix_p   # R1
        self.rtl = direction == "rtl"
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, text = self.items[i]
        if self.train:
            if self.stackmix is not None and self.rng.random() < self.stackmix_p:
                img, text = self.stackmix.make(self.rng, img.shape[1])
            if self.extra:
                img = extra_before(img, self.rng, self.extra)
            img = augment(img, self.rng, self.strength, self.wx)
            if self.extra:
                img = extra_after(img, self.rng, self.extra)
        x = torch.from_numpy(img.astype(np.float32) / 255.0)[None]
        if self.train and self.rng.random() < 0.3:
            k = torch.nn.functional.max_pool2d
            x = k(x[None], 3, 1, 1)[0] if self.rng.random() < 0.5 \
                else -k(-x[None], 3, 1, 1)[0]
        if self.rtl:
            x = x.flip(-1)
        return x, self.cs.encode(text), text


def collate(batch):
    ws = [b[0].shape[-1] for b in batch]
    W = (max(ws) + 7) // 8 * 8
    x = torch.zeros(len(batch), 1, batch[0][0].shape[1], W)
    for i, b in enumerate(batch):
        x[i, :, :, : ws[i]] = b[0]
    tgt = [torch.tensor(b[1], dtype=torch.long) for b in batch]
    return x, torch.tensor(ws), tgt, [b[2] for b in batch]


def width_batches(items, bs, shuffle, rng):
    """Batches of similar width (less padding)."""
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    chunk = bs * 20
    out = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s: s + chunk], key=lambda i: items[i][0].shape[1])
        out += [part[j: j + bs] for j in range(0, len(part), bs)]
    if shuffle:
        rng.shuffle(out)
    return out


def cer_wer(preds, refs):
    ce = sum(editdistance.eval(p, r) for p, r in zip(preds, refs))
    cn = sum(len(r) for r in refs)
    we = sum(editdistance.eval(p.split(), r.split()) for p, r in zip(preds, refs))
    wn = sum(len(r.split()) for r in refs)
    return 100.0 * ce / max(1, cn), 100.0 * we / max(1, wn)


_PUNCT_SPACE = re.compile(r"\s+(?=[^\w\s])|(?<=[^\w\s])\s+")


def norm_punct(s):
    """Drop spaces next to punctuation, collapse spaces. IAM writes
    'Marie " ( Parlophone ) ,' while most systems output 'Marie" (Parlophone),'."""
    return " ".join(_PUNCT_SPACE.sub("", s).split())


def scores(preds, refs):
    """Raw and punctuation-normalised CER / WER."""
    c, w = cer_wer(preds, refs)
    cn, wn = cer_wer([norm_punct(p) for p in preds], [norm_punct(r) for r in refs])
    cs_, ws_ = cer_wer([" ".join(p.split()) for p in preds], [" ".join(r.split()) for r in refs])   # D158: whitespace collapsed only
    return dict(cer=c, wer=w, cer_norm=cn, wer_norm=wn, cer_ws=cs_, wer_ws=ws_)
