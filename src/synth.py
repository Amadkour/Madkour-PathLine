"""Synthetic handwritten lines for pretraining (D56).

Text: WikiText-103 (Wikipedia), cut into lines of 3-12 words, kept only if it
uses IAM's 79 characters and shares no 5-word sequence with ANY IAM
transcript (train, validation or test), so no test text can leak. A quarter
of the lines have their words shuffled and a quarter get random character
edits, so the model learns to read what is written, not what is likely
(the owner's faithful-reading requirement).

Images: one of ~250 open-licence handwriting fonts (Google Fonts,
data/fonts/handwriting), random size, per-word baseline wander, spacing,
ink level, slant, blur and noise; then the same 64-px, ink-high format as
data.load_split. The usual training augmentation is applied on top.

SynthLines is a drop-in Dataset for data.Lines (same item format).
"""

import glob
import os
import sys
import pickle
import random
import re

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import data as D

FONTS = f"{D.ROOT}/data/fonts/handwriting"
SRC = sys.argv[sys.argv.index("--synth-text") + 1] if "--synth-text" in sys.argv else ""   # D158: "fr" = French Wikipedia
TEXTS = f"{D.ROOT}/data/processed/synth_texts{'' if D.DATASET == 'iam' else '_' + D.DATASET}{'_' + SRC if SRC else ''}.pkl"   # D149: filtered by the dataset's characters
FONT_INFO = f"{D.ROOT}/data/processed/synth_fonts.pkl"


def _ngrams(words, n=5):
    return {" ".join(words[i: i + n]) for i in range(len(words) - n + 1)}


def build_texts(max_lines=400_000, seed=0):
    """Cached list of synthetic text lines (see module doc)."""
    if os.path.exists(TEXTS):
        with open(TEXTS, "rb") as f:
            return pickle.load(f)
    import pyarrow.parquet as pq
    iam = [t for s in ("train", "validation", "test") for _, t in D.load_split(s)]
    chars = set("".join(t for _, t in D.load_split("train")))
    banned = set()
    for t in iam:
        banned |= _ngrams(D.norm_punct(t).lower().split())
    rng = random.Random(seed)
    if SRC:                                # D158: articles, one paragraph per line
        import glob
        arts = pq.read_table(sorted(glob.glob(f"{D.ROOT}/data/raw/wikitext_{SRC}/*.parquet"))[0], columns=["text"]).column("text").to_pylist()
        rng.shuffle(arts)
        raw = [q for a_ in arts[:60000] for q in a_.split(chr(10))]
    else:
        raw = pq.read_table(f"{D.ROOT}/data/raw/wikitext/0.parquet").column("text").to_pylist()
    fix = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), ("<unk>", "")]
    out = []
    for para in raw:
        para = para.strip()
        if len(para) < 80 or para.startswith("="):
            continue
        for a, b in fix:
            para = para.replace(a, b)
        words = para.split()
        i = 0
        while i < len(words) and len(out) < max_lines:
            n = rng.randint(3, 12)
            w = words[i: i + n]
            i += n
            line = " ".join(w)
            if not SRC and rng.random() < 0.5:          # IAM spaces punctuation both ways
                line = re.sub(r" ([,.;:?!)'\"])", r"\1", line)
            if not 8 <= len(line) <= 80 or set(line) - chars:
                continue
            if _ngrams(D.norm_punct(line).lower().split()) & banned:
                continue
            out.append(line)
        if len(out) >= max_lines:
            break
    os.makedirs(os.path.dirname(TEXTS), exist_ok=True)
    with open(TEXTS, "wb") as f:
        pickle.dump(out, f)
    return out


def corrupt(line, rng, chars):
    """Shuffled words or random character edits (faithful reading)."""
    r = rng.random()
    if r < 0.25:
        w = line.split()
        rng.shuffle(w)
        return " ".join(w)
    if r < 0.5:
        s = list(line)
        for _ in range(rng.randint(1, max(1, len(s) // 8))):
            k = rng.randrange(len(s))
            op = rng.random()
            if op < 0.4:
                s[k] = rng.choice(chars)
            elif op < 0.7 and len(s) > 4:
                del s[k]
            else:
                s.insert(k, rng.choice(chars))
        return "".join(s).strip() or line
    return line


def font_info():
    """[(path, set of supported characters)] for fonts that cover the
    letters and digits; cached."""
    if os.path.exists(FONT_INFO):
        with open(FONT_INFO, "rb") as f:
            return pickle.load(f)
    from fontTools.ttLib import TTFont
    need = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    out = []
    for p in sorted(glob.glob(f"{FONTS}/*.ttf")):
        try:
            cmap = TTFont(p, fontNumber=0, lazy=True).getBestCmap() or {}
        except Exception:
            continue
        have = {chr(c) for c in cmap}
        if len(need & have) >= len(need) - 2:
            out.append((p, have))
    with open(FONT_INFO, "wb") as f:
        pickle.dump(out, f)
    return out


_FONT_BYTES = {}


def _font(path, size):
    """Read each font file once and keep it in memory: on the Mac and the
    laptops the fonts sit on the network share, and reading a file per
    rendered line made an epoch take hours (D62)."""
    if path not in _FONT_BYTES:
        with open(path, "rb") as f:
            _FONT_BYTES[path] = f.read()
    import io
    return ImageFont.truetype(io.BytesIO(_FONT_BYTES[path]), size)


def render(text, path, rng, height=D.HEIGHT):
    """uint8 [height, w], ink high."""
    size = rng.randint(30, 52)
    font = _font(path, size)
    words = text.split(" ")
    space = font.getlength(" ") * rng.uniform(0.7, 1.6)
    W = int(sum(font.getlength(w) for w in words) + space * len(words) + 4 * size)
    H = size * 3
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    x, base, drift = size, size, rng.uniform(-0.04, 0.04)
    ink = rng.randint(150, 255)
    for w in words:
        y = base + rng.uniform(-size * 0.06, size * 0.06)
        dr.text((x, y), w, font=font, fill=ink)
        x += font.getlength(w) + space * rng.uniform(0.8, 1.25)
        base += drift * font.getlength(w)          # wandering baseline
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    a = np.asarray(im)
    rows, cols = np.where(a.max(1) > 30)[0], np.where(a.max(0) > 30)[0]
    if not len(rows) or not len(cols):
        return None
    m = rng.randint(1, 6)
    a = a[max(0, rows[0] - m): rows[-1] + m + 1, max(0, cols[0] - 4): cols[-1] + 5]
    h, w = a.shape
    nw = max(8, round(w * height / h))
    a = np.asarray(Image.fromarray(a).resize((nw, height), Image.BILINEAR))
    if rng.random() < 0.5:
        a = np.clip(a + np.random.default_rng(rng.randrange(2**31)).normal(
            0, rng.uniform(2, 10), a.shape), 0, 255)
    return a.astype(np.uint8)


class SynthLines(torch.utils.data.Dataset):
    """n synthetic lines per epoch, rendered on the fly; same items as
    data.Lines (x [1, 64, w], label ids, text)."""

    def __init__(self, charset, n, direction="ltr", seed=0, strength=1.0,
                 prep="none"):
        self.cs, self.n, self.prep = charset, n, prep
        self.texts = build_texts()
        # the cache holds the path of the machine that built it: rebuild each
        # path from the file name under this machine's ROOT (D60)
        self.fonts = [(f"{FONTS}/{p.replace(chr(92), '/').split('/')[-1]}", have)
                      for p, have in font_info()]
        self.rng = random.Random(seed)
        self.chars = [c for c in charset.chars if c != " "]
        self.lines = D.Lines([], charset, train=True, direction=direction,
                             seed=seed, strength=strength)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        for _ in range(10):
            text = corrupt(self.rng.choice(self.texts), self.rng, self.chars)
            ok = [p for p, have in self.rng.sample(self.fonts, min(8, len(self.fonts)))
                  if set(text) - {" "} <= have]
            if not ok:
                continue
            img = render(text, ok[0], self.rng)
            if img is not None and img.shape[1] >= 16:
                if self.prep not in ("", "none"):
                    img = D.preprocess(img, self.prep)
                self.lines.items = [(img, text)]
                return self.lines[0]
        raise RuntimeError("synthetic line failed 10 times: fonts missing? " + str(self.fonts[:1]))


class EpochBatches:
    """Batch sampler whose batches the training loop sets each epoch, so a
    DataLoader with persistent workers can draw them in the background (D67)."""

    def __init__(self):
        self.batches, self.epoch = [], 0

    def __iter__(self):
        return iter(list(self.batches))

    def __len__(self):
        return len(self.batches)


def reseed(worker_id):
    """Each worker draws different lines: reseed its copies of the RNGs."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    s = info.seed % (2**31)
    ds.rng.seed(s)
    ds.lines.rng.seed(s + 1)
