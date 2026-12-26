"""Word-piece bank for StackMix-lite (fable_review R1).

A trained DMWD model aligns every TRAINING line with its own transcript: the
path DP's posterior (the same forward-backward as the training loss, no CTC)
says in which columns each character is read. A space whose neighbours leave
a run of blank columns between them becomes a cut; the pieces between cuts
(one word, or a few words when a gap is not clean) go into the bank as
(line index, x0, x1, text, left margin, right margin): a piece runs from the
middle of one gap to the middle of the next, so it carries its own paper on
both sides and stacked pieces need no painted gap. No pixels are stored: data.StackMix crops them
from the training images at run time, so the bank only fits the split,
height and prep it was built for (checked on load).

python src/stackmix_bank.py --ckpt data/eval_copies/X.pt [--out FILE]
       [--lines N] [--threads 4] [--device cpu|cuda] [--max-nll 1.0]
Training lines only; validation and test are never read.
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

import data as D
import evaluate as E
import model as M
from pathdp import _dp


def char_spans(post, n):
    """post [R, X, S] path posterior of one line -> per character the first and
    last column holding the middle 80 % of its mass."""
    col = post.sum(0)                                # [X, S]
    out = []
    for i in range(n):
        p = col[:, 2 * i + 1].astype(np.float64)
        t = p.sum()
        if t <= 0:
            return None
        c = np.cumsum(p) / t
        out.append((int(np.searchsorted(c, 0.1)), int(np.searchsorted(c, 0.9))))
    return out


def cut_line(img, text, spans, stride, min_gap=3):
    """Pieces [(x0, x1, text, blank px on the left, blank px on the right)] and
    the widths of the clean gaps. The pieces tile the line: each cut is the
    middle of a gap."""
    w = img.shape[1]
    blank = img.max(0) <= 40
    cuts, gaps = [], []                              # (index of the space, gap x0, gap x1)
    for i, ch in enumerate(text):
        if ch != " " or i == 0 or i == len(text) - 1:
            continue
        lo = max(0, spans[i - 1][1] * stride - 2)
        hi = min(w, (spans[i + 1][0] + 1) * stride + 2)
        best, run = None, None
        for x in range(lo, hi + 1):
            if x < hi and blank[x]:
                run = x if run is None else run
            elif run is not None:
                if best is None or x - run > best[1] - best[0]:
                    best = (run, x)
                run = None
        if best and best[1] - best[0] >= min_gap:
            a, b = best                              # widen to every blank column around it
            while a > 0 and blank[a - 1]:
                a -= 1
            while b < w and blank[b]:
                b += 1
            if cuts and a < cuts[-1][2]:             # the same gap as the previous space
                continue
            cuts.append((i, a, b)); gaps.append(b - a)
    pieces, start_c, start_x = [], 0, 0
    for i, a, b in cuts + [(len(text), w, w)]:
        t = text[start_c:i]
        cols = np.where(~blank[start_x:max(a, start_x)])[0]
        if not t.strip() or not len(cols):
            return [], []                            # text without ink: alignment is off
        x1 = (a + b) // 2
        pieces.append((start_x, x1, t, int(cols[0]), x1 - start_x - int(cols[-1]) - 1))
        start_c, start_x = i + 1, x1
    return pieces, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--lines", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-nll", type=float, default=1.0,
                    help="skip a line whose path NLL per character is above this (bad alignment)")
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    m, cs, a = E.load(o.ckpt)
    assert a["direction"] == "ltr"
    prep, height = a.get("prep", "none"), a.get("height", 64)
    m.eval().to(o.device)
    items = D.load_split("train", height=height, prep=prep)
    n = o.lines or len(items)
    ds = D.Lines(items, cs, train=False)
    dd = np.array([d for d, _ in m.moves], dtype=np.int64)
    vv = np.array([v for _, v in m.moves], dtype=np.int64)
    order = sorted(range(n), key=lambda i: items[i][0].shape[1])
    pieces, gaps, centre, skipped, t0 = [], [], {}, 0, time.time()
    with torch.no_grad():
        for s in range(0, n, 8):
            idx = order[s: s + 8]
            x, widths, tgt, texts = D.collate([ds[i] for i in idx])
            log_c, log_m, _ = m(x.to(o.device))
            log_c, log_m = log_c.cpu(), log_m.cpu()
            B, R, X, _ = log_c.shape
            ext, skip = M._ext(tgt)
            emit = log_c.gather(3, ext[:, None, None, :].expand(B, R, X, ext.shape[1]))
            xl = np.minimum(M.ncols(m, widths).numpy().astype(np.int64), X)
            sl = np.array([2 * len(t) + 1 for t in tgt], dtype=np.int64)
            lz, post, _ = _dp(emit.numpy(), log_m.numpy(), skip.numpy(), xl, sl, dd, vv, m.carry)
            for b, i in enumerate(idx):
                img, text = items[i]
                # the alignment indexes encoded characters: skip a line with a
                # character the charset lacks, or one the model explains poorly
                if len(tgt[b]) != len(text) or len(text) < 2 or -lz[b] / len(text) > o.max_nll:
                    skipped += 1; continue
                sp = char_spans(post[b], len(text))
                pc, gp = cut_line(img, text, sp, m.xstride) if sp else ([], [])
                if not pc:
                    skipped += 1; continue
                rm = img.astype(np.float64).sum(1)
                centre[i] = float(np.searchsorted(np.cumsum(rm) / max(rm.sum(), 1.0), 0.5))
                pieces += [(i,) + p for p in pc]
                gaps += gp
            if (s // 8) % 50 == 0:
                print(f"{s}/{n} lines, {len(pieces)} pieces, {time.time() - t0:.0f}s", flush=True)
    out = o.out or f"{D.ROOT}/data/processed/stackmix_bank_h{height}_{prep}.pkl"
    assert not os.path.exists(out), f"{out} exists: never overwritten"
    meta = dict(ckpt=os.path.basename(o.ckpt), prep=prep, height=height, n_lines=n,
                widths=[it[0].shape[1] for it in items[:n]], lines_used=len(centre),
                lines_skipped=skipped, pieces=len(pieces), max_nll=o.max_nll,
                words_per_piece=float(np.mean([len(p[3].split()) for p in pieces])) if pieces else 0)
    with open(out, "wb") as f:
        pickle.dump(dict(pieces=pieces, gaps=gaps or [12], centre=centre, meta=meta), f)
    print(json.dumps({k: v for k, v in meta.items() if k != "widths"}))


if __name__ == "__main__":
    main()
