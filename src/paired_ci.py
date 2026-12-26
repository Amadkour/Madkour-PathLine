"""Paired bootstrap confidence interval for the CER / WER difference between
two systems scored on the same lines (D75).

Usage: python src/paired_ci.py A.tsv B.tsv [--block 8] [--n 10000]
Each file is predictions_<split>.tsv (ref<TAB>hyp), same lines, same order.
Reports CER and WER of each and B - A with a 95 % interval.

The IAM parquet files carry no form ids, so whole forms cannot be resampled.
The lines are stored in form order, so the resampling unit is a block of
consecutive lines (default 8, about one IAM form): lines from one writer
stay together, which keeps the interval honest about writer effects.
Verdict follows the master plan's gate: PROMOTE when B - A <= -0.20 CER and
the interval excludes 0; KILL when B - A >= -0.05 or WER rises by > 0.3.
"""

import argparse

import editdistance
import numpy as np


def rows(path):
    out = []
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            out.append((p[0], p[1]))
    return out


def counts(rs):
    """Per line: char edits, ref chars, word edits, ref words."""
    a = np.zeros((len(rs), 4))
    for i, (r, h) in enumerate(rs):
        a[i] = (editdistance.eval(r, h), len(r),
                editdistance.eval(r.split(), h.split()), len(r.split()))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    ra, rb = rows(o.a), rows(o.b)
    assert len(ra) == len(rb) and all(x[0] == y[0] for x, y in zip(ra, rb)), \
        "the two files must hold the same reference lines in the same order"
    ca, cb = counts(ra), counts(rb)
    nb = -(-len(ra) // o.block)
    blk = np.arange(len(ra)) // o.block
    sa = np.stack([ca[blk == k].sum(0) for k in range(nb)])
    sb = np.stack([cb[blk == k].sum(0) for k in range(nb)])
    rng = np.random.default_rng(o.seed)
    idx = rng.integers(0, nb, (o.n, nb))
    ta, tb = sa[idx].sum(1), sb[idx].sum(1)
    dc = 100 * (tb[:, 0] / tb[:, 1] - ta[:, 0] / ta[:, 1])
    dw = 100 * (tb[:, 2] / tb[:, 3] - ta[:, 2] / ta[:, 3])
    A, B = ca.sum(0), cb.sum(0)
    cer = lambda s: 100 * s[0] / s[1]
    wer = lambda s: 100 * s[2] / s[3]
    d_c, d_w = cer(B) - cer(A), wer(B) - wer(A)
    lo, hi = np.percentile(dc, [2.5, 97.5])
    wlo, whi = np.percentile(dw, [2.5, 97.5])
    print(f"lines {len(ra)}  blocks {nb} x {o.block}  resamples {o.n}")
    print(f"A  CER {cer(A):.2f}  WER {wer(A):.2f}   {o.a}")
    print(f"B  CER {cer(B):.2f}  WER {wer(B):.2f}   {o.b}")
    print(f"B-A  CER {d_c:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]   "
          f"WER {d_w:+.2f}  [{wlo:+.2f}, {whi:+.2f}]   P(B worse) {np.mean(dc > 0):.3f}")
    if d_c <= -0.20 and hi < 0 and d_w <= 0.3:
        v = "PROMOTE"
    elif d_c >= -0.05 or d_w > 0.3:
        v = "KILL"
    else:
        v = "UNDECIDED (gain below -0.20 or interval touches 0)"
    print("verdict:", v)


if __name__ == "__main__":
    main()
