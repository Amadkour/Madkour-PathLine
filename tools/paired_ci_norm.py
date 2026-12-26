"""Paired block bootstrap on raw and punctuation-normalised CER / WER: the
intervals and P values of the paper (blocks of 8 lines, 10,000 resamples,
seed 0). Same blocks and seed as src/paired_ci.py; the normalisation is
data.norm_punct.

python tools/paired_ci_norm.py A.tsv B.tsv [more B ...]

Each file is `reference<TAB>hypothesis`, same lines, same order (make them
from predictions/ with tools/join_refs.py). Prints A, B and B - A with the
95 % interval for blocks of 8, 1 and 24 lines, and the two-sided P value
2 * min(P(d <= 0), P(d >= 0)).
"""

import re
import sys

import editdistance
import numpy as np

_P = re.compile(r"\s+(?=[^\w\s])|(?<=[^\w\s])\s+")


def norm(s):
    return " ".join(_P.sub("", s).split())


def rows(path):
    out = []
    for line in open(path, encoding="utf-8"):
        q = line.rstrip("\n").split("\t")
        if len(q) >= 2:
            out.append((q[0], q[1]))
    return out


def counts(rs, f):
    a = np.zeros((len(rs), 4))
    for i, (r, h) in enumerate(rs):
        r, h = f(r), f(h)
        a[i] = (editdistance.eval(r, h), len(r),
                editdistance.eval(r.split(), h.split()), len(r.split()))
    return a


def ci(ca, cb, block, n=10000, seed=0):
    nb = -(-len(ca) // block)
    blk = np.arange(len(ca)) // block
    sa = np.stack([ca[blk == k].sum(0) for k in range(nb)])
    sb = np.stack([cb[blk == k].sum(0) for k in range(nb)])
    idx = np.random.default_rng(seed).integers(0, nb, (n, nb))
    ta, tb = sa[idx].sum(1), sb[idx].sum(1)
    out = []
    for e, d in ((0, 1), (2, 3)):
        dd = 100 * (tb[:, e] / tb[:, d] - ta[:, e] / ta[:, d])
        point = 100 * (cb[:, e].sum() / cb[:, d].sum() - ca[:, e].sum() / ca[:, d].sum())
        p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
        out.append((point, *np.percentile(dd, [2.5, 97.5]), min(1.0, p)))
    return out


def main():
    A = rows(sys.argv[1])
    for b in sys.argv[2:]:
        B = rows(b)
        same = len(A) == len(B) and all(x[0] == y[0] for x, y in zip(A, B))
        print("\nA", sys.argv[1], "\nB", b, "\nlines", len(A), len(B), "refs identical", same)
        if not same:
            continue
        for name, f in (("raw", lambda s: s), ("norm", norm)):
            ca, cb = counts(A, f), counts(B, f)
            print(f" {name}: A CER {100 * ca[:, 0].sum() / ca[:, 1].sum():.3f} "
                  f"WER {100 * ca[:, 2].sum() / ca[:, 3].sum():.2f} | "
                  f"B CER {100 * cb[:, 0].sum() / cb[:, 1].sum():.3f} "
                  f"WER {100 * cb[:, 2].sum() / cb[:, 3].sum():.2f}")
            for block in (8, 1, 24):
                (dc, lo, hi, p), (dw, wlo, whi, pw) = ci(ca, cb, block)
                print(f"   block {block:2d}: B-A CER {dc:+.3f} [{lo:+.3f}, {hi:+.3f}] P {p:.4f} | "
                      f"WER {dw:+.2f} [{wlo:+.2f}, {whi:+.2f}] P {pw:.4f}")


if __name__ == "__main__":
    main()
