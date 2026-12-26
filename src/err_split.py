"""Where the CER goes (D96): split each system's character errors into
spaces, case only, punctuation and letters/digits, on the norm_punct text.

python src/err_split.py A/predictions_test.tsv B/predictions_test.tsv ...
"""

import sys

import data as D


def ops(a, b):
    """Levenshtein alignment of ref a and hyp b -> list of (ref_char, hyp_char)."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                out.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((a[i - 1], ""))
            i -= 1
        else:
            out.append(("", b[j - 1]))
            j -= 1
    return out


def kind(r, h):
    if " " in (r, h):
        return "space"
    if r and h and r.lower() == h.lower():
        return "case"
    if any(c and not c.isalnum() for c in (r, h)):
        return "punct"
    return "letter"


def main():
    for p in sys.argv[1:]:
        refs, hyps = [], []
        with open(p, encoding="utf-8") as f:
            for l in f:
                r, _, h = l.rstrip("\n").partition("\t")
                refs.append(D.norm_punct(r)); hyps.append(D.norm_punct(h))
        tot = sum(len(r) for r in refs)
        cnt = {}
        for r, h in zip(refs, hyps):
            for a, b in ops(r, h):
                k = kind(a, b)
                cnt[k] = cnt.get(k, 0) + 1
        all_ = sum(cnt.values())
        print(f"{p.split(chr(92))[-2] if chr(92) in p else p}")
        print(f"  CER norm {100 * all_ / tot:.2f}  = " + "  ".join(
            f"{k} {100 * v / tot:.2f}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
