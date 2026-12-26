"""Faithful-reading probe (D76): does the model read what is written, or what
is likely? Two parts.

1. Rendered pairs: IAM test transcripts, each rendered twice with the same
   font and the same random draws, once as written and once with 1-2 words
   misspelled by one edit (substitute, delete, insert or swap two letters).
   For every misspelled word: read as written (faithful), read as the
   correct spelling (auto-corrected) or something else. A reader with a
   hidden language model shows a CER gap between the two renderings and a
   high auto-correct rate.
   Caveat: the synthetic pretraining (D56) also used handwriting fonts and
   random edits, so the rendered part favours pretrained models; compare a
   model trained without synthetic data too.

2. Real handwriting, no rendering: on a predictions_test.tsv, the character
   error rate of words that never occur in the training transcripts (out of
   vocabulary) against words that do. A model that leans on a learnt
   vocabulary reads unseen words much worse.

python src/probe.py --ckpt CKPT [--lines 300] [--threads 4] [--out DIR]
python src/probe.py --oov benchmark/<dir>/predictions_test.tsv
"""

import argparse
import json
import os
import random
import string

import editdistance
import numpy as np
import torch

import data as D
import evaluate as E
import synth as S

LET = string.ascii_letters


def misspell(word, rng):
    """One edit inside the letters of a word of 4+ letters."""
    core = [i for i, c in enumerate(word) if c in LET]
    k = rng.choice(core[1:-1] or core)
    s = list(word)
    op = rng.choice("sdit")
    if op == "s":
        s[k] = rng.choice([c for c in string.ascii_lowercase if c != s[k].lower()])
    elif op == "d":
        del s[k]
    elif op == "i":
        s.insert(k, rng.choice(string.ascii_lowercase))
    elif k + 1 < len(s) and s[k + 1] in LET and s[k + 1] != s[k]:
        s[k], s[k + 1] = s[k + 1], s[k]
    else:
        s[k] = rng.choice([c for c in string.ascii_lowercase if c != s[k].lower()])
    return "".join(s)


def make_pairs(n, seed=0):
    rng = random.Random(seed)
    texts = [t for _, t in D.load_split("test")]
    rng.shuffle(texts)
    fonts = [(f"{S.FONTS}/{p.replace(chr(92), '/').split('/')[-1]}", h)
             for p, h in S.font_info()]
    out = []
    for t in texts:
        w = t.split(" ")
        cand = [i for i, x in enumerate(w) if sum(c in LET for c in x) >= 4]
        if not cand:
            continue
        pick = rng.sample(cand, min(len(cand), rng.choice((1, 2))))
        m = list(w)
        for i in pick:
            m[i] = misspell(w[i], rng)
        bad = " ".join(m)
        ok = [p for p, h in fonts if set(t + bad) - {" "} <= h]
        if not ok:
            continue
        font, s = rng.choice(ok), rng.randrange(2**31)
        a = S.render(t, font, random.Random(s))
        b = S.render(bad, font, random.Random(s))
        if a is None or b is None:
            continue
        out.append(dict(clean=t, bad=bad, idx=pick, img_c=a, img_b=b))
        if len(out) >= n:
            break
    return out


def word_fate(written, correct, hyp_words, hyp_line):
    """faithful / corrected / other, for one misspelled word."""
    if written in hyp_words:
        return "faithful"
    if correct in hyp_words:
        return "corrected"
    return "other"


def rendered(o):
    torch.set_num_threads(o.threads)
    model, cs, a = E.load(o.ckpt)
    prep = a.get("prep", "none")
    pairs = make_pairs(o.lines)
    prepd = lambda im: im if prep in ("", "none") else D.preprocess(im, prep)
    ic = [(prepd(p["img_c"]), p["clean"]) for p in pairs]
    ib = [(prepd(p["img_b"]), p["bad"]) for p in pairs]
    hc, _, _, _ = E.predict(model, ic, cs, a["direction"], decoder="marginal")
    hb, _, _, _ = E.predict(model, ib, cs, a["direction"], decoder="marginal")
    cer = lambda hs, rs: 100 * sum(editdistance.eval(r, h) for r, h in zip(rs, hs)) / sum(map(len, rs))
    fate = {"faithful": 0, "corrected": 0, "other": 0}
    for p, h in zip(pairs, hb):
        hw = h.split(" ")
        for i in p["idx"]:
            fate[word_fate(p["bad"].split(" ")[i], p["clean"].split(" ")[i], hw, h)] += 1
    n = sum(fate.values())
    res = dict(ckpt=o.ckpt, lines=len(pairs), misspelled_words=n,
               cer_clean=cer(hc, [p["clean"] for p in pairs]),
               cer_misspelled=cer(hb, [p["bad"] for p in pairs]),
               **{f"{k}_pct": 100 * v / n for k, v in fate.items()})
    res["cer_gap"] = res["cer_misspelled"] - res["cer_clean"]
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}))
    if o.out:
        os.makedirs(o.out, exist_ok=True)
        with open(f"{o.out}/probe_rendered.json", "w") as f:
            json.dump(res, f, indent=1)
        with open(f"{o.out}/probe_rendered.tsv", "w", encoding="utf-8") as f:
            for p, c, b in zip(pairs, hc, hb):
                f.write(f"{p['clean']}\t{c}\t{p['bad']}\t{b}\n")


def strip(w):
    return w.strip(string.punctuation).lower()


def oov(path, out=""):
    """CER of out-of-vocabulary vs in-vocabulary words on real lines."""
    vocab = {strip(w) for _, t in D.load_split("train") for w in t.split()}
    tot = {"in": [0, 0, 0], "oov": [0, 0, 0]}          # edits, chars, words
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 2:
            continue
        r, h = p[0], p[1]
        # align characters (not words, so a merged or split word costs only
        # its space) and charge each edit to the reference word it falls in
        n, m = len(r), len(h)
        d = np.zeros((n + 1, m + 1), int)
        d[:, 0], d[0, :] = range(n + 1), range(m + 1)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                              d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
        wid, k = [], 0
        for c in r:
            wid.append(-1 if c == " " else k)
            k += c == " "
        err = [0] * (k + 1)
        i, j = n, m
        while i or j:
            if i and j and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
                if r[i - 1] != h[j - 1] and wid[i - 1] >= 0:
                    err[wid[i - 1]] += 1
                i, j = i - 1, j - 1
            elif i and d[i, j] == d[i - 1, j] + 1:
                if wid[i - 1] >= 0:
                    err[wid[i - 1]] += 1
                i -= 1
            else:
                if i and wid[i - 1] >= 0 and h[j - 1] != " ":
                    err[wid[i - 1]] += 1
                j -= 1
        for k, w in enumerate(r.split(" ")):
            if not strip(w) or not any(c in LET for c in w):
                continue
            g = "in" if strip(w) in vocab else "oov"
            tot[g][0] += err[k]
            tot[g][1] += len(w)
            tot[g][2] += 1
    res = {f"{g}_words": v[2] for g, v in tot.items()}
    res.update({f"{g}_cer": 100 * v[0] / max(1, v[1]) for g, v in tot.items()})
    res["file"] = path
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}))
    if out:
        os.makedirs(out, exist_ok=True)
        with open(f"{out}/probe_oov.json", "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--oov", default="")
    ap.add_argument("--lines", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    o = ap.parse_args()
    if o.oov:
        oov(o.oov, o.out)
    if o.ckpt:
        rendered(o)


if __name__ == "__main__":
    main()
