"""Balanced mode for a rescoring ensemble (D97). Pass 1: every model reads every
line once (scale 1), D52 rescoring picks the text, and its confidence is the
summed path log-likelihood per character. Pass 2: the least confident share of
the lines (label-free rank, default 20 %) is read again with every width
scale; each (model, scale) is one member and the D52 rescoring decides again.

python src/ens_balanced.py --split test --share 0.2 --part 0/2 --out benchmark/<dir> A.pt B.pt C.pt
(--part i/n reads every n-th batch starting at i, so n processes split one run;
the per-part files are merged with --merge.)
"""

import argparse
import json
import os
import time

import torch

import data as D
import decode as DEC
import evaluate as E
import model as M


def read(models, x, widths, nbest=1):
    outs, wid = [], []
    for m, sc in models:
        xs, ws = x, widths
        if sc != 1:
            W = max(8, round(x.shape[-1] * sc))
            xs = torch.nn.functional.interpolate(x, size=(x.shape[-2], W), mode="bilinear",
                                                 align_corners=False)
            ws = (widths.float() * sc).round().long()
        outs.append(m(xs)); wid.append(ws)
    res = []
    for b in range(x.shape[0]):
        cands = []
        for i, ((m, _), out) in enumerate(zip(models, outs)):
            X = min(int(M.ncols(m, wid[i][b])), out[0].shape[2])
            if nbest > 1:                              # fable_review R2
                for ids in DEC.marginal_nbest(out[0][b].numpy(), out[1][b].numpy(), m.moves,
                                              m.carry, X, 4, 4, nbest):
                    if ids and ids not in cands:
                        cands.append(ids)
                continue
            ids = DEC.marginal(out[0][b].numpy(), out[1][b].numpy(), m.moves, m.carry, X, 4, 4)[0]
            if ids and ids not in cands:
                cands.append(ids)
        if not cands:
            res.append(([], -1e9)); continue
        score = []
        for ids in cands:
            t = [torch.tensor(ids, dtype=torch.long)]
            tot = 0.0
            for k, ((m, _), out) in enumerate(zip(models, outs)):
                X = min(int(M.ncols(m, wid[k][b])), out[0].shape[2])
                tot -= float(M.path_loss(out[0][b:b + 1], out[1][b:b + 1], t, [X], m.moves, m.carry))
            score.append(tot)
        j = max(range(len(cands)), key=lambda j: score[j])
        res.append((cands[j], score[j] / len(models) / max(1, len(cands[j]))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="*")
    ap.add_argument("--split", default="test")
    ap.add_argument("--share", type=float, default=0.2)
    ap.add_argument("--scales", default="0.8,0.9,1,1.1,1.2")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--pass1", default="", help="merged pass-1 json: run pass 2 for this part")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--nbest", type=int, default=1,
                    help="fable_review R2: candidates per member from its beam (1 = as before)")
    ap.add_argument("--sort-width", action="store_true",
                    help="fable_review R4: batches of similar width instead of file order")
    ap.add_argument("--pad-right", type=int, default=0,
                    help="fable_review R4: blank px appended to every batch; choose on validation")
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    if o.merge:
        return merge(o)
    torch.set_num_threads(o.threads)
    pi, pn = (int(v) for v in o.part.split("/"))
    loaded = [E.load(f) for f in o.ckpts]
    cs, a0 = loaded[0][1], loaded[0][2]
    items = D.load_split(o.split, prep=a0.get("prep", "none"))
    ds = D.Lines(items, cs, train=False, direction=a0["direction"])
    scales = [float(v) for v in o.scales.split(",")]
    t0 = time.perf_counter()
    order = list(range(len(ds)))
    if o.sort_width:
        order.sort(key=lambda i: items[i][0].shape[1])
    if not o.pass1:                                   # pass 1: one read
        members = [(m.eval(), 1.0) for m, _, _ in loaded]
        rows = {}
        with torch.no_grad():
            for bi, s in enumerate(range(0, len(ds), 8)):
                if bi % pn != pi:
                    continue
                idx = order[s: s + 8]
                x, widths, _, _ = D.collate([ds[i] for i in idx])
                if o.pad_right:
                    x = torch.nn.functional.pad(x, (0, o.pad_right))
                for i, (ids, c) in zip(idx, read(members, x, widths, o.nbest)):
                    rows[i] = (cs.decode(ids), c)
        json.dump(dict(rows=rows, sec=time.perf_counter() - t0), open(f"{o.out}/pass1_{pi}.json", "w"))
        return
    p1 = json.load(open(o.pass1))                     # pass 2: re-read the chosen lines
    redo = sorted(int(i) for i in p1["redo"])
    if o.sort_width:
        redo.sort(key=lambda i: items[i][0].shape[1])
    redo = [i for k, i in enumerate(redo) if (k // 8) % pn == pi]
    members = [(m.eval(), sc) for m, _, _ in loaded for sc in scales]
    rows = {}
    with torch.no_grad():
        for s in range(0, len(redo), 8):
            idx = redo[s: s + 8]
            x, widths, _, _ = D.collate([ds[i] for i in idx])
            if o.pad_right:
                x = torch.nn.functional.pad(x, (0, o.pad_right))
            for i, (ids, c) in zip(idx, read(members, x, widths, o.nbest)):
                rows[i] = cs.decode(ids)
    json.dump(dict(rows=rows, sec=time.perf_counter() - t0), open(f"{o.out}/pass2_{pi}.json", "w"))


def merge(o):
    import glob
    items = D.load_split(o.split, prep="d")
    refs = [t for _, t in items]
    p1 = {}
    sec1 = 0.0
    for f in glob.glob(f"{o.out}/pass1_*.json"):
        d = json.load(open(f)); p1.update({int(k): v for k, v in d["rows"].items()}); sec1 += d["sec"]
    assert len(p1) == len(refs), (len(p1), len(refs))
    p2 = {}
    sec2 = 0.0
    for f in glob.glob(f"{o.out}/pass2_*.json"):
        d = json.load(open(f)); p2.update({int(k): v for k, v in d["rows"].items()}); sec2 += d["sec"]
    if not p2:                                        # after pass 1: choose the lines to re-read
        conf = sorted((p1[i][1], i) for i in range(len(refs)))
        redo = [i for _, i in conf[: int(o.share * len(refs))]]
        json.dump(dict(redo=redo), open(f"{o.out}/redo.json", "w"))
        s = D.scores([p1[i][0] for i in range(len(refs))], refs)
        print("pass 1", json.dumps(s), "redo", len(redo))
        return
    one = [p1[i][0] for i in range(len(refs))]
    bal = [p2.get(i, one[i]) for i in range(len(refs))]
    res = dict(split=o.split, lines=len(refs), share=o.share, redo=len(p2),
               one_read=D.scores(one, refs), balanced=D.scores(bal, refs),
               cpu_seconds_pass1=sec1, cpu_seconds_pass2=sec2)
    print(json.dumps(res))
    json.dump(res, open(f"{o.out}/metrics_{o.split}.json", "w"), indent=1)
    with open(f"{o.out}/predictions_{o.split}.tsv", "w", encoding="utf-8") as f:
        for r, p in zip(refs, bal):
            f.write(f"{r}\t{p}\n")


if __name__ == "__main__":
    main()
