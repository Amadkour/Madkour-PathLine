"""Ensemble by candidate rescoring (D52): every model decodes (marginal
decoder, beam 4 / top 4); every model scores every candidate by its exact
path likelihood (the training loss); the candidate with the highest summed
log-likelihood wins. No averaging of score maps (each model's 2D path puts
characters in different cells, D52).

python src/ensemble.py --split validation --out benchmark/<dir> A.pt B.pt [C.pt]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--lines", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--tta", default="1",
                    help="comma list of width scales; every model reads every scaled copy "
                         "and each (model, scale) is one ensemble member (D96), e.g. 0.9,1,1.1")
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    scales = [float(v) for v in o.tta.split(",")]
    loaded = [E.load(f) for f in o.ckpts]
    models = [(m, cs_, a_, s) for (m, cs_, a_) in loaded for s in scales]
    cs, a0 = models[0][1], models[0][2]
    assert all(m[1].chars == cs.chars for m in models), "charsets differ"
    preps = {m[2].get("prep", "none") for m in models}
    assert len(preps) == 1, "models need the same preprocessing"
    items = D.load_split(o.split, prep=preps.pop())
    if o.lines:
        items = items[: o.lines]
    refs = [t for _, t in items]
    ds = D.Lines(items, cs, train=False, direction=a0["direction"])
    singles, ens = [[] for _ in models], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(ds), 8):
            x, widths, _, _ = D.collate([ds[i] for i in range(s, min(s + 8, len(ds)))])
            outs, wid = [], []
            for m, _, _, sc in models:
                xs, ws = x, widths
                if sc != 1:
                    W = max(8, round(x.shape[-1] * sc))
                    xs = torch.nn.functional.interpolate(x, size=(x.shape[-2], W), mode="bilinear",
                                                         align_corners=False)
                    ws = (widths.float() * sc).round().long()
                outs.append(m.eval()(xs)); wid.append(ws)
            for b in range(x.shape[0]):
                cands = []
                for i, ((m, _, _, _), out) in enumerate(zip(models, outs)):
                    X = min(int(M.ncols(m, wid[i][b])), out[0].shape[2])
                    ids = DEC.marginal(out[0][b].numpy(), out[1][b].numpy(),
                                       m.moves, m.carry, X, 4, 4)[0]
                    singles[i].append(cs.decode(ids))
                    if ids and ids not in cands:
                        cands.append(ids)
                if len(cands) <= 1:
                    ens.append(cs.decode(cands[0]) if cands else "")
                    continue
                score = []
                for ids in cands:
                    t = [torch.tensor(ids, dtype=torch.long)]
                    tot = 0.0
                    for k, ((m, _, _, _), out) in enumerate(zip(models, outs)):
                        X = min(int(M.ncols(m, wid[k][b])), out[0].shape[2])
                        tot -= float(M.path_loss(out[0][b:b + 1], out[1][b:b + 1],
                                                 t, [X], m.moves, m.carry))
                    score.append(tot)
                ens.append(cs.decode(cands[max(range(len(cands)), key=lambda j: score[j])]))
    sec = time.perf_counter() - t0
    res = dict(ckpts=o.ckpts, tta=scales, split=o.split, lines=len(items),
               singles=[D.scores(p, refs) for p in singles],
               ensemble=D.scores(ens, refs), ms_per_line_batched=1000 * sec / len(items))
    print(json.dumps(res))
    if o.out:
        os.makedirs(o.out, exist_ok=True)
        with open(f"{o.out}/metrics_{o.split}.json", "w") as f:
            json.dump(res, f, indent=1)
        with open(f"{o.out}/predictions_{o.split}.tsv", "w", encoding="utf-8") as f:
            for r, p in zip(refs, ens):
                f.write(f"{r}\t{p}\n")


if __name__ == "__main__":
    main()
