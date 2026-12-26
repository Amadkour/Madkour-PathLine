"""Per-scale readings with the model's own confidence (D97): for every line and
every width scale, the decoded text and its exact path log-likelihood. The
analysis (one scale per page chosen on its first lines, per-line choice,
oracle) is done offline by tta_page.py.

python src/tta_dump.py --split validation --scales 0.8,0.9,1,1.1,1.2 --out benchmark/<dir> A.pt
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
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--scales", default="0.8,0.9,1,1.1,1.2")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    scales = [float(v) for v in o.scales.split(",")]
    m, cs, a = E.load(o.ckpt)
    m.eval()
    items = D.load_split(o.split, prep=a.get("prep", "none"))
    ds = D.Lines(items, cs, train=False, direction=a["direction"])
    rows = [dict(ref=t, pred=[], ll=[], sec=[]) for _, t in items]
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(ds), 8):
            x, widths, _, _ = D.collate([ds[i] for i in range(s, min(s + 8, len(ds)))])
            for sc in scales:
                t1 = time.perf_counter()
                xs, ws = x, widths
                if sc != 1:
                    W = max(8, round(x.shape[-1] * sc))
                    xs = torch.nn.functional.interpolate(x, size=(x.shape[-2], W), mode="bilinear",
                                                         align_corners=False)
                    ws = (widths.float() * sc).round().long()
                out = m(xs)
                for b in range(x.shape[0]):
                    X = min(int(M.ncols(m, ws[b])), out[0].shape[2])
                    ids = DEC.marginal(out[0][b].numpy(), out[1][b].numpy(), m.moves, m.carry, X, 4, 4)[0]
                    ll = -float(M.path_loss(out[0][b:b + 1], out[1][b:b + 1],
                                            [torch.tensor(ids, dtype=torch.long)], [X], m.moves, m.carry)) if ids else -1e9
                    rows[s + b]["pred"].append(cs.decode(ids)); rows[s + b]["ll"].append(ll)
                dt = (time.perf_counter() - t1) / x.shape[0]
                for b in range(x.shape[0]):
                    rows[s + b]["sec"].append(dt)
    os.makedirs(o.out, exist_ok=True)
    with open(f"{o.out}/tta_dump_{o.split}.json", "w", encoding="utf-8") as f:
        json.dump(dict(ckpt=o.ckpt, split=o.split, scales=scales, threads=o.threads,
                       seconds=time.perf_counter() - t0, rows=rows), f)
    for k, sc in enumerate(scales):
        print(sc, json.dumps(D.scores([r["pred"][k] for r in rows], [r["ref"] for r in rows])))


if __name__ == "__main__":
    main()
