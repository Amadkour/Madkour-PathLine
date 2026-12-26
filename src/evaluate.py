"""Evaluate a checkpoint: CER/WER on raw output, CPU timing split CNN vs decode.

python src/evaluate.py --ckpt checkpoints/X.pt --split test [--lines N]
       [--threads 1] [--out benchmark/<dir>]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import data as D
import decode as DEC
import model as M


def rescore(model, log_c, log_m, cands, X):
    """fable_review R2: the candidate with the highest exact path likelihood."""
    if len(cands) < 2:
        return cands[0] if cands else []
    ll = [-float(M.path_loss(log_c[None], log_m[None], [torch.tensor(c, dtype=torch.long)],
                             [X], model.moves, model.carry)) if c else -1e9 for c in cands]
    return cands[max(range(len(cands)), key=lambda j: ll[j])]


def predict(model, items, cs, direction="ltr", bs=1, decoder="viterbi", sort=False, pad=0):
    """Returns predictions and seconds spent in the CNN and in decoding.
    pad (fable_review R4): blank columns appended to every batch; the line
    widths, and so the path's end, stay as they are.
    sort (fable_review R4): batches of similar width, as in training, so a
    short line is not read next to a wide band of padding; the predictions
    come back in the order of `items`."""
    if sort and bs > 1:
        order = sorted(range(len(items)), key=lambda i: items[i][0].shape[1])
        preds, paths, tc, td = predict(model, [items[i] for i in order], cs, direction,
                                       bs, decoder, pad=pad)
        back = sorted(range(len(order)), key=lambda k: order[k])
        return [preds[k] for k in back], [paths[k] for k in back], tc, td
    model.eval()
    ds = D.Lines(items, cs, train=False, direction=direction)
    preds, paths, t_cnn, t_dec = [], [], 0.0, 0.0
    with torch.no_grad():
        for s in range(0, len(ds), bs):
            x, widths, _, _ = D.collate([ds[i] for i in range(s, min(s + bs, len(ds)))])
            if pad:
                x = torch.nn.functional.pad(x, (0, pad))
            t0 = time.perf_counter()
            out = model(x)
            t1 = time.perf_counter()
            xmax = out.shape[1] if model.kind == "ctc" else out[0].shape[2]
            xl = M.ncols(model, widths).clamp(max=xmax).tolist()
            for b, X in enumerate(xl):
                if model.kind == "ctc":
                    ids, path = DEC.greedy(out[b].numpy(), X), None
                else:
                    log_c, log_m, _ = out
                    if decoder == "marginal_rs":         # R2: 4-best, exact rescoring
                        ids, path = rescore(model, log_c[b], log_m[b], DEC.marginal_nbest(
                            log_c[b].numpy(), log_m[b].numpy(), model.moves, model.carry,
                            X, 4, 4, 4), X), None
                    elif decoder == "marginal":          # D40, beam 4 / top 4
                        ids, path = DEC.marginal(log_c[b].numpy(), log_m[b].numpy(),
                                                 model.moves, model.carry, X, 4, 4)
                    else:
                        ids, path = DEC.viterbi(log_c[b].numpy(), log_m[b].numpy(),
                                                model.moves, model.carry, X)
                preds.append(cs.decode(ids))
                paths.append(path)
            t_dec += time.perf_counter() - t1
            t_cnn += t1 - t0
    return preds, paths, t_cnn, t_dec


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cs = D.Charset(ck["chars"])
    a = ck["args"]
    kw = dict(grid=a["grid"], carry=a["carry"],
              mixconv=a.get("mixconv", False), se=a.get("se", False),
              inception=a.get("inception", False), proj_res=a.get("proj_res", False),
              wide_ctx=a.get("wide_ctx", False), depth=a.get("depth", 0),
              block=a.get("block", "ds"), stem=a.get("stem", "conv"), gru=a.get("gru", 0), aux=a.get("aux", 0.0),
              fast=a.get("fast", ""), lite=a.get("lite", ""))
    m = M.build(a["model"], len(cs), size=a["size"], **kw)
    M.fit_to_state(m, ck["state"])          # pruned checkpoints (D137): widths come from the weights
    m.load_state_dict(ck["state"])
    return m, cs, a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="iam", choices=sorted(D.RAW), help="D149: dataset (data.py reads it from argv)")
    p.add_argument("--split", default="test")
    p.add_argument("--lines", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default="")
    p.add_argument("--decoder", default="viterbi", choices=["viterbi", "marginal", "marginal_rs"])
    p.add_argument("--bs", type=int, default=1, help="lines per batch (fable_review R4)")
    p.add_argument("--sort-width", action="store_true",
                   help="with --bs > 1: batches of similar width (fable_review R4)")
    p.add_argument("--pad-right", type=int, default=0,
                   help="blank px appended to every batch (fable_review R4); choose on validation")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model, cs, targs = load(a.ckpt)
    items = D.load_split(a.split, height=targs.get("height", 64), prep=targs.get("prep", "none"),
                         clean=targs.get("clean_text", 0), xscale=targs.get("xscale", 1.0))   # D158: as trained
    if a.lines:
        items = items[: a.lines]
    predict(model, items[:3], cs, targs["direction"], decoder=a.decoder)  # jit warm-up
    preds, _, tc, td = predict(model, items, cs, targs["direction"], decoder=a.decoder,
                               bs=a.bs, sort=a.sort_width, pad=a.pad_right)
    refs = [t for _, t in items]
    sc = D.scores(preds, refs)
    n = len(items)
    res = dict(ckpt=a.ckpt, split=a.split, decoder=a.decoder, lines=n, **sc,
               threads=a.threads, ms_per_line=1000 * (tc + td) / n,
               ms_cnn=1000 * tc / n, ms_decode=1000 * td / n,
               decode_share=td / (tc + td), params=M.n_params(model),
               mb_fp32=M.n_params(model) * 4 / 2**20)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                      for k, v in res.items()}))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(f"{a.out}/metrics_{a.split}.json", "w") as f:
            json.dump(res, f, indent=1)
        with open(f"{a.out}/predictions_{a.split}.tsv", "w", encoding="utf-8") as f:
            for (_, r), pr in zip(items, preds):
                f.write(f"{r}\t{pr}\n")


if __name__ == "__main__":
    main()
