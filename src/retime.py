"""Clean CPU latency (D91, plan item E6): one model at a time, fixed thread
count, the same first N test lines, after a warm-up; prints params and
ms/line (CNN + marginal decoder). Run it with nothing else heavy on the PC.

python src/retime.py --threads 4 --lines 200 A.pt B.pt ...
"""

import argparse
import json

import torch

import data as D
import evaluate as E
import model as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lines", type=int, default=200)
    ap.add_argument("--out", default="")
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    res = []
    for c in o.ckpts:
        m, cs, a = E.load(c)
        items = D.load_split("test", prep=a.get("prep", "none"))[: o.lines]
        E.predict(m, items[:5], cs, a["direction"], decoder="marginal")      # warm-up
        _, _, tc, td = E.predict(m, items, cs, a["direction"], decoder="marginal")
        r = dict(ckpt=c, params=M.n_params(m), threads=o.threads, lines=len(items),
                 ms_per_line=1000 * (tc + td) / len(items),
                 ms_cnn=1000 * tc / len(items), ms_decode=1000 * td / len(items))
        print(json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}),
              flush=True)
        res.append(r)
    if o.out:
        with open(o.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
