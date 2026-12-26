"""Re-time a system of sota_eval.py with the paper's latency protocol: CPU,
N threads, warm-up, then the first --lines test lines one at a time.

python src/sota_retime.py --system convtext --threads 4 --lines 200 --out benchmark/<dir>
"""

import argparse
import datetime
import json
import os
import sys
import time

import torch

import data as D
import sota_eval as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="convtext", choices=sorted(S.SYSTEMS))
    ap.add_argument("--lines", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    torch.set_num_threads(a.threads)
    sysm = S.SYSTEMS[a.system]()
    items = S.originals("test")[: a.lines]
    with torch.no_grad():
        for im, _ in items[: a.warmup]:
            sysm(sysm.prep(im))
        preds, ts = [], []
        for im, _ in items:
            x = sysm.prep(im)
            t0 = time.perf_counter()
            preds.append(sysm(x))
            ts.append(time.perf_counter() - t0)
    refs = [s for _, s in items]
    params = sum(p.numel() for p in sysm.model.parameters())
    ts.sort()
    res = dict(system=a.system, split="test", lines=len(items), **D.scores(preds, refs),
               threads=a.threads, ms_per_line=1000 * sum(ts) / len(ts),
               ms_median=1000 * ts[len(ts) // 2], params=params,
               mb_fp32=params * 4 / 2**20)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                      for k, v in res.items()}))
    os.makedirs(a.out)
    json.dump(res, open(f"{a.out}/metrics_test.json", "w"), indent=1)
    json.dump(dict(what=f"{a.system}: latency re-time, first {len(items)} test lines "
                        "one at a time, greedy CTC; the scores here are on those "
                        "lines only", machine="pc", threads=a.threads,
                   warmup=a.warmup, torch=torch.__version__, note=a.note,
                   date=datetime.datetime.now().isoformat(), argv=sys.argv),
              open(f"{a.out}/run.json", "w"), indent=1)
    with open(f"{a.out}/predictions_test.tsv", "w", encoding="utf-8") as f:
        for r, p in zip(refs, preds):
            f.write(f"{r}\t{p}\n")


if __name__ == "__main__":
    main()
