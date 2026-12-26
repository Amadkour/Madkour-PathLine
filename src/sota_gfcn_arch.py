"""GFCN (Coquenet et al., ICFHR 2020): the released WEIGHTS are not downloadable
(see the run.json this writes), so this only builds the released ARCHITECTURE
(source/models.py, parameters of source/main.py) with random weights and
measures parameters and CPU latency. No accuracy.

python -I src/sota_gfcn_arch.py --repo external/gfcn/repo --threads 4 --out benchmark/<dir>

Input as their format_data.py ("64H_NKR"): height 64, width unchanged from the
original IAM line image. Ours are the Hugging Face lines (128 px high, enlarged),
so the width is scaled by --wscale (0.875 = the scale that suited Retsinas best).
"""

import argparse
import importlib.util
import json
import os
import sys
import time

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

import numpy as np
import torch
from PIL import Image

import sota_retsinas as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--lines", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--wscale", type=float, default=0.875)
    ap.add_argument("--vocab", type=int, default=79)
    ap.add_argument("--out", default="")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.out and os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    spec = importlib.util.spec_from_file_location("gfcn_models", f"{a.repo}/source/models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.GFCN(dict(                                 # source/main.py
        normalization=dict(type="instance", eps=0.001, momentum=0.99, num_group=32,
                           track_running_stats=False),
        device="cpu", vocab_size=a.vocab, input_channels=1, nb_gate=6, dropout=0.4))
    net.eval()
    items = R.originals("test", a.lines)
    xs = []
    for im, _ in items:
        w = max(16, round(im.shape[1] * a.wscale))
        x = np.asarray(Image.fromarray(im).resize((w, 64), Image.LANCZOS), np.float32)
        xs.append(torch.from_numpy((x - x.mean()) / (x.std() + 1e-6))[None, None])
    ts = []
    with torch.no_grad():
        for x in xs[:5]:
            net(x)                                       # warm-up
        for x in xs:
            t0 = time.perf_counter()
            ids = net(x)[0].argmax(0).tolist()           # greedy CTC, as ocr.py
            [v for j, v in enumerate(ids) if (j == 0 or v != ids[j - 1]) and v != a.vocab]
            ts.append(time.perf_counter() - t0)
    params = sum(p.numel() for p in net.parameters())
    ts.sort()
    res = dict(system="gfcn (architecture only, random weights)", split="test",
               lines=len(xs), cer=None, wer=None, cer_norm=None, wer_norm=None,
               paper_cer_test=7.99, threads=a.threads,
               ms_per_line=1000 * sum(ts) / len(ts), ms_median=1000 * ts[len(ts) // 2],
               mean_width=float(np.mean([x.shape[-1] for x in xs])),
               params=params, mb_fp32=params * 4 / 2**20)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                      for k, v in res.items()}))
    if a.out:
        os.makedirs(a.out)
        json.dump(res, open(f"{a.out}/metrics_test.json", "w"), indent=1)
        json.dump(dict(torch=torch.__version__, argv=sys.argv, note=a.note),
                  open(f"{a.out}/run_auto.json", "w"), indent=1)


if __name__ == "__main__":
    main()
