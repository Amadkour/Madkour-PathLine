"""Run a published state-of-the-art system on the IAM test lines, on CPU.

python src/sota_eval.py --system convtext [--lines N] [--threads 1]

Each system gets its own preprocessing from the original Hugging Face images,
as in its released code. Writes benchmark/<date>_sota_<system>/ with
metrics_test.json, predictions_test.tsv and run.json.
"""

import argparse
import datetime
import io
import json
import os
import re
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image

import data as D

SOTA = f"{D.ROOT}/checkpoints/sota"


def originals(split):
    import pyarrow.parquet as pq
    t = pq.read_table(f"{D.ROOT}/data/raw/iam_line/data/{split}.parquet").to_pydict()
    return [(Image.open(io.BytesIO(i["bytes"])).convert("L"), s)
            for i, s in zip(t["image"], t["text"])]


class ConvText:
    """HTR-ConvText (2025), DAIR-Group/HTR-ConvText, checkpoints/iam.pth."""

    alphabet = (' !"#&\'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                'abcdefghijklmnopqrstuvwxyz')

    def __init__(self):
        root = f"{SOTA}/htr-convtext"
        # their folder `model/` (no __init__) would lose to src/model.py
        import importlib
        import types
        pkg = types.ModuleType("model")
        pkg.__path__ = [f"{root}/model"]
        saved = sys.modules.get("model")
        sys.modules["model"] = pkg
        htr_convtext = importlib.import_module("model.htr_convtext")
        if saved is not None:
            sys.modules["model"] = saved
        self.model = htr_convtext.create_model(nb_cls=80, img_size=[64, 512])
        ck = torch.load(f"{root}/checkpoints/iam.pth", map_location="cpu",
                        weights_only=False)
        sd = OrderedDict((re.sub("module.", "", k), v)
                         for k, v in ck["state_dict_ema"].items())
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()

    def prep(self, im):
        w = min(int(im.width * 64 / im.height), 512)
        a = np.asarray(im.resize((w, 64)), dtype=np.float32) / 255.0
        a = np.pad(a, ((0, 0), (0, 512 - w)), constant_values=1.0)
        return torch.from_numpy(a)[None, None]

    def __call__(self, x):
        p = self.model(x).float()[0].argmax(-1).tolist()
        out, prev = [], 0
        for i in p:
            if i != prev and i != 0:
                out.append(self.alphabet[i - 1])
            prev = i
        return "".join(out)


SYSTEMS = {"convtext": ConvText}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--lines", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sysm = SYSTEMS[a.system]()
    items = originals("test")
    if a.lines:
        items = items[: a.lines]
    with torch.no_grad():
        for im, _ in items[:3]:
            sysm(sysm.prep(im))                         # warm-up
        preds, t = [], 0.0
        for im, _ in items:
            x = sysm.prep(im)
            t0 = time.perf_counter()
            preds.append(sysm(x))
            t += time.perf_counter() - t0
    refs = [s for _, s in items]
    sc = D.scores(preds, refs)
    params = sum(p.numel() for p in sysm.model.parameters())
    res = dict(system=a.system, lines=len(items), **sc,
               threads=a.threads, ms_per_line=1000 * t / len(items),
               params=params, mb_fp32=params * 4 / 2**20, source="run locally")
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                      for k, v in res.items()}))
    out = f"{D.ROOT}/benchmark/{datetime.date.today():%Y-%m-%d}_sota_{a.system}"
    k = 1
    while os.path.exists(out + ("" if k == 1 else f"_{k}")):
        k += 1
    out += "" if k == 1 else f"_{k}"
    os.makedirs(out)
    json.dump(res, open(f"{out}/metrics_test.json", "w"), indent=1)
    json.dump(dict(args=vars(a), date=datetime.datetime.now().isoformat(),
                   torch=torch.__version__), open(f"{out}/run.json", "w"), indent=1)
    with open(f"{out}/predictions_test.tsv", "w", encoding="utf-8") as f:
        for r, p in zip(refs, preds):
            f.write(f"{r}\t{p}\n")


if __name__ == "__main__":
    main()
