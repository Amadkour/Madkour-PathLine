"""Retsinas et al., "Best Practices for a HTR System" (DAS 2022), released
weights, on OUR IAM line split (the Hugging Face parquet, as data.load_split).

python -I src/sota_retsinas.py --repo external/retsinas/repo [--split test]
       [--lines N] [--threads 2] [--height 64] [--out benchmark/<dir>]

Their line images are cut from the forms at half resolution; ours are the
Hugging Face lines, all 128 px high. --height is the height ours are resized to
(aspect kept) before THEIR preprocessing (loaded from utils/preprocessing.py in --repo):
no upscaling, at most 112 x 1008, median padding to 128 x 1024, ink high.
Decoding: greedy CTC on the recurrent head, as their evaluate.py.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import types

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)                                  # -I drops it

import numpy as np
import torch
from PIL import Image
from skimage.transform import resize

import data as D


def originals(split, n=0):
    import pyarrow.parquet as pq
    t = pq.read_table(f"{D.ROOT}/data/raw/iam_line/data/{split}.parquet")
    if n:
        t = t.slice(0, n)
    t = t.to_pydict()
    return [(np.asarray(Image.open(io.BytesIO(i["bytes"])).convert("L")), s)
            for i, s in zip(t["image"], t["text"])]


_preprocess = None


def use_repo(repo):
    """Load the baseline's own preprocess() from its repository (not redistributed here)."""
    global _preprocess
    spec = importlib.util.spec_from_file_location("retsinas_preprocessing",
                                                  f"{repo}/utils/preprocessing.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _preprocess = mod.preprocess


def their_preprocess(img):
    if _preprocess is None:
        raise RuntimeError("call use_repo(<their repository>) first")
    return _preprocess(img, (128, 1024))


def prep(a, height):
    img = 1 - a / 255.0                                  # load_image
    if height and height != img.shape[0]:
        w = max(8, round(img.shape[1] * height / img.shape[0]))
        img = resize(image=img, output_shape=(height, w))
    return torch.from_numpy(their_preprocess(img)).float()[None, None]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--lines", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.out and os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    torch.set_num_threads(a.threads)

    spec = importlib.util.spec_from_file_location("retsinas_models", f"{a.repo}/models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    arch = types.SimpleNamespace(                        # config.yaml
        cnn_cfg=[[2, 64], "M", [3, 128], "M", [2, 256]], head_type="both",
        rnn_type="lstm", rnn_layers=3, rnn_hidden_size=256, flattening="maxpool",
        stn=False)
    classes = [str(c) for c in np.load(f"{a.repo}/saved_models/classes.npy",
                                       allow_pickle=False)]
    net = mod.HTRNet(arch, len(classes) + 1)
    wpath = f"{a.repo}/saved_models/htrnet.pt"
    net.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True),
                        strict=True)
    net.eval()

    def run(x):
        o = net(x)[0]                                    # recurrent head
        ids = o.argmax(2)[:, 0].tolist()
        tt = [v for j, v in enumerate(ids) if j == 0 or v != ids[j - 1]]
        return "".join(classes[t - 1] for t in tt if t != 0).strip()

    use_repo(a.repo)
    items = originals(a.split, a.lines)
    with torch.no_grad():
        for im, _ in items[:3]:
            run(prep(im, a.height))                      # warm-up
        preds, t = [], 0.0
        for im, _ in items:
            x = prep(im, a.height)
            t0 = time.perf_counter()
            preds.append(run(x))
            t += time.perf_counter() - t0
    refs = [s for _, s in items]
    params = sum(p.numel() for p in net.parameters())
    res = dict(system="retsinas", split=a.split, lines=len(items), height=a.height,
               **D.scores(preds, refs), threads=a.threads,
               ms_per_line=1000 * t / len(items), params=params,
               mb_fp32=params * 4 / 2**20)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                      for k, v in res.items()}), flush=True)
    if a.out:
        os.makedirs(a.out)
        json.dump(res, open(f"{a.out}/metrics_{a.split}.json", "w"), indent=1)
        with open(f"{a.out}/predictions_{a.split}.tsv", "w", encoding="utf-8") as f:
            for r, p in zip(refs, preds):
                f.write(f"{r}\t{p}\n")
        json.dump(dict(weights_sha256=sha256(wpath), classes=classes,
                       torch=torch.__version__, argv=sys.argv, note=a.note),
                  open(f"{a.out}/run_auto.json", "w"), indent=1)


if __name__ == "__main__":
    main()
