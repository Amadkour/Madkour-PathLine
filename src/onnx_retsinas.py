"""Retsinas et al. on ONNX Runtime (D101): the same released weights,
preprocessing and greedy CTC as sota_retsinas.py, so the speed comparison
with our ONNX model is runtime against runtime.

python -I src/onnx_retsinas.py --repo external/retsinas/repo --out benchmark/<dir>
       [--lines 200] [--threads 4] [--height 56]
Run with external/venv (their code is untrusted, D93).
"""

import argparse
import importlib.util
import json
import os
import sys
import time
import types

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)                                  # -I drops it

import numpy as np
import torch

import data as D
import sota_retsinas as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--lines", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--height", type=int, default=56)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    os.makedirs(a.out)
    torch.set_num_threads(a.threads)
    import onnxruntime as ort

    spec = importlib.util.spec_from_file_location("retsinas_models", f"{a.repo}/models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    arch = types.SimpleNamespace(
        cnn_cfg=[[2, 64], "M", [3, 128], "M", [2, 256]], head_type="both",
        rnn_type="lstm", rnn_layers=3, rnn_hidden_size=256, flattening="maxpool",
        stn=False)
    classes = [str(c) for c in np.load(f"{a.repo}/saved_models/classes.npy",
                                       allow_pickle=False)]
    net = mod.HTRNet(arch, len(classes) + 1)
    net.load_state_dict(torch.load(f"{a.repo}/saved_models/htrnet.pt",
                                   map_location="cpu", weights_only=True), strict=True)
    net.eval()

    class Rec(torch.nn.Module):                          # the recurrent head only
        def __init__(self):
            super().__init__()
            self.n = net

        def forward(self, x):
            return self.n(x)[0]

    R.use_repo(a.repo)
    items = R.originals(a.split, a.lines)
    path = f"{a.out}/retsinas_fp32.onnx"
    rec = Rec().eval()
    torch.onnx.export(rec, R.prep(items[0][0], a.height), path, input_names=["x"],
                      output_names=["y"], opset_version=17, dynamo=False)
    net.eval()

    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = a.threads, 1
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

    def greedy(y):
        ids = y.argmax(2)[:, 0].tolist()
        tt = [v for j, v in enumerate(ids) if j == 0 or v != ids[j - 1]]
        return "".join(classes[t - 1] for t in tt if t != 0).strip()

    engines = dict(torch=lambda x: rec(x).numpy(),
                   ort=lambda x: s.run(None, {"x": x.numpy()})[0])
    refs = [t for _, t in items]
    xs = [R.prep(im, a.height) for im, _ in items]
    rows = []
    with torch.no_grad():
        for name, eng in engines.items():
            for x in xs[:3]:
                greedy(eng(x))                           # warm-up
            preds, t = [], 0.0
            for x in xs:
                t0 = time.perf_counter()
                preds.append(greedy(eng(x)))
                t += time.perf_counter() - t0
            r = dict(engine=name, lines=len(xs), **D.scores(preds, refs),
                     threads=a.threads, ms_per_line=1000 * t / len(xs))
            rows.append(r)
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                              for k, v in r.items()}), flush=True)
    json.dump(dict(rows=rows, height=a.height, ort=ort.__version__,
                   mb=os.path.getsize(path) / 2**20), open(f"{a.out}/metrics.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
