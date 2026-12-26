"""Retsinas et al. INT8 on ONNX Runtime (D120): is our speed win only INT8 vs fp32?
Their fp32 ONNX (exported by onnx_retsinas.py, same weights and preprocessing)
is quantized two ways and timed against fp32 on the same lines:
  int8_static : our own recipe (static QDQ, per-channel, percentile calibration
                on --calib TRAIN lines, never test), as onnx_bench.py does for us
  int8_dynamic: dynamic quantization (weights INT8, activations on the fly), the
                usual recipe for LSTM models
The faster of the two that keeps accuracy is their fair INT8 number.

python -I src/onnx_retsinas_int8.py --repo external/retsinas/repo --fp32 <their .onnx>
       --out benchmark/<dir> [--lines 200] [--threads 4] [--calib 200]
Run with external/venv (their code is untrusted, D93).
"""

import argparse
import importlib.util
import json
import os
import sys
import time

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)                                  # -I drops it

import numpy as np

import data as D
import sota_retsinas as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--fp32", required=True, help="retsinas_fp32.onnx from onnx_retsinas.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--lines", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--calib", type=int, default=200)
    ap.add_argument("--height", type=int, default=56)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    os.makedirs(a.out)
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    classes = [str(c) for c in np.load(f"{a.repo}/saved_models/classes.npy",
                                       allow_pickle=False)]
    f32 = a.fp32
    pre = f"{a.out}/retsinas_fp32_pre.onnx"
    quant_pre_process(f32, pre, skip_symbolic_shape=True)

    dyn = f"{a.out}/retsinas_int8_dynamic.onnx"
    # ConvInteger has no CPU kernel in ORT: dynamic INT8 on MatMul/Gemm/LSTM only, convs stay fp32
    quantize_dynamic(pre, dyn, weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm", "LSTM"])

    R.use_repo(a.repo)
    tr = R.originals("train")
    pick = np.random.RandomState(0).permutation(len(tr))[: a.calib]
    cal = [R.prep(tr[k][0], a.height).numpy() for k in pick]
    del tr

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = (dict(x=x) for x in cal)

        def get_next(self):
            return next(self.it, None)

    sta = f"{a.out}/retsinas_int8_static.onnx"
    try:
        quantize_static(pre, sta, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.Percentile)
    except Exception as e:                               # report, keep the other engines
        print(f"static int8 failed: {e!r}", flush=True)
        sta = None

    def session(path):
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = a.threads, 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

    def greedy(y):
        ids = y.argmax(2)[:, 0].tolist()
        tt = [v for j, v in enumerate(ids) if j == 0 or v != ids[j - 1]]
        return "".join(classes[t - 1] for t in tt if t != 0).strip()

    items = R.originals(a.split, a.lines)
    refs = [t for _, t in items]
    xs = [R.prep(im, a.height).numpy() for im, _ in items]
    paths = dict(fp32=f32, int8_dynamic=dyn)
    if sta:
        paths["int8_static"] = sta
    rows = []
    for name, path in paths.items():
        try:
            s = session(path)
        except Exception as e:                           # report, keep the other engines
            print(f"{name} cannot run: {e!r}"[:300], flush=True)
            continue
        for x in xs[:3]:
            greedy(s.run(None, {"x": x})[0])            # warm-up
        preds, t = [], 0.0
        for x in xs:
            t0 = time.perf_counter()
            preds.append(greedy(s.run(None, {"x": x})[0]))
            t += time.perf_counter() - t0
        r = dict(engine=name, lines=len(xs), **D.scores(preds, refs), threads=a.threads,
                 ms_per_line=1000 * t / len(xs), mb=os.path.getsize(path) / 2**20)
        rows.append(r)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                          for k, v in r.items()}), flush=True)
    json.dump(dict(rows=rows, height=a.height, ort=ort.__version__, calib=a.calib),
              open(f"{a.out}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
