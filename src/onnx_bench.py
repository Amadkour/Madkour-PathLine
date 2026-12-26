"""ONNX Runtime and INT8 speed for a DMWD checkpoint (D101): the same lines,
the same marginal decoder, timed CNN vs decode like evaluate.py.

python src/onnx_bench.py --ckpt data/eval_copies/X.pt --out benchmark/<dir>
       [--lines 200] [--threads 4] [--calib 200] [--split test]

Writes <out>/model_fp32.onnx, <out>/model_int8.onnx (static QDQ, per-channel,
calibrated on --calib TRAIN lines, never test), and <out>/metrics.json with
one row per engine: torch, ort fp32, ort int8.
"""

import argparse
import re
import json
import os
import time

import numpy as np
import torch

import data as D
import decode as DEC
import evaluate as E
import model as M


class Head(torch.nn.Module):
    """The model without the raw logits output (only the decoder's inputs)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        log_c, log_m, _ = self.m(x)
        return log_c, log_m


def batches(items, cs, direction):
    ds = D.Lines(items, cs, train=False, direction=direction)
    for i in range(len(ds)):
        x, widths, _, _ = D.collate([ds[i]])
        yield x, widths


def run(engine, model, items, cs, direction, pad=0):
    preds, t_cnn, t_dec = [], 0.0, 0.0
    for x, widths in batches(items, cs, direction):
        if pad:                                  # D136: as evaluate.py --pad-right; the path end stays
            x = torch.nn.functional.pad(x, (0, pad))
        t0 = time.perf_counter()
        log_c, log_m = engine(x)
        t1 = time.perf_counter()
        X = min(int(M.ncols(model, int(widths[0]))), log_c.shape[2])
        ids, _ = DEC.marginal(log_c[0], log_m[0], model.moves, model.carry, X, 4, 4)
        preds.append(cs.decode(ids))
        t_dec += time.perf_counter() - t1
        t_cnn += t1 - t0
    return preds, t_cnn, t_dec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--lines", type=int, default=200)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--calib", type=int, default=200)
    p.add_argument("--engines", default="torch,fp32,int8")
    p.add_argument("--exclude", default="", help=r"regex: nodes kept in fp32, e.g. net\.0/|_head|Softmax")
    p.add_argument("--calib-method", default="minmax", choices=["minmax", "entropy", "percentile"])
    p.add_argument("--pad-right", type=int, default=0, help="blank px appended to every line at inference (D136)")
    p.add_argument("--int8-name", default="model_int8.onnx")
    p.add_argument("--no-rewrite", action="store_true", help="keep ORT's slow channel Softmax (D122)")
    p.add_argument("--profile", type=int, default=0, help="profile N lines per ORT engine, top ops to profile_<engine>.txt")
    a = p.parse_args()
    if os.path.exists(f"{a.out}/metrics.json"):
        raise SystemExit(f"{a.out}/metrics.json exists")
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)

    import onnxruntime as ort
    model, cs, targs = E.load(a.ckpt)
    model.eval()
    head = Head(model).eval()    # export restores the WRAPPER's mode: a fresh Head is in training mode (D101)
    h, prep, direction = targs.get("height", 64), targs.get("prep", "none"), targs["direction"]
    items = D.load_split(a.split, height=h, prep=prep)
    if a.lines:
        items = items[: a.lines]

    f32 = f"{a.out}/model_fp32.onnx"
    if not os.path.exists(f32):
        x, _ = next(batches(items, cs, direction))
        torch.onnx.export(head, x, f32, input_names=["x"],
                          output_names=["log_c", "log_m"], opset_version=17,
                          dynamic_axes={"x": {3: "w"}, "log_c": {2: "xw"},
                                        "log_m": {3: "xw"}}, dynamo=False)
        if not a.no_rewrite:
            import onnx_rewrite
            print(f"rewrite: {onnx_rewrite.softmax_channels(f32, f32)} channel softmax", flush=True)
    i8 = f"{a.out}/{a.int8_name}"
    if "int8" in a.engines and not os.path.exists(i8):
        from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                              QuantType, quantize_static)
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = f"{a.out}/model_fp32_pre.onnx"
        quant_pre_process(f32, pre, skip_symbolic_shape=True)
        cal = D.load_split("train", height=h, prep=prep)
        cal = [cal[k] for k in np.random.RandomState(0).permutation(len(cal))[: a.calib]]

        class Reader(CalibrationDataReader):
            def __init__(self):
                xs = [x for x, _ in batches(cal, cs, direction)]
                if a.calib_method != "minmax":
                    # entropy / percentile keep and stack every activation of every line: one fixed width
                    # (zero padding like collate), cropped to 512 px so the stack fits in memory
                    W = 512
                    xs = [torch.nn.functional.pad(x[..., :W], (0, max(0, W - x.shape[-1]))) for x in xs]
                self.it = (dict(x=x.numpy()) for x in xs)

            def get_next(self):
                return next(self.it, None)

        import re
        import onnx
        from onnxruntime.quantization import CalibrationMethod
        skip = [n.name for n in onnx.load(pre).graph.node
                if a.exclude and re.search(a.exclude, n.name)]
        print(f"int8: {len(skip)} nodes kept in fp32", flush=True)
        if a.calib_method == "percentile":
            import calib_lowmem                  # D136: same file, a fraction of the memory
            calib_lowmem.install()
        quantize_static(pre, i8, Reader(), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, nodes_to_exclude=skip,
                        calibrate_method=dict(minmax=CalibrationMethod.MinMax,
                                              entropy=CalibrationMethod.Entropy,
                                              percentile=CalibrationMethod.Percentile)[a.calib_method])

    def session(path, prof=""):
        o = ort.SessionOptions()
        if prof:
            o.enable_profiling = True
            o.profile_file_prefix = prof
        o.intra_op_num_threads = a.threads
        o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        return lambda x: s.run(None, {"x": x.numpy()})

    def torch_engine(x):
        with torch.no_grad():
            lc, lm = head(x)
        return lc.numpy(), lm.numpy()

    engines = dict(torch=torch_engine)
    if "fp32" in a.engines:
        engines["fp32"] = session(f32)
    if "int8" in a.engines:
        engines["int8"] = session(i8)
    refs = [t for _, t in items]
    rows = []
    for name in a.engines.split(","):
        eng = engines[name]
        run(eng, model, items[:3], cs, direction)              # warm-up
        preds, tc, td = run(eng, model, items, cs, direction, a.pad_right)
        n = len(items)
        r = dict(engine=name, lines=n, **D.scores(preds, refs), threads=a.threads,
                 ms_per_line=1000 * (tc + td) / n, ms_cnn=1000 * tc / n,
                 ms_decode=1000 * td / n)
        rows.append(r)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                          for k, v in r.items()}), flush=True)
        with open(f"{a.out}/predictions_{name}.tsv", "w", encoding="utf-8") as f:
            for rf, pr in zip(refs, preds):
                f.write(f"{rf}\t{pr}\n")
    if a.profile:
        import collections, glob
        for name, path in (("fp32", f32), ("int8", i8)):
            if name not in a.engines:
                continue
            o = ort.SessionOptions()
            o.intra_op_num_threads, o.inter_op_num_threads = a.threads, 1
            o.enable_profiling, o.profile_file_prefix = True, f"{a.out}/prof_{name}"
            s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
            for x, _ in batches(items[: a.profile], cs, direction):
                s.run(None, {"x": x.numpy()})
            s.end_profiling()
        for fn in glob.glob(f"{a.out}/prof_*.json"):
            ev = json.load(open(fn))
            tot = collections.Counter()
            for e in ev:
                if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
                    tot[e["name"][: -len("_kernel_time")]] += e["dur"]
            allt = sum(tot.values()) or 1
            grp = collections.Counter()
            for k, v in tot.items():
                m = re.search(r"net\.(\d+)", k)
                grp["net." + m.group(1) if m else k.split("/")[-1][:30]] += v
            with open(fn[:-5] + ".txt", "w") as f:
                for k, v in grp.most_common(25):
                    f.write(f"{100 * v / allt:5.1f}%  {k}\n")
    sizes = {os.path.basename(q): os.path.getsize(q) / 2**20
             for q in (f32, i8) if os.path.exists(q)}
    json.dump(dict(ckpt=a.ckpt, split=a.split, pad_right=a.pad_right, calib=a.calib, exclude=a.exclude, rows=rows, mb=sizes,
                   ort=ort.__version__, torch=torch.__version__),
              open(f"{a.out}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
