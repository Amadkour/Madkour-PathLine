"""D136: quantisation-aware fine-tuning for the static INT8 ORT file (onnx_bench.py: per-channel symmetric INT8 weights, UINT8 activations).
attach(model) makes every Conv2d (except names matching `skip`, the heads, fp32 by D134) see rounded weights and a rounded input.
Straight-through gradients. No parameters, buffers or state-dict keys are added: a QAT checkpoint is a normal checkpoint.
Per-channel weight scales commute with the BatchNorm ORT folds into the conv, so no explicit folding is needed here.
Activation ranges: moving average of the batch min / max; the first WARM training batches only observe."""
import re
import torch
import torch.nn as nn

WARM, MOM = 50, 0.02


def _ste(x, q):
    return x + (q - x).detach()


def fq_weight(w):
    s = w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-8) / 127
    return _ste(w, (w / s).round().clamp(-127, 127) * s)


def fq_act(x, lo, hi):
    lo, hi = lo.clamp(max=0), hi.clamp(min=0)
    s = ((hi - lo) / 255).clamp_min(1e-8)
    z = (-lo / s).round()
    c = torch.minimum(torch.maximum(x, -z * s), (255 - z) * s)      # zero gradient outside the range
    return _ste(c, (c / s).round() * s)


class QConv2d(nn.Conv2d):
    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            r = self.__dict__["_q"]
            if self.training:
                lo, hi = x.detach().amin(), x.detach().amax()
                if r["n"] == 0:
                    r["lo"], r["hi"] = lo, hi
                else:
                    r["lo"] = r["lo"].to(x.device).lerp(lo, MOM)
                    r["hi"] = r["hi"].to(x.device).lerp(hi, MOM)
                r["n"] += 1
            on = r["n"] >= WARM
            w = fq_weight(self.weight.float()) if on else self.weight
            if on:
                x = fq_act(x, r["lo"].to(x.device), r["hi"].to(x.device))
        return self._conv_forward(x, w, self.bias)


def attach(model, skip=r"_head"):
    k = 0
    for n, m in model.named_modules():
        if type(m) is nn.Conv2d and not re.search(skip, n):
            m.__class__ = QConv2d
            m.__dict__["_q"] = dict(n=0, lo=None, hi=None)
            k += 1
    return k
