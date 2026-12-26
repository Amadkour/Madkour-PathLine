"""Graph rewrites for ONNX Runtime speed (D122). Same maths, weights untouched.

softmax_channels: ORT's Softmax over axis 1 of a 4D tensor (the WideStem's soft channel
assignment) transposes the tensor and was ~15 % of a line's time. It becomes
exp(x - max) / sum(exp(x - max)) with reductions over axis 1."""

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def softmax_channels(src, dst):
    m = onnx.load(src)
    g = m.graph
    op = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    new, k = [], 0
    for n in g.node:
        ax = next((a.i for a in n.attribute if a.name == "axis"), -1)
        if n.op_type != "Softmax" or ax != 1:
            new.append(n)
            continue
        x, y, p = n.input[0], n.output[0], f"softmax_ch{k}_"
        k += 1
        if op >= 18:
            g.initializer.append(nh.from_array(np.array([1], "int64"), p + "ax"))
            rmax = h.make_node("ReduceMax", [x, p + "ax"], [p + "mx"], keepdims=1)
        else:
            rmax = h.make_node("ReduceMax", [x], [p + "mx"], axes=[1], keepdims=1)
        if op >= 13:
            g.initializer.append(nh.from_array(np.array([1], "int64"), p + "ax2"))
            rsum = h.make_node("ReduceSum", [p + "e", p + "ax2"], [p + "s"], keepdims=1)
        else:
            rsum = h.make_node("ReduceSum", [p + "e"], [p + "s"], axes=[1], keepdims=1)
        new += [rmax, h.make_node("Sub", [x, p + "mx"], [p + "d"]),
                h.make_node("Exp", [p + "d"], [p + "e"]), rsum,
                h.make_node("Div", [p + "e", p + "s"], [y])]
    del g.node[:]
    g.node.extend(new)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return k
