"""D136: ORT percentile calibration without keeping every activation of every line in memory (it ran out of memory on the PC).
Two passes, one line at a time: pass 1 takes each tensor's min / max, pass 2 fills ONE histogram with ORT's own bins for that range,
so the histograms, and the INT8 file, are the same as ORT's single big pass."""
import numpy as np
from onnxruntime.quantization import calibrate as C


def collect_data(self, reader):
    assert self.method == "percentile" and self.symmetric          # ORT's default: histogram of |x|
    xs = []
    while True:
        x = reader.get_next()
        if not x:
            break
        xs.append(x)
    keep = [o.name for o in self.infer_session.get_outputs() if o.name in self.tensors_to_calibrate]
    st = {}
    for x in xs:
        for n, v in zip(keep, self.infer_session.run(keep, x)):
            b = np.absolute(v)
            c = (np.nanmin(v), np.nanmax(v), b.min(), b.max())
            st[n] = tuple(f(p, q) for f, p, q in zip((min, max, min, max), st[n], c)) if n in st else c
    self.collector = C.HistogramCollector(method=self.method, symmetric=self.symmetric, num_bins=self.num_bins,
                                          num_quantized_bins=self.num_quantized_bins, percentile=self.percentile, scenario=self.scenario)
    H = self.collector.histogram_dict
    for x in xs:
        for n, v in zip(keep, self.infer_session.run(keep, x)):
            lo, hi, a, b = st[n]
            h, e = np.histogram(np.absolute(v).ravel(), bins=self.num_bins, range=(a, b))
            H[n] = (H[n][0] + h if n in H else h, e.astype(v.dtype), lo, hi)
    self.clear_collected_data()


def install():
    C.HistogramCalibrater.collect_data = collect_data
