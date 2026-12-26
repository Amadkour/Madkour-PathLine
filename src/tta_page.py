"""One width scale per page (D97): pick the scale on the first lines of each
page by the model's own confidence, read the rest of the page with it, and
re-read a line with every scale only when its confidence drops.

python src/tta_page.py benchmark/<dir>/tta_dump_validation.json data/processed/iam_validation_ids.json
"""

import collections
import json
import sys

import data as D


def main():
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    ids = json.load(open(sys.argv[2]))
    rows, scales = d["rows"], d["scales"]
    one = scales.index(1.0)
    refs = [r["ref"] for r in rows]
    n = len(scales)

    def conf(r, k):                       # log-likelihood per character of the reading
        return r["ll"][k] / max(1, len(r["pred"][k]))

    def best(r):
        return max(range(n), key=lambda k: conf(r, k))

    def show(name, pick, reads):
        s = D.scores([rows[i]["pred"][pick[i]] for i in range(len(rows))], refs)
        print(f"{name:44s} CER {s['cer']:.2f}  WER {s['wer']:.2f}  CER norm {s['cer_norm']:.2f}"
              f"  reads/line {reads:.2f}")

    pages = collections.defaultdict(list)
    for i, lid in enumerate(ids):
        pages[lid.rsplit("-", 1)[0] if lid else f"?{i}"].append((lid or "", i))
    for p in pages.values():
        p.sort()
    print(f"lines {len(rows)}  pages {len(pages)}  scales {scales}")
    for k, sc in enumerate(scales):
        show(f"fixed scale {sc}", [k] * len(rows), 1)
    show("per line: most confident scale", [best(r) for r in rows], n)
    import editdistance
    show("oracle (upper bound)", [min(range(n), key=lambda k: editdistance.eval(r["pred"][k], r["ref"]))
                                  for r in rows], n)
    for first in (1, 2, 3):
        for drop in (None, 0.15, 0.3):
            pick, reads = [0] * len(rows), 0
            for p in pages.values():
                head = [i for _, i in p[:first]]
                tot = [sum(conf(rows[i], k) for i in head) for k in range(n)]
                ks = max(range(n), key=lambda k: tot[k])
                ref_c = tot[ks] / len(head)
                for j, (_, i) in enumerate(p):
                    if j < first:
                        pick[i] = ks; reads += n      # the head lines are read with every scale
                    elif drop is not None and conf(rows[i], ks) < ref_c - drop:
                        pick[i] = best(rows[i]); reads += n
                    else:
                        pick[i] = ks; reads += 1
            show(f"page scale from first {first}" + (f", re-read if conf drops {drop}" if drop else ""),
                 pick, reads / len(rows))


if __name__ == "__main__":
    main()
