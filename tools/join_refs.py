"""Put the reference transcripts back next to a released prediction file.

The files under predictions/ hold one hypothesis per line, in the order of the
dataset split, and no ground truth (IAM and RIMES transcripts are not ours to
redistribute). This script reads the references from your own copy of the
dataset (data/raw/iam_line or data/raw/rimes_line, see the README) and writes
the two-column file `reference<TAB>hypothesis` that src/paired_ci.py and
tools/paired_ci_norm.py read.

python tools/join_refs.py --data iam --split test \
       predictions/iam/test/pathline_d4.txt out/pathline_d4.tsv

RIMES references are cleaned as in the paper (Unicode NFC, runs of white space
collapsed); IAM references are used as they are.
"""

import argparse
import glob
import os
import unicodedata

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = {"iam": "iam_line", "rimes": "rimes_line"}


def references(data, split):
    files = []
    for pat in (f"{split}-*.parquet", f"{split}*.parquet"):
        files = sorted(glob.glob(f"{ROOT}/data/raw/{RAW[data]}/**/{pat}", recursive=True))
        if files:
            break
    if not files:
        raise FileNotFoundError(f"no parquet for {data} {split} under data/raw/{RAW[data]}")
    refs = []
    for path in files:
        for text in pq.read_table(path, columns=["text"]).to_pydict()["text"]:
            if not text or not text.strip():
                continue
            if data == "rimes":
                text = " ".join(unicodedata.normalize("NFC", text).split())
                if not text:
                    continue
            refs.append(text)
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hyp")
    ap.add_argument("out")
    ap.add_argument("--data", required=True, choices=sorted(RAW))
    ap.add_argument("--split", required=True, choices=["test", "validation"])
    o = ap.parse_args()
    with open(o.hyp, encoding="utf-8", newline="") as f:
        hyps = f.read().split("\n")
    if hyps and hyps[-1] == "":
        hyps.pop()
    refs = references(o.data, o.split)
    assert len(refs) == len(hyps), f"{len(refs)} references, {len(hyps)} hypotheses: wrong dataset or split"
    os.makedirs(os.path.dirname(os.path.abspath(o.out)), exist_ok=True)
    with open(o.out, "w", encoding="utf-8", newline="\n") as f:
        for r, h in zip(refs, hyps):
            f.write(f"{r}\t{h}\n")
    print(f"{len(refs)} lines -> {o.out}")


if __name__ == "__main__":
    main()
