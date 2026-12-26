# Per-line predictions

One file per reported system and split. Each file is UTF-8 text with **one hypothesis per line, in the order of the dataset split** (the Teklia parquet files; the *n*-th line of a file is the output for the *n*-th line image of the split). An empty line is an empty hypothesis.

**The reference transcripts are not here.** The original files had two columns (`reference<TAB>hypothesis`); the reference column was removed because the IAM and RIMES transcripts are not ours to redistribute. Nothing can be scored from these files alone: to recompute a CER, a WER or an interval you need your own copy of the dataset (see the main README), then

```bash
python tools/join_refs.py --data iam --split test predictions/iam/test/pathline_d4.txt out/d4.tsv
```

writes the two-column file back (checked for every file here: identical to the original apart from line endings). `tools/paired_ci_norm.py` and `src/paired_ci.py` read those files.

Line counts: IAM test 2,915, IAM validation 976, RIMES test 778, RIMES validation 1,138. CER / WER below are the punctuation-normalised ("norm") rates in %, recomputed from these files with the references.

## IAM, test (Table 1, upper part; Table 4)

| File | Row | norm CER | norm WER |
|---|---|---|---|
| `iam/test/retsinas_fp32.txt` | Table 1: Retsinas et al., released weights, our scorer (also Table 4, baseline fp32) | 4.65 | 17.83 |
| `iam/test/pathline_d4.txt` | Table 1: PathLine small d4 (distilled, 2 teachers); Table 4, d4 fp32 pad 64 | 4.83 | 19.48 |
| `iam/test/pathline_d2.txt` | Table 1: PathLine small d2 (distilled, 2 teachers) | 5.00 | 20.06 |
| `iam/test/pathline_large_s0.txt` | Table 1: PathLine large, single teacher (seed 0); Table 4, large fp32 | 4.82 | 19.56 |
| `iam/test/pathline_large_kd3.txt` | Table 1: PathLine large, distilled from 3 teachers | 4.57 | 18.97 |
| `iam/test/pathline_ens2.txt` | Table 1: PathLine ensemble, 2 teachers | 4.31 | 17.73 |
| `iam/test/pathline_ens4.txt` | Table 1: PathLine ensemble, 4 teachers | 4.19 | 17.19 |
| `iam/test/retsinas_int8.txt` | Table 4: Retsinas et al., INT8 | 4.69 | 17.96 |
| `iam/test/pathline_d4_onnx_int8_pad64.txt` | Table 4: PathLine small d4, INT8, pad 64 | 5.00 | 20.10 |
| `iam/test/pathline_d2_onnx_fp32_nopad.txt` | Table 4: PathLine small d2, fp32, no padding | 5.12 | 20.48 |
| `iam/test/pathline_d2_onnx_int8_nopad.txt` | Table 4: PathLine small d2, INT8, no padding | 5.39 | 21.64 |

## IAM, validation (Table 1, column "Val CER")

| File | Row | norm CER | norm WER |
|---|---|---|---|
| `iam/validation/retsinas_fp32.txt` | Retsinas et al., released weights, our scorer | 3.09 | 13.39 |
| `iam/validation/pathline_d4.txt` | PathLine small d4 (distilled, 2 teachers) | 3.15 | 14.21 |
| `iam/validation/pathline_ens2.txt` | PathLine ensemble, 2 teachers | 2.96 | 13.83 |
| `iam/validation/pathline_ens4.txt` | PathLine ensemble, 4 teachers | 2.81 | 13.14 |

## RIMES, test (Table 1, lower part)

| File | Row | norm CER | norm WER |
|---|---|---|---|
| `rimes/test/retsinas_fp32.txt` | Retsinas et al., trained by us (authors' code, our scorer) | 2.80 | 9.49 |
| `rimes/test/pathline_d4.txt` | PathLine small d4 (distilled, 2 teachers) | 2.95 | 10.58 |
| `rimes/test/pathline_d2.txt` | PathLine small d2 (distilled, 2 teachers) | 3.13 | 11.65 |
| `rimes/test/pathline_large_s0.txt` | PathLine large, single teacher | 2.95 | 10.85 |
| `rimes/test/pathline_ens2.txt` | PathLine ensemble, 2 teachers | 2.67 | 9.42 |

## RIMES, validation

| File | Row | norm CER | norm WER |
|---|---|---|---|
| `rimes/validation/retsinas_fp32.txt` | Retsinas et al., trained by us | 3.13 | 9.85 |

## Notes

- The RIMES baseline files are the outputs after the encoding correction described in the paper (the baseline's loader had read the ground truth in a single-byte code page), in the line order of the Teklia split.
- Rows of Table 1 without a file: the two "as published" rows (numbers taken from the authors' paper) and "small d4 (distilled, 4 teachers)", which is still training.
- Validation files of the other systems are not included; `src/evaluate.py --split validation` regenerates them from the released weights.
- The baseline rows are the outputs of the baseline's model under our scorer, given so that the paired intervals can be recomputed; the baseline's code and weights are not part of this repository.
