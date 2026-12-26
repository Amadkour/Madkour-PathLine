# Madkour-PathLine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25659644.svg)](https://doi.org/10.5281/zenodo.25659644)

Code, decision log, models and per-line predictions for the paper *Compact convolution-only handwriting recognition by summing over two-dimensional reading paths* (A. H. Madkour, submitted to Scientific Reports).

## The method

PathLine is a convolution-only recogniser of handwritten text lines. Instead of collapsing the image to one row of features, it keeps a two-dimensional feature map and predicts, in every cell, a character distribution and a move distribution (how far right, and up or down, the reading continues). Training sums the likelihood of the transcript over all monotonic reading paths through the map with a dynamic programme, and the path-marginal decoder does the same sum at reading time. It uses no recurrent layer, no attention, no language model and no lexicon; a small student (1.9 M parameters) is distilled from an ensemble of larger PathLine teachers and also runs in 8-bit integer arithmetic on a CPU.

## Contents

- `src/model.py`, `src/pathdp.py`, `src/decode.py`: the network, the path dynamic programme (loss) and the path-marginal decoder.
- `src/train.py`: training, including distillation from teachers (`--kd`); `src/synth.py`, `src/stackmix_bank.py`: the synthetic lines.
- `src/evaluate.py`: evaluation of one checkpoint.
- `src/ens_balanced.py`: the rescoring ensemble with balanced re-reading.
- `src/paired_ci.py`: paired block-bootstrap interval on raw CER / WER; `tools/paired_ci_norm.py`: the same on raw and punctuation-normalised rates, with two-sided P values (the intervals printed in the paper).
- `src/onnx_bench.py`, `src/onnx_rewrite.py`, `src/qat.py`, `src/calib_lowmem.py`: ONNX export, INT8 quantisation and CPU timing.
- `src/sota_*.py`, `src/onnx_retsinas*.py`, `src/probe_retsinas.py`: wrappers used to score the published baselines with our scorer. The baselines' own code and weights are not included; get them from their authors.
- `predictions/`: the hypothesis of every reported system for every line (see `predictions/README.md`), and `tools/join_refs.py` to put the references from your copy of the dataset next to them.
- `notes/decisions.md`: the dated decision log (rules written before results, every test-set look). Machine addresses and account names are replaced by placeholders. A few computer-administration and submission-logistics entries are omitted or shortened; no result, rule or test-set look was changed.
- `CITATION.cff`, `.zenodo.json`: how to cite, and the archive metadata.

## Data (not redistributed)

IAM and RIMES images and transcripts are not in this repository: we do not redistribute them.

- **IAM Handwriting Database**: Research Group on Computer Vision and Artificial Intelligence, University of Bern, <https://fki.tic.heia-fr.ch/databases/iam-handwriting-database> (non-commercial research, after registration). The line-level partition used in the paper is the one distributed by Teklia: <https://huggingface.co/datasets/Teklia/IAM-line> (validation 976 / test 2,915 lines).
- **RIMES 2011**, line level, distributed in the same way: <https://huggingface.co/datasets/Teklia/RIMES-2011-line> (validation 1,138 / test 778 lines).

The dataset cards state an MIT licence; the terms of the original databases also apply. Put the downloads here (the code looks for `<split>*.parquet` below these folders):

```
data/raw/iam_line/data/{train,validation,test}.parquet
data/raw/rimes_line/data/{train,validation,test}.parquet
```

For example:

```bash
pip install huggingface_hub
huggingface-cli download Teklia/IAM-line --repo-type dataset --local-dir data/raw/iam_line
huggingface-cli download Teklia/RIMES-2011-line --repo-type dataset --local-dir data/raw/rimes_line
```

The synthetic pretraining text comes from WikiText-103 and French Wikipedia and the fonts are openly licensed Google Fonts families; neither is included, `src/synth.py` generates the lines.

## Install

Python 3.12. The results in the paper were produced with PyTorch 2.4 and ONNX Runtime 1.32.

```bash
git clone https://github.com/Amadkour/Madkour-PathLine.git
cd Madkour-PathLine
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows set `PYTHONUTF8=1` before running any script (the RIMES text is not ASCII). Run every command from the repository root.

## Evaluate a released checkpoint

Download a weights file from the release page (table below) into `weights/` and check its md5. The protocol of every single model in the paper is one read with the path-marginal decoder and 64 blank pixels appended on the right:

```bash
# IAM test, small d4 model: expected norm CER 4.83, norm WER 19.48 (raw 4.96 / 16.90)
python src/evaluate.py --ckpt weights/2026-12-07_fin_mid_lite_d4_r8_150_kd.pt \
    --data iam --split test --decoder marginal --pad-right 64 --threads 4 \
    --out benchmark/d4_iam_test

# RIMES test, small d4 model: expected norm CER 2.95, norm WER 10.58
python src/evaluate.py --ckpt weights/2026-12-22_rimes_mid_lite_d4_r8_150_kd.pt \
    --data rimes --split test --decoder marginal --pad-right 64 --threads 4 \
    --out benchmark/d4_rimes_test
```

The first run builds a cache of the resized line images in `data/processed/`. The output folder gets `metrics_<split>.json` (`cer_norm` and `wer_norm` are the paper's norm rates) and `predictions_<split>.tsv` (`reference<TAB>hypothesis`, one line per image). Small differences in the last digit between machines are possible.

The two-teacher IAM ensemble (4.31) is two passes of `src/ens_balanced.py`, with the share of re-read lines chosen on validation (0.4):

```bash
E="--split test --share 0.4 --threads 4 --out benchmark/ens2_iam_test"
W="weights/2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0.pt weights/2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s1.pt"
python src/ens_balanced.py $E --part 0/1 $W                                             # pass 1: every model reads every line
python src/ens_balanced.py $E --merge $W                                                # picks the lines to read again
python src/ens_balanced.py $E --part 0/1 --pass1 benchmark/ens2_iam_test/redo.json $W   # pass 2: five width scales
python src/ens_balanced.py $E --merge $W                                                # final scores and predictions
```

This takes hours on a CPU (`--part i/n` splits a pass over n processes). The four-teacher ensemble is the same command with the four files; the RIMES ensemble was run with the environment variable `AHD_DATA=rimes`, `--share 0.3` and `--pad-right 64` (decision log, D175).

INT8 export and scoring of a checkpoint (the d4 INT8 row of Table 4; the calibration lines come from the training split):

```bash
python src/onnx_bench.py --ckpt weights/2026-12-07_fin_mid_lite_d4_r8_150_kd.pt \
    --out benchmark/d4_onnx --split test --lines 0 --engines fp32,int8 \
    --calib-method percentile --pad-right 64 --threads 4
```

## Recompute a paired bootstrap interval

The intervals in the paper are paired block bootstraps over the same lines (blocks of 8 consecutive lines, 10,000 resamples, seed 0). They can be recomputed from `predictions/` without running any model. The prediction files hold hypotheses only, so you need the references of your own copy of the dataset:

```bash
python tools/join_refs.py --data iam --split test predictions/iam/test/retsinas_fp32.txt out/retsinas.tsv
python tools/join_refs.py --data iam --split test predictions/iam/test/pathline_d4.txt   out/d4.tsv
python tools/paired_ci_norm.py out/retsinas.tsv out/d4.tsv
```

The `norm`, `block  8` line prints `B-A CER +0.180 [-0.051, +0.396] P 0.1240 | WER +1.66 [+1.01, +2.31]`: the d4 row of Table 1. `python src/paired_ci.py A.tsv B.tsv --block 8 --n 10000` gives the raw-rate interval alone. The same commands work on the `predictions_<split>.tsv` files written by `src/evaluate.py`.

## Released models

Weights are attached to the GitHub release (not stored in git). Test CER is the norm CER of Table 1 of the paper (IAM test 2,915 lines, RIMES test 778 lines), one read, path-marginal decoder, right padding 64.

| Model | Parameters | Test CER (%) | Weights file | md5 |
|---|---|---|---|---|
| **IAM** | | | | |
| PathLine small d4 (distilled, 2 teachers) | 1,931,168 | 4.83 | `2026-12-07_fin_mid_lite_d4_r8_150_kd.pt` | `8593017d8ec99c1bf2f36e8e751cd8e5` |
| PathLine small d2 (distilled, 2 teachers) | 1,576,280 | 5.00 | `2026-12-06_fin_mid_lite_d2_r8_150_kd.pt` | `2d612e6fe9c3618a27d112c24fc11c1e` |
| PathLine large, single teacher (seed 0, "s0") | 3,226,740 | 4.82 | `2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0.pt` | `0246f74cb7b7c955601fcd4659d1ac94` |
| PathLine large, distilled from 3 teachers ("kd3") | 3,226,740 | 4.57 | `2026-12-06_fin_large_hyb_syn_warp_150_reg3_kd3.pt` | `d6779100ad7de0f527f60e3fcfa0356a` |
| Teacher seed 1 ("s1"; ensemble member) | 3,226,740 | – | `2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s1.pt` | `22cee0680ed259fbe930e4ba6ad56204` |
| Teacher "dir975" (ensemble member) | 3,331,044 | – | `2026-12-18_fin_large_hybdir975_syn_ema_d_warp_150_reg3_s0.pt` | `5182b06498d12555916b717e46412474` |
| Teacher "dirin2" (ensemble member) | 3,387,300 | – | `2026-12-19_fin_large_hybdirin2_syn_ema_d_warp_150_reg3_s0.pt` | `6468bbdf69f72368b421f6f4b09403e6` |
| PathLine ensemble, 2 teachers | 6,453,480 | 4.31 | s0 + s1 | – |
| PathLine ensemble, 4 teachers | 13,171,824 | 4.19 | s0 + s1 + dir975 + dirin2 | – |
| **RIMES** | | | | |
| PathLine small d4 (distilled, 2 teachers) | 2,013,267 | 2.95 | `2026-12-22_rimes_mid_lite_d4_r8_150_kd.pt` | `e40cef88bdfbd39f52364f1bcbba1a77` |
| PathLine small d2 (distilled, 2 teachers) | 1,658,379 | 3.13 | `2026-12-17_rimes_mid_lite_d2_r8_150_kd_best.pt` | `a8b7ff467c99d99ba54adab74496b4ab` |
| PathLine large, single teacher (seed 0) | 3,336,199 | 2.95 | `2026-12-12_rimes_large_hyb_syn_warp_150_v2_s0.pt` | `15191527b459a812119ea59b2cfdcd6f` |
| Teacher seed 1, epoch 149 (ensemble member) | 3,336,199 | – | `rimes_large_hyb_syn_warp_150_v2_s1_ep149.pt` | `5091c6a50c4258085627181bd9d44506` |
| PathLine ensemble, 2 teachers | 6,672,398 | 2.67 | the two RIMES large files | – |

Exported ONNX files timed in Table 4 (IAM; CER of the file on the full test split, at the padding shown):

| File | Precision, padding | Test CER (%) | md5 |
|---|---|---|---|
| `d4_fp32.onnx` | fp32, pad 64 | 4.83 (PyTorch predictions; this file gives identical predictions on every validation line and was not run on test) | `227445861d7089e69914ab7dcc57139c` |
| `d4_int8.onnx` | INT8, pad 64 | 5.00 | `bbada4e51eabe31b2a2d2867c5108820` |
| `d2_fp32.onnx` | fp32, no padding | 5.12 | `bb35ea06d0417d84c715c2945e9529e9` |
| `d2_int8.onnx` | INT8, no padding | 5.39 | `e23ec52e0198d17d8c49d36bd54ffe76` |
| `s0_fp32.onnx` | fp32, pad 64 | 4.82 (PyTorch predictions; identical on every validation line, not run on test) | `398831a1a07c91529d465ad1b03b5007` |

The md5 values agree with those recorded in the decision log at evaluation time (the log shows the first eight characters) and in the timing run's file list.

## Not yet available

- The weights are attached to the GitHub release v1.0.0; the Zenodo archive of v1.0.0 holds the code, the decision log and the predictions.
- The small d4 and d2 students distilled from the four teachers (decision log, D209) are still training. Their row in Table 1 is empty; their weights and predictions will be added in a later release, and d4 is tested only if it is adopted on validation.
- Extra seeds of the small students (still training) are not part of this release.
- The baseline (Retsinas et al.): its code and weights belong to its authors and are not redistributed here. Only our scoring wrappers and its per-line outputs under our scorer are included.
- Validation predictions are included for the baseline, d4 and the two ensembles on IAM and for the baseline on RIMES; the others can be regenerated with the commands above.

## Citation

See `CITATION.cff` ("Cite this repository" on GitHub). DOI of all versions: <https://doi.org/10.5281/zenodo.25659644>. The paper reference will be added on publication.

## Licence

MIT, see `LICENSE`. The licence covers the code, the models and the prediction files; it does not cover IAM or RIMES.
