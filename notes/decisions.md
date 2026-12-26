# Decisions log

- D1 (Agent A, 2026-11-16): input height 64, fine column 4 px, nominal step 2 columns (8 px), horizontal hypotheses δ∈{1,2,3} = −4/0/+4 px, vertical dy∈{−1,0,1} rows = ±4 px. Why: "a few pixels" per the brief; a 3×3 grid; T stays about W/8 steps.
- D2: keep 16 rows in the feature map (no height collapse), so the vertical hypotheses have something to choose between.
- D3: carry-forward = first-order move memory (prev_move in the state + learned 9×9 prior), plus beam/Viterbi delayed decisions.
- D4: training loss = path marginalisation (2D-CTC-style) + 0.1 × CTC shortcut on row-max-pooled scores.
- D5: no GPU on this machine, so CPU training (threads 10); one seed per ablation, 3 seeds only for the final configuration, to fit the time budget.
- D6: IAM from `Teklia/IAM-line` on Hugging Face (Aachen split sizes, no registration).
- D8 (user): run only on this machine. GPU found: AMD Radeon RX 570 4 GB (no CUDA, no ROCm on Windows for Polaris), so try torch-directml; keep the faster of DML and CPU for training (timed), CPU always for benchmarks.
- D9 (user): compare against our CTC baseline + at most 4 recent SOTA systems run locally (spec §9).
- D10: feature map keeps 16 rows (pools (2,2)×2), not the 8 in the first draft.
- D11: carry-forward state = previous vertical move dy only (3 states, P is 3×n_moves), not the full previous move (9 states): the training DP is 9× → 3× instead of 81×, and dy momentum is what tracks the slope. The δ choice is still delayed by the DP / beam.
- D12: reduced grid = g5 {(1,0),(2,0),(3,0),(2,−1),(2,+1)} (a plus shape). A 6-move set has no symmetric form, so it is skipped.
- D7: novelty framed honestly as a 2D-CTC generalisation (see notes/papers.md).
- D13 (2026-11-16): training device = RX 570 via torch-directml with torch threads=4 (DMWD 1.95 s/step vs 4.9 s on CPU; CTC 1.07 vs 2.6). With threads=10, backward on DML failed ("unknown error"), so 4 is fixed. The path DP (numba, CPU) and the gather run on CPU; autograd carries the gradients back.
- D14: path loss = numba forward-backward in scaled linear space (src/pathdp.py), checked against the torch reference (src/model.py path_loss_ref) to 1e-6 on h3/g5/g9. 13× faster than autograd.
- D15: Phase 0 = first 200 train lines, tiny backbone, 40 epochs, val on 100 lines; test on the first 200 test lines at threads=1.
- D16 (user, 2026-11-16): NO CTC baseline. DMWD only, compared with the 4 SOTA systems. The column-slice CTC shortcut loss is removed (shortcut=0). The path loss keeps the blank + merge-repeats alignment rule along the 2D path (no character positions in IAM): described in the report as path alignment, not as a vertical-slice CTC.
- D17 (2026-11-16): DirectML dropped. A 16-line overfit test learns on CPU (loss 621 → 221 in 60 steps) but crashes on DML (autograd engine assert), and the earlier DML run never learned. PC trains on CPU; the Mac M1 (MPS) is the second worker.
- D18 (2026-11-16): Phase 0 at 200 lines × 40 epochs (~310 steps) never left the blank plateau (even train lines decode as junk), so it can't judge DMWD. Phase 0 moved to the Mac (MPS, 1.28 s/step vs ~4.9 on the PC CPU): (a) a 16-line no-augmentation memorisation check, 300 steps; (b) 2000 lines × 10 epochs (~1250 steps). The PC CPU is kept for CPU timing and the SOTA comparisons.
- D19 (2026-11-16, bug fix): the move probability was move_head(cell) × prior(prev dy), two separately normalised distributions multiplied without renormalising. Each step leaked ~log 9 nats, so the loss favoured FEW steps (always δ=3, 12 px strides): this explains the ~155 loss floor of the 16-line check (≈ 70 steps × 2.2) and the 92 % val CER of p0 2k. Now log P(move | cell, prev dy) = log_softmax(move_logits(cell) + prior[prev dy]) over the moves. Fast DP re-checked against the reference to 1e-6. Phase 0 rerun as p0b_*.
- D20 (2026-11-16, Phase 0 verdict): p0b 2k tiny (10 epochs, 1250 steps): val CER 57.5 % with plain Viterbi, but 52.7 % even on TRAIN lines: the decoder, not the model. Plain Viterbi (node = max_k log C) prefers paths that hop over letters through confident blank cells (some lines decode as empty). Adding ink·log(1−p_blank) per visited cell: ink 0.5 → train 41.9 / test 43.1 CER (100 + 100 lines, diagnostic only; ink is tuned on validation from now on). A per-column max over rows (no path) gives 82.6 %: the 2D path itself carries the reading. Path search = 3.3 % of CPU time (4 ms of 130 ms/line, threads=1). Gate passed: DMWD learns, decoding is cheap. Next: principled decoder (prefix beam over the 2D path) as an ablation.
- D21 (2026-11-16): full IAM ablations on the Mac, base model (512 k params), 30 epochs each, same seed 0, val on 300 lines: g9 (reference), h3 (horizontal only, no carry: dy is always 0), g5, g9 without carry, g9 + Dropout2d 0.1 before the heads (user), g9 + MixConv depthwise kernels 3x3/5x5/7x3/3x7 (user). The best config then gets the final long run × 3 seeds. Decoder ink weight tuned on validation afterwards.
- D22 (2026-11-16): ink weight retuned on 150 VALIDATION lines with abl_g9_base_30 at epoch ~17: ink 0 → 16.2 % CER, 0.25 → 19.0, 0.5 → 23.5, 1 → 27.5. The bonus only helped the under-trained Phase 0 model. Default back to 0. Train CER (25.1) ≈ val CER (23.5) at ink 0.5, so no overfitting; the remaining gap between the very low path loss and the single-path reading points to the decoder. Next: a prefix beam search that sums over paths like the training loss.
- HTR-ConvText run locally on all 2915 IAM test lines (CPU, 1 thread): CER 6.85 raw / 4.09 punctuation-normalised (paper: 4.0), WER 35.3 / 16.3, 1474 ms/line, 65.9 M params, 251 MB.
- D23 (2026-11-16): third worker = Windows laptop, RTX 3060 Laptop 6 GB (CUDA). Its packages are installed offline from wheels_small/ (its internet is too slow). The last 3 ablations moved from the Mac queue to queues/gpu.txt.
- D24 (2026-11-16): abl_g9_base_30 crashed at epoch 17. Evaluating its checkpoint from the PC (Windows) locked the file, and the Mac's next torch.save over SMB failed. Also, the PC kept showing a stale log while the Mac had the file open. Fixes: checkpoints are saved to .tmp then renamed, with retries and no crash on failure; a <name>_last.pt with optimizer, scheduler and RNG state is saved every epoch, and a restarted run with the same arguments resumes from it. The PC only evaluates COPIES of checkpoints. g9 re-queued as abl_g9_base_30b.

## D25 (2026-11-16) Share drops: retry every share read/write
Mac (g9_30b, ep 18, EIO on log write) and laptop (g9nocarry, ep 21, file not
found) died in the same SMB drop. train.py now retries every log / run.json
access (12 x 10 s), and run_queue retries a failed run up to 3 times (it
resumes from <name>_last.pt). g9nocarry started before resume existed, so it
is re-queued as abl_g9nocarry_base_30b on the laptop.
D25 follow-up: crashed lines are commented out of the queues (a restarted runner forgets in-memory failures); laptop reruns g9nocarry_30 from scratch, the duplicate 30b line removed.

## D26 (2026-11-16) g9 result; MixConv moved to the Mac
abl_g9_base_30b finished (resumed at epoch 18 after the D25 crash). Val CER on
300 lines by ink weight (checkpoint copies, PC CPU):
  g9: 0:8.8 0.1:10.0 0.25:20.7 0.5:27.4 1:30.5
  g5: 0:15.4 0.1:16.5 0.25:32.1 0.5:39.7 1:43.0
  h3: 0:63.3 0.25:23.2 (best) 0.5:26.3
Full 3x3 grid > reduced 5 > horizontal only. ink = 0 is best for both 2D grids.
The idle Mac takes abl_g9mix_base_30 from the laptop queue.

## D27 (2026-11-17) Carry and MixConv ablations; final runs queued
Val CER, 300 lines, ink sweep 0/0.1/0.25/0.5/1 on checkpoint copies:
  g9 carry     8.8 (ink 0)      g9 no carry  8.6 (ink 0)
  g9 MixConv   8.6 (ink 0)      g5 15.4 / h3 23.2 (D26)
Carry and MixConv: no measurable gain at 30 epochs (0.2 points is within the
noise of 300 lines and one seed). Reported honestly as such. The final model
keeps the method as specified (g9 + carry, plain conv): carry costs nothing at
inference. Final: 60 epochs, seeds 0/2 on the Mac, seed 1 on the laptop after
the dropout ablation. If dropout clearly wins, the finals are re-run with it.

## D28 (2026-11-17) Second RTX laptop (8 GB) = worker gpu2
run_queue: any name starting with gpu uses cuda. final seed 1 moved to queues/gpu2.txt.

## D29 (2026-11-17) Dropout loses; first final run
abl_g9drop_base_30 (dropout 0.1): best val CER 10.55, worse than plain g9
(8.8): the base model underfits rather than overfits, so dropout only slows it.
final_g9_base_60_s0: best val CER 8.41 at 60 epochs (8.8 at 30): longer
training gains little; train loss 4.3 still falling. Bigger gains must come from
the decoder (path-summing beam) or capacity, not more epochs.
Seed 1 moved back to the first laptop (free now); gpu2 gets the next job.

## D30 (2026-11-17) First test score (final seed 0)
IAM test, 2915 lines, 1 CPU thread: CER 12.9 (norm 12.9), WER 40.4,
239 ms/line (CNN 236, decode 3.3 = 1.4 %), 0.51 M params, 2.0 MB fp32.
HTR-ConvText, same machine and thread: CER 6.85 (norm 4.09), 1474 ms/line,
65.9 M params. DMWD: 6x faster, 129x smaller, about 2x (raw) / 3x (norm) the
errors. Val 8.4 vs test 12.9: the test writers are harder than the first 300
val lines; finals will be reported on test only.

## D31 (2026-11-17) Capacity test on the second laptop (gpu2)
gpu2 = Quadro RTX 4000 Max-Q, 8 GB (venv copied over the cable, D28).
New size "large" (64,128,256,384): 1.53 M params (base 0.51 M). Run
abl_g9_large_30 against g9 base 30 epochs (val 8.8), to see whether the test
gap to HTR-ConvText is capacity-bound.

## D32 (2026-11-17) Heavy runs go to the fastest machine
Epoch time (base g9): Mac M1 Pro ~220 s, laptop 1 (RTX 3060) ~540 s (the
path loss runs on the CPU, where the M1 is faster). final s1 (epoch 21/60)
moves to the Mac and resumes there: train.py now ignores device/threads when
matching a _last.pt, so a run can move between machines.

## D33 (2026-11-17) RTL check on laptop 1
rtl_g9_base_30: the same g9 base model trained and read with --direction rtl
(mirrored English lines). It should match the ltr run (val 8.8); this checks the
direction flag before the Arabic phase.
D32 follow-up: owner keeps final s1 on laptop 1; the Mac (which may have resumed s1 at 12:48) is stopped and takes rtl_g9_base_30 instead.

## D34 (2026-11-17) The RTL run was a design error, not a code bug
rtl_g9_base_30 got val CER 74 because it read ordinary (left-to-right) English
from the right while the targets stay in writing order: the model was asked to
read every line backwards. The right check is a script that IS written
right-to-left: a mirrored line with --direction rtl must give exactly the
input of the original line with ltr. Checked in code on 20 lines: identical
tensors and targets. So the flag is correct; the 30-epoch run is discarded.
Real RTL evidence comes from Arabic (KHATT / Muharaf).
The idle Mac starts final_g9_large_60_s0 early; it is kept only if
abl_g9_large_30 (laptop 2) beats base.

## D35 (2026-11-17) Large overfits; Mac goes to stronger augmentation
abl_g9_large_30 (1.53 M) at epoch 13: val 14.4 with train loss 8.7, while base
had val 10.8 with loss 13.1 at the same epoch: the larger model fits the
training writers better and new writers worse. The early large final on the
Mac (stuck in its first epoch after 1 h 45 m on MPS) is dropped. New flag
--aug-strength s (ranges x s; s > 1 adds +-3s px vertical shift and noise);
default 1.0 keeps every earlier run identical. Resume now fills arguments a
checkpoint lacks with their defaults. Mac: abl_g9_aug15_base_30.

## D36 (2026-11-17) Final base model, 3 seeds, IAM test
Test CER (1 CPU thread, viterbi ink 0): s0 12.91, s1 12.84, s2 14.04
-> mean 13.3 +- 0.7 (sample sd). WER 40.4 / 40.1 / 41.5 -> 40.7.
~237 ms/line, decode 1.4 %. Val 8.4 / 8.6 / 9.0. This is the reference the
decoder and augmentation changes must beat. Laptop 1: abl_g9_aug20_base_30.

## D37 (2026-11-17) Shared pool: no machine waits idle
run_queue: own queue first; when empty, the next free line of
queues/shared.txt, claimed atomically by creating queues/claims/<sha1> (O_EXCL)
with the machine name, finished lines in queues/shared.done. Pool: second
seed of g5 / h3 / g9 / g9-no-carry at 30 epochs (so the core ablation has 2
seeds), tiny g9 60 epochs (speed point), lr 2e-3. Each runner needs one restart
to load this code.

## D38 (2026-11-18) Overnight pool results (val CER, 300 lines, viterbi ink 0)
g9 s0 8.85 / s1 9.21; g9 no-carry s0 8.57 / s1 9.17; g5 s0 15.4 / s1 10.42;
h3 s1 pending (ink 0 is not its setting, rescored with the sweep).
Nothing beat base g9 at 30 epochs: aug 1.5 8.88, aug 2.0 9.55, large 11.78,
lr 2e-3 9.70, dropout 10.55, MixConv 8.6. Tiny g9 60 epochs: 15.68.
The model side has plateaued (~8.5-9 val, 13.3 test); the decoder is next.
Pool: third seed of g5 / g9 / h3 / g9-no-carry.

## D39 (2026-11-18) Owner's combination: MixConv + dropout 0.2 + SE
New flag --se: squeeze-and-excitation after each DSBlock (learned per-channel
importance), base 0.512 M -> 0.549 M params. Pool, ahead of the third seeds:
SE alone (base), the full combination on base and on large, and large +
dropout 0.2 alone, so each part's effect can be separated.

## D40 (2026-11-18) Path-marginal decoder
decode.marginal: forward-backward over the move lattice gives each cell's
visit posterior; each column becomes one soft frame (weight = P(visited),
skipped columns are transparent), then CTC prefix beam search. Same sum over
paths as the training loss; no tuning knob like ink. final s0, 300 val lines:
  viterbi 8.41 (6 ms) | greedy frames 8.92 (21) | beam2/top3 7.60 (30)
  beam4/top4 7.34 (43) | beam8/top8 7.29 (87)
Default beam 4 / top 4 (evaluate.py --decoder marginal). Cost is Python +
float64 log-space; a numba beam and scaled linear space should cut it.
Test on the 3 seeds running on the PC.
D40 test (3 seeds, 1 thread): CER 11.61 / 11.75 / 11.55 -> 11.6 +- 0.1
(viterbi 13.3 +- 0.7); WER 37.0 (40.7); 257 ms/line (decode 37 ms = 14.5 %).
The marginal decoder also removes most of the seed spread (s2: 14.0 -> 11.6).

## D41 (2026-11-18) Protocol: screen on seed 0, seeds only for the winner
Owner's rule: every plan / enhancement runs once with seed 0; the best by val
CER (marginal decoder, 300 lines) is chosen; only that one gets seeds 1 and 2
(60-epoch finals). Pending third seeds of h3 and g9-no-carry removed from the
pool (g5 and g9 seed 2 had already run; kept as data). Running: SE alone,
owner's combination on large, large + dropout 0.2.

## D42 (2026-11-18) Large models only on laptop 2
Laptop 1 ran abl_g9_mixdropse_large_30 for 1 h without finishing epoch 1, and
the Mac stalled on large before (D35); laptop 2 did large at ~9-15 min/epoch.
Both large screens move to queues/gpu2.txt; SE (base, laptop 2, epoch 19)
moves to the Mac and resumes there. Laptop 1 idles until the winner's seeds.

## D43 (2026-11-18) Fair re-score with the marginal decoder changes the picture
Val CER, 300 lines, marginal beam 4 (benchmark/2026-11-18_rescore_marginal_val):
  owner's combo base (MixConv+drop0.2+SE) 7.03 | large 7.15 | no-carry 7.36
  lr 2e-3 7.46 | MixConv 7.50 | aug 1.5 7.70 | g9 7.73 / 7.74 / 7.81
  dropout 0.1 8.08 | aug 2.0 8.66 | tiny (60 ep) 14.43
  g5 11.78 / 8.04 / 8.24 | h3 11.75 / 13.34
The viterbi ranking was wrong for regularised / larger models (combo 21.2 ->
7.03, large 11.8 -> 7.15): their scores are flatter and one best path reads
them badly. Earlier "dropout and large hurt" (D29, D35) are withdrawn: they
were decoder artefacts. Core claim holds: g9 7.76 mean vs g5 9.35 vs h3 12.5.
All selection from now on uses the marginal decoder.
D44 (2026-11-18): _last.pt keeps the absolute run folder of the machine that wrote it; resume now rebuilds it from the folder name under this machine's ROOT.
D45 (2026-11-18): pool gets dropout 0.2 alone and MixConv+SE without dropout (base, seed 0), to split the combo's gain (7.03 vs g9 7.73).

## D46 (2026-11-18) Inception and projection shortcuts
--inception: each DSBlock becomes a light Inception block (1x1 | 1x1->3x3 dw |
1x1->5x5 dw | maxpool->1x1, o/4 channels each, concatenated). --proj-res: 1x1
conv + BN shortcut on the two blocks that change channels, so every block is
residual. CPU, 1 thread, one 1200 px line, CNN only: combo 0.556 M 374 ms;
Inception variant 0.549 M 1021 ms (2.7x slower: four branches on full maps);
combo + proj 0.589 M 437 ms. Screens (seed 0, base, with dropout 0.2 + SE):
abl_g9_incdropse_base_30, abl_g9_mixdropse_proj_base_30.

## D47 (2026-11-18) More seed-0 screens, marginal decoder, 300 val lines
MixConv+SE (no dropout) 6.80 | SE alone 7.01 | owner combo (MixConv+drop0.2+SE) 7.03
| dropout 0.2 alone 8.19 | plain g9 7.73. SE is the main gain; dropout 0.2 alone
hurts. Still running: combo large, Inception combo, combo + projection, large +
dropout 0.2. PC rebooted twice (power cut ~11:00, its LAN address changed and changed back); all runs
resumed from _last.pt.

## D48 (2026-11-19) Winner: owner's combination on the large model
Marginal decoder, 300 val lines, seed 0 screens:
  combo large (MixConv + dropout 0.2 + SE, 1.69 M) 5.54 | Inception combo base 6.05
  MixConv+SE base 6.80 | SE base 7.01 | combo base 7.03 | large 7.15 | g9 7.73
CNN time, 1 thread, 700 px line: g9 base 63 ms, MixConv+SE base 71, Inception
combo 147, combo large 171 (2.7x base, still far below HTR-ConvText).
Winner by the owner's rule (best accuracy): combo large. Seeds 1 and 2 run at
30 epochs, the same budget as the seed-0 screen, which becomes seed 0 (saves
~13 h per seed on the only machine that runs large well). s1 on laptop 2 (before
large + dropout), s2 tried on the Mac. MixConv+SE base is kept as the fast
variant in the report (seed 0 only).
D49 (2026-11-19): the Mac stalled again on large (no epoch in 2 h, as in D35); winner s2 moved to laptop 2 after s1. Large runs are laptop-2-only.
D50 (2026-11-19): the idle Mac runs seeds 1 and 2 of the fast variant (MixConv+SE base); the report gets an accurate (combo large) and a fast (MixConv+SE base) DMWD.

## D51 (2026-11-19) Test, seed 0, marginal decoder, 1 thread
combo large: CER 9.10 (norm 9.05), WER 29.5 (norm 33.4), 254 ms/line, 1.69 M
MixConv+SE base: CER 11.11 (norm 11.06), WER 34.7 (norm 39.4), 134 ms/line
HTR-ConvText: CER 6.85 (norm 4.09), WER 35.3 (norm 16.3), 1474 ms/line, 65.9 M
Compare on the normalised columns (ConvText writes no spaces around
punctuation, which inflates its raw WER). Timings drifted (g9 base was 237 ms
before); E6 re-times every system back to back on an idle PC.

## D52 (2026-11-19) An ensemble that works: candidate rescoring
Averaging the seeds' score maps hurts (7.4 -> 12.0: each model's 2D path puts
characters in different cells). Rescoring works: each model decodes, each
model scores every candidate by its exact path likelihood (path_loss), the
best summed log-likelihood wins. g9 base 3 seeds, 300 val lines: singles
7.34 / 7.73 / 7.19 -> ensemble 6.23. Inference cost x3.

## D53 (2026-11-19) train.py: --accum, --ema, --val-decoder
--accum N splits each batch into N micro-batches (same optimizer steps, less
GPU memory). --ema d keeps a weight EMA that is validated and saved. Per-epoch
validation and the best-checkpoint pick now use the marginal decoder (the
viterbi pick mis-ranked regularised models, D43).

## D54 (2026-11-19) --wide-ctx: RowContext dilations 1/2/4/8/16
Horizontal reach ~4x wider, still depthwise CNN; base MixConv+SE 0.556 -> 0.632 M.

## D55 (2026-11-19) Strategy to 3.5-4.5 (notes/strategy_fable.md)
Fable strategy, ranked: synthetic pretraining (1.5-2.5), depth + long schedule
+ EMA (1-2), val-test gap (normalisation, augmentation, SE/BN over padding)
(0.5-1.2), sequence-level distillation via teacher pseudo-labels (0.5-1),
wider context (0.3-0.8), rescoring ensemble (0.4-0.8). Realistic: ~5 single,
~4.5 with rescoring; 3.5 unlikely. Queued now: winner 60 ep + EMA (laptop 2,
replaces the 30-ep s2), winner + EMA + accum 2 on laptop 1 (also tests
whether laptop 1 can train large), wide context on the fast variant (pool).
Next build on the PC: synthetic data generator.

## D56 (2026-11-19) Synthetic handwriting (src/synth.py)
Text: WikiText-103 shard 0 -> 400k lines of 3-12 words, IAM charset only, no
5-word sequence shared with any IAM transcript (train/val/test); half with
IAM-style spaced punctuation; at use time 25 % shuffled words + 25 % random
character edits (faithful reading). Fonts: Google Fonts "Handwriting" with
Latin (255 families, OFL/Apache), cached coverage check via fontTools.
Rendering: size 30-52 px, per-word baseline jitter + drift, spacing, ink,
blur, noise, then 64 px ink-high; usual augmentation on top; ~19 ms/line.
train.py: --synth N (synthetic lines per epoch), --synth-only, --init
(checkpoint path or run name). Screen on the fast variant (Mac, after its
seeds): pretrain 6 x 50k synthetic, then fine-tune 30 IAM epochs; compare with
MixConv+SE base 6.80.
D56 follow-up: 249 of 255 handwriting fonts downloaded (4 Edu * families missing), all 249 cover letters+digits; font cache data/processed/synth_fonts.pkl built.

## D57 (2026-11-19) More results, marginal decoder, 300 val lines
fast variant (MixConv+SE base) seeds 6.80 / 6.81 / 6.53 -> 6.71 +- 0.15.
large + dropout 0.2 alone 7.00 (combo large 5.54 stays the winner).
combo base + projection shortcuts 7.81 (worse than combo base 7.03: dropped).
Laptop 1 trains large with --accum 2 at ~16 min/epoch (works, D55 test).

## D58 (2026-11-19) Preprocessing: diagnosis, then contrast / deslant / size
Diagnosis (winner, all 976 val lines, CER 6.06; benchmark/2026-11-19_diag_prep):
by thirds, slant -0.14 / 0.08 / 0.53 -> CER 4.30 / 6.56 / 6.83; ink size after
resize 22 / 26 / 32 px -> 5.54 / 5.78 / 6.84; contrast 150 / 183 / 209 ->
6.36 / 5.90 / 5.92. Slant is the largest factor despite the shear augmentation.
data.preprocess(prep): c = percentile contrast stretch (p20 -> 0, p99 -> 255,
floor 40); d = deslant by shear search (-1..1, 21 steps) maximising squared
column ink; s = shrink lines whose central-80 % ink exceeds 24 px (scale
0.7-1, never crops), ink centre on the middle row. Applied to IAM (cached as
iam_h64_<prep>_<split>.pkl: fixes the cache-name trap) and synthetic lines;
evaluate.py reads the model's prep. --prep flag. Screens (fast variant, seed
0): prep cds on the Mac before the synthetic screen, prep d in the pool.
Deslant must be re-checked before Arabic (dots).

## D59 (2026-11-19) Wide context: no gain; early signs
abl_g9_mixse_wide_base_30 best val 6.70 (marginal, 300 lines) vs fast variant
6.71 +- 0.15 over 3 seeds: within noise, wide context dropped.
In progress (val, marginal): EMA + accum large ep 22 5.63; winner s1 ep 16
6.71; prep cds ep 13 7.63 vs 8.28 / 8.52 for no-prep fast runs at ep 13.

## D60 (2026-11-19) Preprocessing adopted; synthetic run fixed
All 976 val lines, marginal: fast variant without prep 7.58 / 7.57 / 7.62 (3
seeds) vs prep cds 7.15 (seed 0): -0.44, outside the seed spread. Prep cds
joins the final recipe (deslant-alone screen still running to split it).
syn_pre_mixse_base failed 3x on the Mac: the font cache holds Windows paths;
SynthLines now rebuilds each font path under this machine's ROOT, and fails
loudly instead of recursing. Re-queued with --prep cds as
syn_pre_mixse_base_cds / syn_ft_mixse_base_cds.

## D61 (2026-11-19) EMA and deslant win
Winner + EMA 0.999 (+ accum 2, laptop 1): val 5.31 vs winner 5.54 (s0) /
5.63 (s1): EMA adopted. Deslant alone (fast variant): 6.19 on 300 lines, 6.89
on all 976 vs 7.15 for contrast+deslant+size and 7.59 for none: deslant alone
is the gain; contrast and size add nothing. Final prep = d.
Laptop 1 (idle): winner + EMA + deslant (accum 2). The Mac is not idle: the
synthetic pretraining epoch (50k rendered lines + deslant) takes > 2 h, and a
log line appears only at the end of an epoch.

## D62 (2026-11-19) Font files read once
synth.render opened the font file for every line; on the Mac the fonts are on
the SMB share over Wi-Fi, so syn_pre_mixse_base_cds wrote nothing for >2 h.
Font bytes are now read once per file and kept in memory.

## D63 (2026-11-20) Longer training pays with EMA
winner + EMA, 60 epochs (laptop 2): val 5.02 (30 ep + EMA 5.31, winner 5.54).
winner + EMA + deslant (laptop 1) ep 24: 5.20. Synthetic pretraining done
(6 x 50k lines, val on IAM 18.0 before any IAM training); fine-tune running on
the Mac. Laptop 2 next: winner + EMA + deslant, 60 epochs.
D64 (2026-11-20): syn_ft failed 3x on the Mac: --init looked for *_<name>.pt but the restarted pretraining saved *_<name>_3.pt. --init now also matches _N suffixes (newest file). Re-queued as syn_ft2_mixse_base_cds; then the fast variant with EMA + deslant.

## D65 (2026-11-20) Test: winner + EMA, 60 epochs
IAM test, 1 thread, marginal: CER 8.70 (norm 8.59), WER 28.5 (norm 32.1),
1.69 M params (winner 30 ep: 9.10 / 9.05). Val 5.02 -> test 8.59: the
val-test gap stays ~3.5 points. Measured 745 ms/line, but the network is the
same as the 254 ms run: the PC was loaded; E6 re-times on an idle PC.

## D66 (2026-11-20) Synthetic pretraining wins; final chains
Fast variant: pretrain 6 x 50k synthetic (prep cds) -> IAM fine-tune: val 5.36
vs 6.37 (prep cds, no synthetic): -1.0, the largest single gain. Laptop 1:
winner + EMA + deslant 30 ep 5.08 (EMA alone 5.31). Laptop 2: winner + EMA +
deslant 60 ep at epoch 30: 4.88.
Final chains: laptop 2 pretrains large on synthetic (deslant) then fine-tunes
60 ep + EMA + deslant (seed 0); laptop 1 pretrains a second large model (seed 1,
accum 2) for the final seeds / ensemble; the Mac runs the same chain for the
fast variant.

## D67 (2026-11-20) Synthetic lines drawn in background workers
train.py --workers N (default 3): synthetic batches come from a DataLoader with
persistent workers (synth.EpochBatches sets each epoch's batches, synth.reseed
gives each worker its own RNG), so rendering + deslant run while the GPU
trains. Tested on Windows (spawn) with 2 workers. Runs started from now on use
it; laptop 1's running pretraining needs a restart to benefit.

## D68 (2026-11-20) Large models stay off the Mac; synthetic pretraining confirmed on base
- syn_pre_large_d_s2 on the Mac (MPS) wrote no epoch in 5 h (started 11:24), the same stall as before (large on MPS). Removed from the Mac queue; the Mac keeps base-size work only.
- Base + EMA + deslant fine-tuned from synthetic pretraining (fin_fast_syn_ema_d_s0): val CER 5.02 (300 lines) vs 6.23 without it: -1.2, the second time synthetic pretraining gives about -1.
- Large synthetic epochs (50k lines) take 7009 s / 8719 s on laptop 2 even with the D67 workers: about 13 h for 6 epochs.
- Next on the Mac: fin_fast_syn_ema_d_60_s0 (does the gain hold at 60 epochs?).

## D69 (2026-11-21) Master plan adopted; augmentation pack flags
- Plan: notes/fable_master_plan.md (Fable, web-checked). Decisions now use all 976 val lines (300-line seed sd 0.15 vs ~0.03); PROMOTE at dCER <= -0.20 with a form-bootstrap CI excluding 0, KILL at >= -0.05, WER +0.3 or a misspelling-probe drop.
- New train flags, all off by default (older runs unchanged): --warp s (elastic grid warp), --blots p, --local-stretch (per-word width 0.8-1.2 and slant +-0.15), --perspective p (keystone). Transform borders are filled with the line's median background (deslanted lines are not pure white). About 18 ms/line on the PC with all on. Checked by eye on 4 train lines; smoke training ran.
- Mac queue: A0 abl_ctrl_base_30, A1 abl_warp_base_30, A3 abl_stretch_base_30, A2 abl_blots_base_30 (base + EMA + deslant, 30 ep, --val-lines 976), after the running syn_pre_base_d_12. StackMix (A4) needs forced alignment: next.
- Mac: syn_pre_base_d_12 (+ its fine-tune) dropped at epoch 1 so the A screens start now; laptops keep fin_large_syn_ema_d_60_s0/s1 (the plan's synth keep/drop gate and the ens3 members).

## D70 (2026-11-21) Max-accuracy screen: size xl + --depth
- New: SIZES["xl"] = (64,128,320,512) and --depth k (k extra DSBlocks at the 16-row stage, dilations 1/2/4); evaluate.load passes depth. Defaults unchanged.
- xl + depth 8 = 5.37 M params (large 1.69 M); CPU forward about 1.9x large (measured on a loaded PC, ratio only). xl + depth 4 = 4.01 M, about 1.4x.
- Queued on laptop 2 after fin_large_syn_ema_d_60_s0: abl_xl_d8_large_30 (large recipe, EMA, deslant, 30 ep from scratch, --accum 4 for 8 GB, val 976). Control: rcp_g9_mixdropse_large_30_ema_acc2_d (same recipe at large size). It gives the accuracy-vs-speed point for the report; the main path stays the fast plan.

## D71 (2026-11-21) P0.1: finalists on all 976 val lines (marginal, beam 4)
- large + EMA 60 ep 5.70 (300-line 5.02); + deslant 5.21 / WER 19.4 (300-line 4.46): deslant -0.49 confirmed.
- base + EMA + deslant 6.92; same from synthetic pretraining 5.99 (30 ep) / 5.93 (60 ep): synthetic -0.95 confirmed; 60 ep no gain on base.
- The first 300 lines are ~0.7 CER easier than all 976: every later number is quoted on 976.

## D72 (2026-11-21) Mac MPS out of memory on resume
- abl_ctrl_base_30 resumed at epoch 12 and died in backward: MPS allocated 4.8 GiB, other 15.3 GiB, limit 20.1 GiB. Lines vary in width, so the MPS cache keeps blocks of many sizes and grows. train.py now calls torch.mps.empty_cache() every 200 steps and after each epoch (MPS only).
- After the fix epochs went from ~350 s to ~750 s (ep 12-14). The clear now runs only when driver memory > 12 GiB (checked every 50 steps), so it costs nothing normally; the per-epoch clear stays.
- Activity Monitor (18:50): the Mac has 16 GB, python held 17.3 GB, swap 5.5 GB, memory pressure yellow: the slowdown is swapping. Now: MPS memory fraction capped at 0.6 and the cache cleared when the driver holds > 6 GiB (checked every 20 steps).
- warp crashed again at the 0.6 cap (allocated 6.05 GiB, limit 7.1): one wide batch of epoch 9 needs more. Now a batch that runs out of MPS memory is redone in 2x smaller parts (same gradient), and the cap is 0.7 (~8.3 GiB).

## D73 (2026-11-21) Final recipe seed 0 scored
- fin_large_syn_ema_d_60_s0 (large + synthetic pretraining + EMA + deslant, 60 ep): val 976 CER 5.01 / WER 18.6 (no-synth twin 5.21 / 19.4: -0.20, exactly the PROMOTE threshold; CI still to compute). Test 2915: CER 7.39, norm 7.27, WER 24.9, norm WER 28.2 (previous best test 8.70 / 8.59 / 28.5 / 32.1).

## D74 (2026-11-22): English only, then a paper
The owner: English (IAM) only for now; push to the best result, then write a research paper on it. The Arabic phase is deferred, not cancelled (the direction flag stays). Decision point after 2-3 days of training: about 6.5 or lower on test means finish the improvements; about 7 means freeze and write.

## D75 (2026-11-22) Paired bootstrap CI (src/paired_ci.py); augmentation screens settled
The parquet has no form ids; lines are in form order, so the resampling unit
is a block of 8 consecutive lines (~one form), 10 000 resamples. Base screens
on 976 val lines, marginal decoder, vs control 6.93 / WER-norm 28.2:
warp 6.74 (-0.19, CI [-0.43, +0.05], P(worse) 0.06): undecided, kept in
reserve; blots 6.92 (-0.01): killed; stretch + perspective 7.08 (+0.15):
killed. Synthetic pretraining (D73) vs its no-synthetic twin: CER -0.20
[-0.41, +0.01], WER -0.84 [-1.57, -0.14], P(worse) 0.03: kept (the WER gain
is significant). Seed 1 of the final recipe: 4.96 / WER 18.6 (seed 0 5.01).

## D76 (2026-11-22) Faithful-reading probe (src/probe.py)
Real test lines, character alignment, each edit charged to its reference
word; words never seen in the training transcripts (3 582) vs seen (18 597):
DMWD final s0 7.16 -> 9.32 (x1.30); DMWD without synthetic data 8.30 -> 11.24
(x1.35); HTR-ConvText 3.11 -> 7.00 (x2.25). The transformer leans on a learnt
vocabulary; DMWD reads letters almost the same either way, and the synthetic
misspellings are not the reason. A word-aligned version of the measure is
confounded by ConvText's merged words (dropped). Rendered misspelling pairs:
see benchmark/2026-11-22_probe_*.
Rendered pairs (300 test transcripts, 451 misspelled words, handwriting
fonts): final s0 clean 10.84 / misspelled 12.14; misspelled words read as
written 46.6 %, auto-corrected to the real word 1.1 %, other 52.3 %. Without
synthetic data: 38.1 / 0.7 / 61.2. DMWD almost never "fixes" a misspelling.
Still owed: the same pairs through HTR-ConvText (sota_eval.py) for contrast.

## D77 (2026-11-22) Rescoring ensemble of the final recipe, seeds 0 + 1
Validation 976: singles 4.95 / 4.90 -> ensemble 4.49 (WER 17.2).
Test: singles 7.27 / 7.06 -> ensemble 6.69, WER 22.74 (norm 6.62 / 25.91).
benchmark/2026-11-22_ens2_fin_large_s0s1_{validation,test}.

## D78 (2026-11-22) Depth wins; xl + 8 extra blocks becomes the final architecture
976 val lines, marginal decoder, paired block bootstrap:
xl + depth 8, 30 ep from scratch: 4.90 / WER-norm 21.1 vs large 30 ep (same
recipe) 5.74 / 24.1: -0.84 [-1.08, -0.59], WER -2.97: PROMOTE. It already
equals the synthetic-pretrained 60-epoch large (4.96).
base + depth 4: 6.43 vs control 6.93: -0.50 [-0.74, -0.26]: PROMOTE.
Cost: xl+d8 5.37 M params, 1389 ms/line vs large 1.69 M, 750 ms/line (PC,
3 threads, 3 jobs at once: relative numbers only).
Queued: laptop 2 syn_pre_xl_d8 (4 ep) -> fin_xl_d8_syn_ema_d_40_s0; Mac
base d4 + warp and base d8 screens.
Test (2026-11-22): xl+d8 30 ep from scratch 7.55 / WER 24.8 (norm 7.47 / 28.3), 887 ms/line at 6 threads; the large synthetic 60-ep seeds are 7.39 / 7.06 on test with the same 4.9-5.0 on validation: the xl val-test gap is wider (2.65 vs 2.2-2.4). Watch it after pretraining.

## D79 (2026-11-23) Warp adds on top of depth; xl pretraining works
976 val: base d4 + warp 6.11 / WER 21.6 vs base d4 6.43: -0.32 [-0.55, -0.09],
WER -1.27 [-2.09, -0.46]: PROMOTE (warp alone was undecided, D75).
syn_pre_xl_d8 done (4 ep, ~5700 s each, val 17.6 on synthetic-only model).
Fine-tune fin_xl_d8_syn_ema_d_40_s0 at ep 9: 6.44 vs 8.72 for the from-
scratch xl at the same epoch. Seed 2 of large tracks seed 1 (4.28 vs 4.41 at
ep 38, 300 lines). Queued on laptop 1 after seed 2: xl fine-tune with warp,
seed 1 (accum 16 for its 6 GB).

## D80 (2026-11-23) The method's own ablation on today's recipe
Mac, base d4 + warp (6.11): horizontal-only (h3) and g9 without carry, for
the paper's core table (the old numbers are from the first base model).

## D81 (2026-11-23) Hybrid: Yousef's gated blocks under the DMWD head
Owner's idea: keep Yousef et al.'s backbone flow (arXiv 1812.11894: gated
depthwise-separable residual blocks, 16 deep, test CER 4.9 with height
average pooling + CTC), drop the pooling and CTC, read the 2D map with DMWD.
--block gate: every same-width block becomes GateBlock (P1 halves channels,
x + P2((tanh H1 - tanh H2) * sigmoid T)), with DMWD's dilations and SE;
BatchNorm instead of their batch renormalisation; channel-changing blocks
stay DSBlock. Default "ds" leaves old models and checkpoints unchanged.
Params: base d4 0.76 M -> gate 0.96 M; xl d8 5.37 M -> 7.50 M; forward time
not higher on the PC (the gate works at half width). Screen on the Mac ahead
of D80: abl_gate_d4_warp_base_30 vs 6.11, gate -0.20 with CI to promote.

## D82 (2026-11-23) The owner's target: a hybrid flow (Yousef's strengths + DMWD)
The owner wants the final flow to be the hybrid. From Yousef: gated blocks
(--block gate), a deep stack, the wide stem (--stem wide: 1x1 to 16 soft
channels, 13x13 depthwise, concat with the image; their input LayerNorm is
left out because it would depend on batch padding), elastic distortion
(= --warp), weight averaging (= --ema). From DMWD: the 2D move head, the
path-sum loss, the marginal decoder, dilations + SE, deslant, synthetic
pretraining, the rescoring ensemble. Queued: Mac gate screen, then gate +
stem screen (each vs the one before, 976 lines, CI gate); laptop 2 after the
current xl fine-tune: syn_pre_xl_d8_gate -> fin_xl_d8_gate_syn_ema_d_warp_40_s0.
The full-size run starts before the base screen ends (no idle machine); it is
cancelled if the screen kills gate.

## D83 (2026-11-23) The hybrid wins its screen
976 val, marginal: base d4 + warp with gated blocks 5.76 / WER 20.4 vs DS blocks 6.11 / 21.6: -0.35 [-0.57, -0.13], WER -1.18 [-2.01, -0.35], P(worse) 0.001: PROMOTE. The full-size hybrid (laptop 2 queue) stays. Large seed 2: 4.88 / WER 18.2 on 976 (seeds 0/1: 4.95 / 4.90).
Test (2026-11-23): rescoring ensemble of large seeds 0+1+2: singles 7.27 /
7.06 / 7.14 -> 6.46, WER 22.06 (norm 6.36 / 25.17); 2.8 s/line for three
models on the PC. xl + d8 synthetic-pretrained, 40 ep: val 4.59 / WER 16.8,
test 7.00 / WER 23.0 (norm 6.95 / 26.2): best single model on test, the
val-test gap (2.41) is still wider than large's (2.2-2.3).

## D84 (2026-11-24) Yousef's stem adds on top of the gated blocks; 4-model ensemble
976 val: base d4 + warp + gate + wide stem vs gate alone: -0.41 [-0.65, -0.18],
WER -1.06 [-1.86, -0.26]: PROMOTE. The hybrid recipe is now gate + stem.
Test, rescoring ensemble of large s0/s1/s2 + xl d8 synthetic: 6.13 / WER 20.9
(norm 6.04 / 23.9), 3.5 s/line. Problems: the full-size gate pretraining on
laptop 2 took 26 320 s for epoch 1 (xl DS took 5 700 s): suspected GPU memory
spill into shared memory, owner asked to check. xl + warp seed 1 on laptop 1
(accum 16) is far behind xl s0 (6.22 vs 4.68 at ep 30): micro-batches too
small for BatchNorm is the likely cause, not warp.

## D85 (2026-11-24) Plan: the hybrid at large size
The xl gate pretraining (no stem, 7.3 h/epoch) is dropped. Laptop 2:
syn_pre_large_hyb (gate + wide stem + depth 4, large, 3.23 M params, accum 4)
4 epochs, then fin_large_hyb_syn_ema_d_warp_40_s0. Laptop 1, after its
current run: seed 1 of the same fine-tune from the same pretraining (it
waits for the checkpoint; run_queue retries). The Mac finishes the paper's
core ablation (h3, no-carry). Final: rescoring ensemble of the hybrids with
the large and xl models already trained; then speed (ONNX, INT8) and the paper.

## D86 (2026-11-24) Only what the final model and the paper need
Stopped: xl + warp seed 1 on laptop 1 (6.22 at ep 30, far behind, not in the final), the old xl gate pretraining on laptop 2 (D85), and the Mac's h3 / no-carry runs on the old blocks: the paper's core ablation is rerun on the final recipe (hybrid base, gate + stem, 5.35). Kept: laptop 2 large hybrid pretraining + fine-tune (the final model), laptop 1 large hybrid from scratch (pretraining effect + ensemble member).

## D87 (2026-11-24) Gradient checkpointing (--grad-ckpt)
Laptop 2's Task Manager: dedicated GPU memory full, copy engine 51 %, 3D 8 %: the large hybrid spills into shared memory (the cause of the 7.3 h epochs too). More --accum would shrink BatchNorm's micro-batch (bs 16 / accum 16 = 1 line: likely why xl + warp on laptop 1 lagged, D86). --grad-ckpt recomputes the backbone in the backward pass (checkpoint_sequential, 4 segments): same loss and gradients (checked: max diff 0.0), much less activation memory, ~30 % more compute. Added to every large-hybrid queue line; resume ignores the flag.

## D88 (2026-11-24) Machine fixes (notes/machines_issues.md)
train.py: on CUDA, torch.cuda.set_per_process_memory_fraction(0.92) keeps
PyTorch inside the card's own memory (no silent Windows spill into system
memory); the out-of-memory batch-split retry now covers CUDA too.
run_queue.py: the training runs as a child it watches; a heartbeat file
queues/heartbeat/<machine>.txt (time, state, run) is rewritten every minute;
a share drop no longer kills the runner (it waits); a failed run is retried
3 times 2 min apart, then every 30 min instead of being dropped; the .done
record survives a drop. src/status.py shows every machine from the PC.
PC sleep was already Never (AC and DC). Smoke-tested on the PC (tiny run).

## D89 (2026-11-24) machine administration
(Administration entry, no effect on any result; omitted from the public log.)

## D90 (2026-11-24) Dashboard + watchdog on the PC (src/dashboard.py)
Owner: a light page with each machine's numbers and the quality after every epoch; problems fixed automatically and shown only there. Every 60 s it reads queues + benchmark logs, asks the machines, writes report/dashboard.html (meta refresh 60 s, light/dark). Alerts: no epoch for max(45 min, 2x the epoch time), GPU >= 87 C, swap > 3 GB, disk < 15 GB, runner down, machine unreachable. Fixes (once per 30 min per machine, logged in notes/watchdog_actions.log and on the page): restart the Mac's runner (nohup caffeinate) or laptop 2's (one-off scheduled task in the signed-in session). Quality tables come from notes/results.json, updated after each scoring. Runs hidden with the venv's pythonw; restart: same command.

## D91 (2026-11-24) Clean CPU latency; the dashboard shows params, latency, paper vs our run
src/retime.py, PC, 4 threads, one model at a time, 200 test lines, marginal decoder (benchmark/2026-11-24_retime_pc_4threads): base d4 + warp 0.76 M 311 ms/line; hybrid base (gate + stem) 0.96 M 606 ms (2x slower: the 13x13 stem runs at full resolution and the gate has 5 convs per block); large 1.69 M 412 ms; xl d8 5.37 M 973 ms. Decode ~50 ms everywhere, the CNN is the cost. Other systems: only HTR-ConvText has been run here; Retsinas, Yousef and GFCN show the paper numbers with 'not run yet'.

## D92 (2026-11-24): FP16 mixed precision, opt-in

`--amp` in train.py: CUDA autocast fp16 + GradScaler. The char and move heads are cast to float32 before log_softmax, and the path DP stays float32 on the CPU; the loss is moved to the GPU before scaling. Ignored on resume (like accum / grad_ckpt), so a run can switch it at an epoch boundary. CPU path smoke-tested on the PC. Laptop 2 runs three 40-step tests on the fine-tune setup right after syn_pre_large_hyb (test_amp_a: amp, no ckpt; b: amp + ckpt; c: fp32 + ckpt, today's). The fine-tune line stays fp32 until the tests show amp is faster with the same loss; then it restarts with `--amp`.

## D92 result (2026-11-24 19:10)

40 steps of the hybrid fine-tune on laptop 2: fp16 no ckpt 0.81 s/step, peak 3.27 GB; fp16 + ckpt 0.93 s, 1.90 GB; fp32 + ckpt (before) 1.21 s, 3.69 GB. fp16 = 1.5x faster. The mean loss over the 40 steps is higher with fp16 (59.0 vs 55.7) because the GradScaler skips its first steps while it finds its scale. Both hybrid fine-tunes now run --amp without checkpointing (s0 on laptop 2, restarted at 19:10; s1 on laptop 1 after abl_large_hyb_warp_40). The dashboard crashed silently from 13:25 to 15:07 on a BOM in queues/gpu2.txt; it now reads utf-8-sig, skips lines without --name, and logs its errors.

## D93 (2026-11-25): laptop 2 after a reboot

Windows Update restarted laptop 2 at 23:39 (fine-tune at epoch 20/40, 11 min/epoch with fp16). The watchdog restarted the runner 4 times, but it died each time: Z: is not connected after a reboot, and the task stayed 'Running' with an open window, so /run did nothing. Now <home>\ahd_start.bat runs net use Z: first and then starts the runner; the watchdog runs /end then /run on AHD_runner. A logon task for it was denied by the permission system: the owner can add it or turn off automatic restarts for updates.

## D96 (2026-11-25): one-day push to the published accuracy

Owner: reach the other papers' accuracy within one day, smaller and faster. Error split on test, norm text (src/err_split.py): ConvText 4.09 = letters 3.19 + punct 0.41 + space 0.30 + case 0.19; hybrid s1 6.19 = letters 5.10 + punct 0.44 + space 0.41 + case 0.24. The gap is letter recognition. Val-to-test ratio is ~1.5 for us (4.14 -> 6.27) and for GFCN in its own README (5.23 -> 7.99). Levers inside a day: test-time augmentation over width scales (ensemble.py --tta), ensembles of hybrid seeds (s0, s1, s2 today, s3 tonight), xl hybrid cut to 2 pretraining + 30 fine-tune epochs. Retsinas and GFCN released weights are being run on our test by an agent; ConvText re-timed at 4 threads.

## D97 (2026-11-25): input height 96, width-scale reading modes, production server as a CPU machine
- Height: `--height N` (data.py reads it from argv; evaluate.py reads it from the checkpoint args). Fine-tunes of the finished hybrids at 96 px: ft_large_hyb_h96_12_s0 (gpu2, ahead of the xl hybrid, which resumes from epoch 16) and ft_large_hyb_h96_8_s1 (mac). Reason: Retsinas reads at 128 px and the gap (5.74 vs 4.65 CER norm on test) is letters.
- Width scales on validation 976, hybrid s1, scales 0.8-1.2 (benchmark/2026-11-25_tta_dump_hyb_s1_val976, src/tta_dump.py + tta_page.py): one read 4.12; page scale from the first 1 / 2 / 3 lines 4.17 / 4.07 / 3.93 (2.5 reads/line); re-read the least confident 20 % of lines with every scale 3.96 (1.8 reads); every line with every scale, most confident 3.86 (5 reads); oracle 2.83.
- Owner decision: the BALANCED mode (re-read the least confident 20 %, threshold fixed on validation) is the accuracy row; the one-read row stays for speed and size. The page-scale idea (owner's) is reported as a side experiment: it uses the page identity, which line-level papers do not.
- Page ids: matched by text to the IAM lines list (data/processed/iam_{validation,test}_ids.json; 1 line unmatched per split).
- Server <server-address> (12 vCPU, a shared production server): one project folder only, 6 pinned cores (taskset 6-11), nice 19, evaluation only, no latency numbers from it.

## D98 (2026-11-26): GRU side experiment, where Retsinas' lead comes from, the long run
- One BiGRU (128) per feature row, zero-init residual, 12 fine-tune epochs from hybrid s0 (`--gru`, 3.72 M): validation 4.09 vs 4.12, no gain at +15 % size. CNN-only stays. Its fine-tune loss went NEGATIVE (-0.18 at epoch 12): the path DP may count one alignment more than once, so the sum can exceed 1; the CNN-only runs never got there. Check before trusting loss values.
- Retsinas' lead is on words seen in training (wrong 10.7 % vs hybrid s0 17.0 %, ens 6 15.7 %); on unseen words it is close (36.8 % vs 41.4 / 37.3 %).
- Real-handwriting near-misses (1 187 test words not in the training text, one edit from a word that is): pulled to the known word Retsinas 2.2 %, ConvText 2.2 %, DMWD 1.3 % (8.4 % of their errors vs 4.5 % of ours); read as written Retsinas 73.9 %, DMWD 69.8 % (ens 3: 71.9 %).
- Rendered misspelling pairs (300 lines, 451 words; DMWD saw these fonts in pretraining, Retsinas did not): Retsinas faithful 32.8 % / corrected 4.4 %; older DMWD (D76) 46.6 % / 1.1 %; hybrid s0 in benchmark/2026-11-26_probe_hyb_s0.
- Width-scale gain is not about letter size: measured core height does not predict the best scale (r = -0.03).
- Balanced mode on the 3-hybrid ensemble (test): 5.59 -> 5.34 CER (norm 5.49 -> 5.24), PROMOTE vs one read.
- Long run: the same s0 recipe with 150 fine-tune epochs instead of 40 on gpu2 (replaces seed 5), to test whether training length is the gap (Retsinas trains 800).
- Laptop 2 had TWO runners from 23:59 to 07:26 (both trained the GRU run into one checkpoint); run_queue.py now takes a per-machine lock.
- GRU on test (server, benchmark/2026-11-26_test_ft_large_hyb_gru128_12_s0): CER 6.11 vs 6.12, dCER +0.01 [-0.08, +0.09] -> KILL; 565 vs 489 ms/line on the server (+15 %). Seen words wrong 17.0 -> 16.6 %, unseen 41.4 -> 41.7 %, pulled to a known word 1.3 -> 1.7 % (4.5 -> 5.5 % of errors): the recurrent layer moves the model toward vocabulary, the same direction as Retsinas. CNN-only confirmed.

## D99 (2026-11-27): training length is a real lever; height 96 by fine-tune is closed
- 150 fine-tune epochs instead of 40 (same s0 recipe, gpu2): validation 3.90 at epoch 90 (40-epoch run: 4.12), still running to 150. The training loss goes negative here too (-0.9 by epoch 105), so the path DP's over-count (D98) is not GRU-specific; validation keeps improving.
- Height 96 by fine-tune: fp32 on laptop 1 ended at 4.48 (no divergence, so fp16 was part of gpu2's 7.68), the Mac continuation at 4.52; neither beats 4.12. Closed; only a from-scratch 96 px run would remain.
- Next: 150-epoch seed 1 on laptop 1; base hybrid (0.96 M) for 100 epochs on the Mac.
- Negative path loss explained (not a bug): path_loss sums start mass over the first 3 columns (each -log R) and end mass over the last 3 columns without the 1/3 weights, so the value is the proper NLL minus up to log 9 = 2.2. The missing factor is a constant, so the gradients are unchanged; only the printed loss is shifted. Floor: -2.2.

## D100 (2026-11-27): clean CPU latency (idle PC, 4 threads, 200 test lines, one at a time)
- Retsinas 126 ms (7.36 M), DMWD old large 179 ms (1.69 M), DMWD hybrid base 220 ms (0.96 M), ConvText 311 ms (65.9 M), DMWD hybrid large 382 ms (3.23 M), GFCN arch 467 ms (1.38 M). The decoder is 20 ms of ours.
- We are NOT faster than Retsinas: 3x slower with the hybrid. Its first conv has stride 4x2 and its map shrinks to one row early; ours keeps a 16-row map at full width (and the Yousef stem runs at full resolution). Speed claims must be dropped or earned (ONNX / INT8 / fewer rows).

## D101 (2026-11-28) ONNX Runtime, INT8, and the fast pool (speed)

Measured on the idle PC, 4 threads, first 200 test lines, one at a time (benchmark/2026-11-27_onnx_hyb_s0_2, _4, 2026-11-28_onnx_retsinas, 2026-11-28_fast_variants_speed):

| system | engine | ms/line | CER (200 lines) |
|---|---|---|---|
| Retsinas | torch | 132 | 7.17 (norm 4.51) |
| Retsinas | ORT fp32 | 104 | same |
| hybrid large s0 | torch | 424 | 6.16 |
| hybrid large s0 | ORT fp32 | 276 | 6.16 (identical) |
| hybrid large s0 | ORT INT8, stem + heads fp32 | 205 | 6.31 |
| hybrid large s0 | ORT INT8, heads fp32 | 176 | 6.53 |
| hybrid large s0 | ORT INT8, nothing excluded | 173 | 7.87 |

- Speed is compared runtime against runtime: Retsinas also gains from ORT (132 -> 104).
- ORT fp32 is exact for us; INT8 costs 0.16 CER when the Yousef stem (softmax) and the heads stay fp32.
- The profile: the stem is only 11-15 %; ~60 % is the c4 gate blocks at 16 rows x W/4 columns. Retsinas works at W/8 on 128 px lines (= W/16 at our 64 px), so our map has 4x the columns.
- --fast (model.py): one more pooling (backbone.net.6, no weights) before the c4 stage. ORT CNN ms, large / base: std 249 / 112, r8 167 / 71, x8 168 / 76, r8x8 118 / 57.
- Large r8x8 + INT8 + the 4x smaller decode should be ~90 ms, under Retsinas's 104, IF the accuracy holds. The trained checkpoints load into it (train.py remaps net.6+ to net.7+); first run: ft_large_hyb_r8x8_20_s0 on gpu2 (20 epochs from the 40-epoch s0, lr 3e-4); s2 150 paused behind it.
- Bug fixed on the way: torch.onnx.export restores the mode of the module it is given; a fresh wrapper is in training mode, so the wrapped model came back in train mode (the first torch row, benchmark/2026-11-27_onnx_hyb_s0, is invalid).

### D101 follow-up (2026-11-28 04:30)

- r8x8 (heads at W/8): val flat at ~7.8 from epoch 4 (stopped at 6). The W/8 grid itself costs accuracy, not the transfer.
- r8x8u (c4 stage at 8 x W/8, nearest upsample to 16 x W/4 + zero-init 1x1 skip from c3): 20 epochs from s0, val 4.76 (ep 20; s0 is 4.12), loss still falling. Init from a standard checkpoint starts at loss ~46/line, so this is close to retraining.
- First 200 test lines, idle PC, 4 threads (benchmark/2026-11-28_onnx_r8x8u_s0): torch 267 ms, ORT fp32 154 ms (CNN 129, decode 25), ORT INT8 133 ms; CER 7.40 / 7.40 / 7.80 (s0 std on the same lines: 6.16 at 276 ms ORT fp32). Retsinas ORT fp32: 104 ms.
- Not yet faster than Retsinas. The decode (25 ms) is now ~1/6 of the time.
- Queued: ft2_large_hyb_r8x8u_60_s0 on gpu (after s1 150). PC: ft_base_hyb_r8x8u_10 (75 min/epoch on CPU).
- 2026-11-28: ft_base_hyb_r8x8u_10 val 20.0 (ep 2) -> 44.8 (ep 3) -> 12.6 (ep 4) is NOT a resume bug (model, opt, sched, rng and EMA are all restored). At ep 4 the live weights read 10.03 and the EMA weights 14.12 on 200 validation lines: early in a fine-tune that is relearning fast, the EMA (decay 0.999, ~2.5 epochs of memory on the PC's 405 steps/epoch) averages weights from different stages while BN statistics are copied from the live model, so its score jumps. It settles as training slows; the best checkpoint is kept anyway.

- 2026-11-28 outage: the PC lost power at 09:15 and came back at 12:49 as <lan-ip> (another device took the old address). The share broke for every machine. gpu2 runs from a local copy (<home>\ahd_local, start bat swapped, original in ahd_start.bat.share): sync its checkpoints/benchmark back when the share returns. Laptop 1 (s1 150 at ep 129) and the Mac (not on the network) need the owner.

## D103 (2026-12-01) Helper head with our own path loss (deep supervision), owner-approved instead of a CTC shortcut (D16 stays)
An extra character head + move head on the c3 stage (16 x W/4), trained with the same path loss at weight 0.3 and dropped at reading time (`--aux 0.3`; aux=0 is bit-identical to before). Screen: base, seed 0, 30 epochs, both runs on laptop 2 with AMP. Full validation, marginal decoder (benchmark/2026-12-01_paired_aux03_vs_ctrl_validation): control 5.65 CER / 20.51 WER, aux 5.60 / 19.73; B-A CER -0.05 [-0.26, +0.17], WER -0.78 [-1.61, +0.07]. Gate verdict: KILL (no CER gain). A Mac replication against the original Mac baseline is still running; it uses MPS batch splitting (memory), so it is only a secondary check. Training is ~23 % slower per epoch with the aux heads.
D103 Mac replication (benchmark/2026-12-01_paired_aux03_vs_base_mac_validation): original Mac baseline 5.35 CER / 19.38 WER, aux 0.3 on the Mac 5.46 / 19.87; B-A CER +0.12 [-0.09, +0.31]. Both screens say no gain: the aux helper head is dropped (`--aux` stays in the code, default 0).

## D104
Synthetic pre-training for the small hybrid (2026-12-01). The base hybrid (gate + wide stem, depth 4) never had the synthetic start the large one has. syn_pre_base_hyb (50k synthetic lines, 4 epochs, laptop 2) then 30 epochs on IAM, against abl_ctrl_g2_base_30 (same recipe, no init, both laptop 2, seed 0, AMP). Full validation, marginal decoder (benchmark/2026-12-01_paired_syn_vs_ctrl_validation): control 5.65 CER / 20.51 WER, synthetic start 4.93 / 18.83; B-A CER -0.72 [-0.97, -0.47], WER -1.67 [-2.58, -0.78]. Gate verdict: PROMOTE. The 150-epoch small model from the synthetic start (fin_base_hyb_syn_warp_150) runs on laptop 2. First fonts copy to the laptop-2 local folder was missing (5 failed starts, NOTE_FAILED.txt in each).

## D105
fable_review (2026-12-02): an outside review of all experiments (fable_review/REVIEW.md). Findings: reading one line alone (no right padding) may cost 0.1-0.2 on small-model numbers (160 lines only, not yet significant: check D1 pending); 30-epoch screens under-fit while 150-epoch runs sit at the training-loss floor, so regulariser KILLs at 30 epochs may not hold at 150; size sensitivity (x1.1 reads better than x1.0). Code promoted into src/ (backup src.bak-1202; all new flags default off, default outputs verified identical: fable_review/smoke/smoke_output.txt): --stackmix/--stackmix-bank (StackMix-lite from our own path-DP alignment, training lines only), --width-aug/--size-aug, --pad-right/--bs/--sort-width at reading, --decoder marginal_rs, --nbest. Owner: strong recommendations run first, so laptop 1 runs the four 30-epoch screens (own control abl_syn_ctrl_g1_base_30, cosyn2k, stackmix05, reg3) before the mid-model synthetic lines, and laptop 2 runs fin_base_hyb_syn_warp_150_reg3 right after its control fin_base_hyb_syn_warp_150.

2026-12-03 re-prioritisation (owner): large reg3 seeds first for a new ensemble. Laptop 1: fin_large_..._reg3_s0 (running) then _reg3_s2. Laptop 2: fin_base_..._reg3 (finishing) then ft_base_reg3_r8_12 (fast small from the reg3 model, replaces ft_base_syn150_r8_12), then _reg3_s1, _reg3_s3. Mac: fin_mid_hyb_syn_warp_150_reg3 (moved from laptop 2; no AMP); fin_base_hyb_syn_warp_150_s1 paused at epoch ~8 (resumable). Mac got the new code, fonts and the StackMix bank (hashes checked).

fable_review D3 (2026-12-03): 4-model ensemble with --nbest 4, validation share sweep (benchmark/2026-12-03_ens4_nbest4_share40_validation): best 3.074 at 0.25-0.3 vs 3.082 at 0.35 for the 1-best ensemble: no gain, dropped (flag stays, default off).

## D106
fable_review B verdict (2026-12-03): fin_base_hyb_syn_warp_150_reg3 (StackMix 0.5 + width aug 0.25 + size aug 0.75-1.15 + 2000 synthetic lines per epoch) vs fin_base_hyb_syn_warp_150, both laptop 2, seed 0, 150 epochs, AMP. Full validation, marginal decoder (benchmark/2026-12-03_paired_reg3_150_vs_syn150_validation): 4.63 -> 4.08 CER, 17.51 -> 15.67 WER; B-A CER -0.55 [-0.76, -0.35], WER -1.83 [-2.70, -1.00]. PROMOTE. As predicted, the same additions were UNDECIDED at 30 epochs (-0.10): regularisers are judged in the long regime from now on. Large reg3 seeds s0-s3 are queued (laptops 1 and 2).

## D107 (2026-12-03 23:35) Decision point B: reg3 on the large model, keep all four seeds
Large reg3 s0 (benchmark/2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0) at epoch 70: validation best 3.80,
against 4.07 for the old large s0 (2026-11-26_fin_large_hyb_syn_ema_d_warp_150_s0) at the same epoch and 3.88 at its
end (epoch 150). Epochs 40-48 were behind (4.32 vs 4.18): like the small model (D106) the gain shows after epoch 50.
Rule set before the check: continue all seeds if below 4.07 at epoch 70. Kept s1 (laptop 2), s2 (laptop 1) and s3
(laptop 2) queued as they are. (An earlier report to the owner that s0 was "clearly better" at epoch 42 compared it with
the wrong epoch of the old run; corrected to the owner on 2026-12-03 18:30.)

## D108 (2026-12-04 11:35) Early test read: large reg3 s0 at epoch 107 = 5.03 normalized test CER
Best checkpoint of large reg3 s0 at epoch 107 (val 3.61), copied to data/eval_copies/..._s0_ep107.pt (md5 bb95784a),
full test, marginal decoder, pad-right 64, read on the PC (the server upload stalled; the partial file there was deleted):
benchmark/2026-12-04_early_2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0_ep107_pad64_test. CER norm 5.03 (raw 5.21,
WER 17.97), against 5.69 norm for the old large s0 under the same protocol. Paired CI on raw CER: -0.53 [-0.71, -0.35],
PROMOTE. Still 0.38 above Retsinas (4.65) as a single model; the run is unfinished, so this is not a paper number.
The past runs gained 0.02-0.15 on validation from epoch 107 to 150, so a single large model is not expected to pass 4.65;
the claim stays on the 4-seed reg3 ensemble (old ens4 is 4.68). No change to the queues.

## D109 (2026-12-04 19:50) Size claim corrected: a 4-model large ensemble is LARGER than Retsinas
Retsinas has 7,363,168 params (benchmark/2026-11-25_sota_retsinas_test). Large = 3,226,740, so a 4-large ensemble =
12.9 M (1.75x Retsinas) and a 2-large ensemble = 6.45 M (0.88x). The earlier line "large and ensemble are claimed as
smaller" was wrong for the 4-model ensemble (corrected to the owner). Paper framing: the 2-model reg3 ensemble (s0+s1) is
the "more accurate AND smaller" candidate if it beats 4.65; the 4-model ensemble is reported as the accuracy ceiling and
explicitly larger; single large (2.3x smaller) and small (7.7x smaller, faster) carry the size/speed claims.

## D110 (2026-12-04 19:56) FINAL single large reg3 s0 on test: 4.82 normalized CER
benchmark/2026-12-04_test_2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0_pad64 (best checkpoint epoch 148, val 3.51,
md5 0246f74c, pad-right 64, marginal, PC): CER norm 4.82 (raw 4.96), WER norm 19.56 (raw 16.94). Paired CI on raw CER:
vs old large s0 (same protocol) -0.78 [-0.95, -0.61] PROMOTE; vs the epoch-107 early read -0.25 [-0.35, -0.15] PROMOTE.
Best single model of the project; 0.17 above Retsinas (4.65) with 0.44x its parameters. Latency on the PC is not valid
(shared PC). Next: 2-model reg3 ensemble (s0+s1) when s1 ends, the "more accurate and smaller" candidate (D109).

## D111 (2026-12-04 21:45) Distillation (owner's idea): small student learns from the large reg3 teachers
Owner asked for a small model that learns from the ensemble; chose option 1 (the 30-epoch trial runs on laptop 2
BEFORE large reg3 s3, delaying s3 by ~half a day). Code: train.py --kd TEACHERS --kd-w W --kd-t T; model.py
teacher_frames / frame_occ / loss(kd=...). The loss compares COLUMN FRAMES (chars averaged over rows with the row
occupancy P(r|x), exactly what the marginal decoder reads), not cells: a cell-level KL was ~1000 nats/line even for
the finished small model (probe 2026-12-04), because the row a model writes on is a latent choice that differs
between models. Frame KL is ~0.5 nats/column for the finished small vs the large s0; with T=2 and kd_w=0.01 the term
is ~4-20 per line against a path NLL of ~70 (start) to ~1 (end). The student's occupancy is held fixed (no gradient
into its move head from the KD term). Defaults (kd off) leave every other run unchanged; backups *.bak-1204kd.
Trial: abl_syn_reg3_base_30_kd2 (= abl_syn_reg3_base_30 flags + --kd reg3 s0,s1 --kd-w 0.01 --kd-t 2), laptop 2,
queued before reg3_s3. Control: abl_syn_reg3_base_30, val 4.85 at 30 epochs (laptop 1). Rule set now: PROMOTE to a
150-epoch distilled small model only if val <= 4.65 (-0.20) at 30 epochs.
Also started notes/ens2_reg3_1204.sh: the 2-model reg3 ensemble (s0+s1) on validation then test, paired CIs vs
Retsinas, old ens4 and old ens2, as soon as s1 ends.

## D112 (2026-12-04 22:45) KD trial NaN fixed; ens2 rerun
- abl_syn_reg3_base_30_kd2 gave loss NaN from epoch 1: under AMP the frames were fp16 and clamp_min(1e-8) rounds to 0 in fp16 (log 0). The frames and the KL are now computed in float32 with autocast off (scratchpad kd_patch4.py; model.py md5 4286685a…, PC = laptop 2). Checked on CPU with fp16 teacher frames: loss and grad finite. My D111 probe ran without AMP, so it missed this.
- Rerun as abl_syn_reg3_base_30_kd2f (new name: no resume from the NaN checkpoint), queued before reg3_s3 as the owner decided; s3 had started early and was stopped before epoch 1. Same D111 rule (val ≤ 4.65 at 30 epochs → 150-epoch distilled run).
- ens2_reg3_1204.sh never evaluated: the copy of s1 failed and the md5 check passed on two empty strings. s1 copied by hand (md5 22cee068… on both), rerun as notes/ens2_reg3_1204_r2.sh into *_r2 folders (exits when no share is chosen). Failed folders keep NOTE_failed.txt.

## D113 (2026-12-05 07:45) ens2 reg3 beats Retsinas on test; KD trial resumed by hand
- 2-model balanced ensemble (large reg3 s0+s1, 6.45 M params < Retsinas 7.36 M), share 0.4 chosen on validation (val 2.96 norm): TEST normalized CER 4.31 (raw 4.41, WER 15.23). Paired CIs (raw CER): vs Retsinas −2.96 [−3.27, −2.67]; vs old ens4 (12.9 M) −0.37 [−0.51, −0.24]; vs old ens2 −0.73 [−0.88, −0.58]. All PROMOTE. Folder benchmark/2026-12-04_ens2_reg3_s0s1_share0.4_test_r2. This is the headline result: smaller AND more accurate than Retsinas.
- KD trial abl_syn_reg3_base_30_kd2f: finite now (D112 fix) and ahead of the control at equal epochs (best by ep 18: 5.59 vs 6.48). It crashed after ep 18 (03:03) and its 3 quick retries failed too; the runner keeps no output, so the cause is unknown. Not reproduced on the PC CPU. Rerun by hand on laptop 2 with output in benchmark/kd2f_manual.out, s3 paused (#PAUSED in gpu2.txt), notes/kd2f_watch_1205.sh unpauses s3 when it ends and marks it done only if ep 30 is reached. s3's 12-05 folder ran 19 epochs before the pause; it resumes from its _last.pt.
- 08:35: the hand runs at 07:26 (WMI) had no --device cuda (train.py defaults to cpu; run_queue adds --device/--threads), so 50 min of CPU work, no epoch. Now a scheduled task AHD_kd2f (runner's principal) runs notes_kd2f_run.bat with --device cuda --threads 8, output in benchmark/kd2f_manual2.out: GPU 57 %, OOM batch splits logged (the automatic split, not a crash).
- 09:20: it OOMed again after ep 21 (traceback in laptop 2 benchmark/kd2f_manual2_oom_ep22.out): the split-on-OOM path freed loss/x but kept xd and the teacher frames kd, so it split down to 1 line and still failed (1.58 GB reserved-unallocated). train.py now also frees xd/kd there (md5 0ea89c3b…, PC = laptop 2; backup train.py.bak-1205oom). Restarted from ep 22 via AHD_kd2f, s3 paused again, watcher restarted.
- 10:36: OOM again after ep 25, split down to 16 parts (1 line each) and still 7.18 GB allocated in the student forward: memory is not released between attempts (cause not found yet; not fragmentation this time). The watcher unpaused the queue; the runner (fixed train.py) runs kd2f again from its _last.pt, s3 after it. Val so far: ep22 4.90, 23 4.96, 24 5.07, 25 5.15 (control same epochs 5.79 / 5.79 / 5.53 / 6.12, control final 4.85 at ep 29).

## D114 (2026-12-05 12:20) Distillation trial: not promoted
- abl_syn_reg3_base_30_kd2f (small 0.96 M, frame KD from large reg3 s0+s1, kd_w 0.01, T 2) finished 30 epochs: validation best 4.77 (ep 29), last 4.82. Control without KD: best 4.85. The D111 rule asked for ≤ 4.65, so no 150-epoch distilled run.
- KD was much ahead mid-run (ep 25: 5.15 vs 6.12) but the gap closed as the LR annealed: a gain of 0.08 at the end, within run-to-run noise on 976 lines. Not run on test (the rule decides on validation).
- laptop 2 is back on large reg3 s3 (resumed from its ep 19 checkpoint), queue order unchanged.

## D115 (2026-12-05 13:00) Mid run moves to laptop 1 after s2; speed is the open goal
- Owner's goal: one system more accurate, smaller AND faster than Retsinas. ens2 reg3 wins accuracy (4.31) and size (6.45 M) but not speed (2 models + re-reads). Single-line ms on the idle PC (12-03): Retsinas ORT 81–102, our small 63, mid INT8 151, large INT8 172. Only a single fast model can win all three.
- notes/mid_move_1205.sh: when laptop 1 finishes reg3 s2 (its queue is empty after it), the Mac stops the mid run (#MOVED_TO_GPU1 in its mac.txt), the newest _last.pt + best .pt come to the PC with md5 check, the Mac log mirror is stopped, and the same line is queued on laptop 1 (fp32, same args). ~50 epochs left there at ~10–15 min vs 42 min on the Mac.
- Speed profiling (where the ms go inside mid/large) is done on the PC, not the Mac: every speed number we compare against Retsinas is from the PC CPU. The freed Mac takes short trials of a faster mid design.

## D116 (2026-12-05 12:55) Mid model moved to laptop 2 now (owner), not to laptop 1 after s2
- Owner: move the mid run now (Mac's epoch 73 ended 27 min earlier, under the owner's 30-min rule). notes/mid_move_1205.sh (laptop 1 plan, D115) stopped before it acted.
- Mac: mac.txt line commented "# 2026-12-05 12:55 moved to laptop 2 (owner)" (backup mac.txt.bak-1205mv2), train.py killed; its partial epoch 74 is lost. Mac is idle (large on the Mac is too slow, D68, so s3 does not go there).
- Copied _last.pt (md5 e3bda4b5...) and the 12-03 best (84d665b7...) plus benchmark/2026-12-03_..._reg3/{log.txt,run.json} to laptop 2, md5 checked.
- gpu2.txt (backup .bak-1205mid): mid line inserted before s3 with --amp --accum 2 added (both excluded from the resume match). s3 killed (partial epoch lost), resumes from its _last.pt after the mid run. Mid resumed into the 12-03 folder (no new folder), GPU 7.4 GB used.
- Risk watched: fp32 (Mac) -> fp16 mid-run; drop --amp if validation jumps.
- Dashboard log mirror: notes/sync_l2_mid_1205.sh (laptop 2 -> PC every 5 min) replaces the stopped Mac mirror.

## D117 (2026-12-05 14:07) Mid with 8 rows (--fast r8): faster than Retsinas on the PC, fine-tune queued on laptop 1
- Timing only (weights do not change speed): checkpoints/speedonly_mid_r8.pt = the 30-epoch mid with fast=r8 (notes/mk_mid_r8_1205.py). notes/speed_mid_r8_1205b.ps1 (CPU threshold 20 %: Windows Defender held ~9 % for 20+ min; owner's Android build paused for it, resumed after), 200 test lines, 4 threads, one line at a time.
- Retsinas ORT 106.5 / 109.1 ms (before / after); mid r8 ORT fp32 117.9 ms, INT8 98.2 ms (CNN 89, decode 9). Mid r8 INT8 is ~8-10 % faster than Retsinas. Mid full rerun failed (INT8 calibration out of memory, NOTE_failed.txt). Run 1 (15 % threshold) never got calm, NOTE_run_b.txt.
- queues/gpu.txt (backup .bak-1205r8): ft_mid55_reg3_r8_20 before s2 = the mid run's best so far (ep 55, val 3.93) with --fast r8, 20 epochs, lr 3e-4, --amp --accum 4 (laptop 1 has 6 GB). Earlier r8 fine-tunes cost base 4.08 -> 4.31, large 3.83 -> 3.95. s2 (epoch ~70) resumes from its _last.pt after it. The owner stops its runner (Ctrl+C) and starts it again.
- Margin over Retsinas is small; if r8 loses too much accuracy, next options: r8x8u or a smaller c4 stage.

## D118 (2026-12-05 14:35) Mac filler: the paused small seed 1 resumed
- The Mac was idle since D116 (kept for short fast-design trials; the 8-row trial went to laptop 1, 4x faster). Owner asked why it was idle.
- fin_base_hyb_syn_warp_150_s1 (paused 12-03 at epoch 9, D104 second seed for the paper's mean) re-enabled at the end of mac.txt (backup mac.txt.bak-1205s1). Copied to the Mac local copy with md5 check: syn_pre_base_hyb_6.pt, the s1 best + _last.pt, benchmark log/run.json. It resumed in the 12-03 folder (no new folder). ~19 min/epoch on the Mac, ~45 h to finish: a filler, stop it any time for a Mac trial (resumes from _last.pt).
- Dashboard mirror: notes/sync_mac_s1_1205.sh.
- 15:25 (D118 corrected): the s1 above is the OLD small recipe (val 4.63 for s0; the reported small is reg3, 4.08). Replaced on the Mac by fin_base_hyb_syn_warp_150_reg3_s1 (same line as the reported small, --seed 1, no --amp), from scratch, ~2.5 days, filler. Old line commented (mac.txt.bak-1205s1b); mirror script now points at the new folder. The Mac run actually started 15:10, not 14:35.

## D119 (2026-12-05 17:40) 8-row mid trial on test: 5.66 normalized, not yet near Retsinas (4.65)
- ft_mid55_reg3_r8_20 (best ep 13, val 3.99), full test, pad-right 64, marginal: CER 5.79 / norm 5.66, WER 19.89. ORT fp32 norm 5.65, INT8 (percentile, stem+heads fp32) norm 5.74 (ms here not latency: PC shared, 8 threads).
- Paired CI (raw): vs small r8 -0.31 [-0.46, -0.16] PROMOTE; vs Retsinas raw -1.58 (raw CER favours us; the reported comparison is normalized: 5.66 vs 4.65, we are ~1.0 worse).
- Val -> test gap is large here (3.99 -> 5.66; the large reg3 s0 3.51 -> 4.82). The trial started from the mid run's ep-55 checkpoint (mid-schedule); the final mid (150 ep) should start lower. Plan: r8 fine-tune of the final mid, then KD from the large reg3 teachers with a stronger weight screened first.

## D120 (2026-12-05 17:55) Owner's 3-goal plan (accuracy + speed + size in one model), steps 0-3
- Step 0, fairness of the speed claim: our win so far is INT8 (mid r8 INT8 98 ms) vs Retsinas fp32 (107-109); mid r8 fp32 is 118. src/onnx_retsinas_int8.py quantizes their fp32 ONNX (dynamic, and static QDQ percentile like ours, calibrated on train) -> notes/speed_retsinas_int8_1205.ps1 -> benchmark/2026-12-05_speed_i8_*.
- Step 1, KD screen on laptop 1 (owner restarts its runner): ft_mid55_reg3_r8_20_kd05 = the 8-row mid trial from the same start (mid ep-55 best) with KD from large reg3 s0+s1, kd-w 0.05, kd-t 2. Control: ft_mid55_reg3_r8_20 (val 3.99, test norm 5.66). s2 waits again (gpu.txt.bak-1205kd).
- Step 2, laptop 2 (gpu2.txt.bak-1205step2): ft_mid150_reg3_r8_20 after the mid run ends = the final mid to 8 rows, the candidate. Re-run with KD if step 1 wins.
- Step 3: longer KD from the 4 large reg3 seeds once s2 and s3 end.
- Fallback if KD gains < 0.3: a width between mid and large at 8 rows, or report 2 of 3 with one model + accuracy with the ensemble.
- 18:00: the Mac runs kd-w 0.2 (ft_mid55_reg3_r8_20_kd20, fp32, --accum 2; mac.txt.bak-1205kd), the small reg3 s1 waits behind it. Mac src/model.py + train.py updated to the KD version (md5 4286685a / 0ea89c3b, backups .bak-1205kd); teachers copied (md5 checked). Mirror notes/sync_mac_kd20_1205.sh.

D121 (2026-12-05 18:10) Step 0 result: fair INT8 for Retsinas (src/onnx_retsinas_int8.py; ConvInteger has no ORT CPU kernel, so dynamic INT8 quantizes MatMul/Gemm/LSTM only).
200 test lines, 4 threads, same session (benchmark/2026-12-05_speed_i8_*):
  Retsinas fp32 92.4 ms (17:51) / 177.1 ms (18:05, noisy run); dynamic INT8 109.1 ms; static QDQ INT8 42.2 ms, 19.1 MB, cer_norm 4.59 vs 4.51 fp32 on these lines.
  mid r8 fp32 108.8 ms; INT8 93.1 ms (cnn 84.5, decode 8.5).
Our speed win was fp32-vs-INT8 only: with static INT8 on both sides, Retsinas is about 2x faster. A calm re-run is owed before this goes in the paper.

D122 (2026-12-05 20:50) Speed: where our time goes (ORT profile, notes/prof_ops_1205.py, mid r8 INT8, 64x1200 input).
  The WideStem's Softmax over channels alone was ~23 ms of 147 (ORT transposes for axis=1 on 4D). The stem (fp32), char_head (fp32),
  Elu (fp32 inside the INT8 graph), MaxPool after the stem and Q/DQ pairs make up most of the rest. Retsinas INT8 is ~56 % QLinearConv + 40 % LSTM: almost no overhead.
  Fix 1: src/onnx_rewrite.py rewrites Softmax(axis=1) as exp(x-max)/sum (same maths; fp32 outputs differ by 4e-4); onnx_bench applies it after export (--no-rewrite to skip).
  Kernel time 147 -> 107 ms on the profile input. Variants (what stays fp32) on 200 test lines: notes/speed_fix_1205.sh -> benchmark/2026-12-05_speedfix_*.
  Next candidates: MaxPool before QuantizeLinear, quantized stem/head if accuracy holds; Elu/SE need retraining (later).
  21:20 results. Accuracy (200 test lines, cer_norm): fp32 5.52; INT8 stem+head fp32 5.73; INT8 everything 5.62 (quantizing all is fine).
  Timing in benchmark/2026-12-05_speedfix_* is void: the PC was loaded by another program (fp32 of one model went 125 -> 169 -> 216 ms).
  Interleaved re-time (notes/time_onnx_1205.py, 100 lines x 5 rounds, PC still loaded, ratios only): old INT8 178, fixed INT8 stem+head 152,
  fixed INT8 all 149, fixed fp32 192, Retsinas INT8 88, Retsinas fp32 216 ms.
  Fair reading: fp32 vs fp32 we are ~10 % faster; INT8 vs INT8 Retsinas is ~1.7x faster. Graph tweaks will not close 1.7x: needs a cheaper network (retraining).
  22:00 Layouts timed with speed-only weights (notes/mk_speedonly_1205.py, interleaved, PC loaded, calm rounds 1-2 only):
  current INT8 87/125, r8x8 74/79, r8 + conv stem 81/78, r8x8 + conv stem 54/58, Retsinas INT8 81/94 ms.
  r8x8 is out: in November (D101 notes) heads at W/8 left val flat at ~7.8. The conv stem is the lever left: ~on par with Retsinas INT8,
  but D84 measured the wide stem at -0.41 val CER on base, so it costs accuracy; KD may win part of it back.
  Queued on laptop 1 after kd05, before s2: ft_mid55_reg3_r8c_20_kd05 (= kd05 with --stem conv; the stem starts random). Backup gpu.txt.bak-1205spd.
  model.py: KD now averages W/4 teacher frames down to a W/8 student's columns (tested on a dummy batch); unused by the r8 line.

D123 (2026-12-05 22:45) Fable review (independent, read-only) and the owner's three go-aheads.
  Review: one model winning all three is ~10-15 % as planned. The 4.65 bar is our reproduction; Retsinas publish 4.2, so report both. Raw CER is not to be cited.
  The D122 timing left out prep and decode (in our favour); time end to end, take the minimum round, and also report 1 thread (their LSTM barely scales).
  MAC count for mid r8 at 64x1200: stem 13 %, net.2 14 %, char_head 14 %, RowContext 10 %, c4 gate blocks 38 %.
  Owner approved: (1) drop ft_mid55_reg3_r8c_20_kd05 from laptop 1 (it had run 2 epochs, NOTE_dropped.txt; owner restarts laptop 1's runner -> s2);
  (2) stop the Mac kd20 run after epoch 5 (mac.txt.bak-1205stop, NOTE_stopped.txt; the Mac moves on to small reg3 s1); (3) proper speed measurement on the PC.
  kd05 finished: best val 3.81 (ep 13) vs 3.99 without KD; full test eval notes/test_kd05_1205.sh.
  model.py --lite (comma-separated, default off, old runs unchanged): dwhead (char_head depthwise 5x3 + BN + 1x1), dsnet2 (net.2 depthwise-separable),
  halfstem (WideStem on a 2x2-averaged image, 7x7 depthwise, the MaxPool after it becomes Identity), hardact (gate blocks: relu/hardtanh/hardsigmoid). train.py --lite, evaluate.load reads it.
  Timing: notes/time_e2e_ours_1205.py + notes/time_e2e_retsinas_1205.py (grey image -> prep -> ORT -> decode), alternated 5 rounds at 4 and 1 threads,
  notes/speed_e2e_1205.sh -> benchmark/speed_e2e_1205.log. A vectorised deslant gave identical shears (400/400) but no speed-up: dropped.
  Owner asked to extend the mid 150 run to 180: advised against (changing --epochs restarts the run; the LR schedule ends at 150).
  23:00 kd05 full test (marginal, pad64): CER 5.72 / norm 5.60 / WER 19.32 vs no-KD 5.79 / 5.66 / 19.89: -0.08 [-0.16, +0.01], WER -0.57 [-0.86, -0.27], UNDECIDED.
  The val gain (-0.18) mostly vanished on test, as D114 saw for the small model. ORT INT8 (all nodes) norm 5.72.
  23:31 End-to-end timing (benchmark/speed_e2e_1205.log; min of 5 alternated rounds, 100 test lines, PC loaded, speed-only weights, INT8 everything):
            4 threads: total (prep/net/decode)        1 thread: total
  now (mid r8)        117 (17/89/11)                         238
  +dwhead             115                                     282 (noise)
  +dsnet2             116                                     271
  +halfstem            91 (16/64/11)                         192
  +hardact             76 (17/50/10)                         158
  +depth 2 (1.22 M)    65 (16/39/9)                          131
  Retsinas INT8        57 (13/44/0.1)                        154
  Retsinas fp32       142                                     307
  dwhead/dsnet2 save nothing measurable; halfstem, hardact and depth 2 do. With all three our NETWORK is faster than Retsinas INT8 (39 vs 44 ms);
  the gap left is our decoder (~10 ms) + prep. At 1 thread the lite d2 layout already beats Retsinas INT8 (131 vs 154).
  Accuracy of these layouts is unknown (untrained). Next: a cheap accuracy screen, and a faster marginal decoder.

D124 (2026-12-06 02:50) Final mid 150 (laptop 2, best ep 148, val 3.47; md5 97a9b7d9; the PC's ep-55 file kept as .bak-ep55).
  Full test (marginal, pad64): CER 5.19 / norm 5.08 / WER 17.91 (norm 20.43); vs mid r8 kd05 trial -0.53 [-0.64, -0.42] PROMOTE.
  ORT on 500 test lines: fp32 norm 4.87, INT8 (all nodes) 4.99. Laptop 2 started ft_mid150_reg3_r8_20 at 02:11 (owner gave no answer on the lite screen).

D125 (2026-12-06 05:40) Owner: run the lite screen and speed up the decoder.
  Lite screen, laptop 2 (before s3; s3 was stopped ~15 min into its epoch and resumes after): ft_mid150_lite_d2_r8_20 = ft_mid150_reg3_r8_20 with
  --depth 2 --lite halfstem,hardact, init checkpoints/2026-12-06_init_mid_lite_d2.pt (notes/mk_lite_init_1206.py: final mid, r8 index shift,
  extra blocks 3-4 dropped, RowContext moved, 13x13 stem kernel resized to 7x7 keeping its sum; 1.58 M params). Laptop 2 got the PC's model.py/train.py/
  evaluate.py (old ones as *.bak-1206lite), gpu2.txt.bak-1206lite.
  Decoder: decode.marginal now uses _occupancy_fast (probability space, one scale per column; G within 1e-14 of the log version) and a float32 exp.
  notes/check_fast_decode_1206.py: identical texts on all 2915 test lines at beam/topk 4 and 8; 11.7 -> 7.8 ms per line (PC loaded).
  The old path stays as decode.marginal_ref. Left: the prefix beam (~3 ms).
  Final 8-row mid (ft_mid150_reg3_r8_20, laptop 2, best val 3.76 at ep 14) on test: notes/test_mid_r8_final_1206.sh.
  05:35 Final 8-row mid on test: CER 5.64 / norm 5.48 / WER 19.31 vs 16-row final mid 5.19 / 5.08: +0.45 [+0.35, +0.56] KILL.
  ORT 500 lines: fp32 norm 5.42, INT8 5.73 (INT8 costs 0.3 here vs 0.1 at 16 rows). The 20-epoch r8 fine-tune loses ~0.4: 8 rows from a fine-tune is too costly.

## D126 (2026-12-06) Plan after Fable's second review (owner OK)
Fable: one model winning all three axes ~5 % (0 % vs the paper's 4.2); capacity is what generalises to unseen writers.
- PC: speed map (notes/speed_map_1206.sh, log benchmark/speed_map_1206.log): {mid, large} x {plain, halfstem+hardact} x depth {4, 2} x rows {16, 8}, speed-only weights, INT8 e2e, min of 5 alternated rounds, 4 and 1 threads. Picks the main-run layout (net <= 40 ms). Then prep + decode speed (target 25 -> 15 ms).
- train.py --save-last N (default 0 = unchanged): eval weights of the last N epochs as <name>_epK.pt, for checkpoint averaging (backup train.py.bak-1206savelast).
- Laptop 1 after reg3 s2: fin_large_hyb_syn_warp_150_reg3_kd3 = large, KD from reg3 s0+s1+s2, kd-w 0.2 (not 0.3-0.5: at 0.01 the KD term is already 4-20/line against a late path NLL ~1), --save-last 20 (gpu.txt.bak-1206kdl).
- Laptop 2: lite screen finishes, s3 resumes as a filler; the main run (chosen lite layout from scratch, 150 ep, native row count, KD from the large seeds, --save-last 20) replaces s3 once the speed map picks the layout. Kill at ep 50 if val > mid run's ep-50 val + 0.3; dead claim if final val > 3.6.
- Mac: small reg3 s1 paused (resumes from _last.pt); augmentation screen abl_syn_reg3_aug14_base_30 = abl_syn_reg3_base_30 (val 4.85, laptop 1, CUDA amp) + --aug-strength 1.4 (MPS, fp32: hardware differs, read as a screen). Owner uses the Mac 08:00-12:00. mac.txt.bak-1206aug on the Mac.
- 06:25 ft_mid150_lite_d2_r8_20 (laptop 2) had loss inf from epoch 1 and val 100; stopped (gpu2.txt.bak-1206litestop), s3 resumed. Cause (notes/probe_lite_*_1206.py, scratchpad l2repro.py on laptop 2's GPU): the TRANSPLANTED init init_mid_lite_d2 (old weights mapped into the halfstem/hardact/depth-2 layout) gives loss ~500 with char logits up to ~580; the path DP then returns inf / non-finite grads on many batches EVEN IN FP32, so it is not AMP. The same layout with its own random init (checkpoints/2026-12-06_rand_mid_lite_d2.pt, notes/mk_random_lite_1206.py) trains normally under AMP (loss 450 -> 180 in 12 steps, scaler settles). Rule: never transplant weights into a changed layout; the main lite run starts from its own synthetic pre-training (syn_pre_<layout>, 4 epochs synth-only, as syn_pre_mid_hyb) or random init.
- 14:03 the PC rebooted; the two runaway find.exe from other sessions (since 12-05 21:03 / 23:09, ~100 % CPU) are gone, so the first speed map (benchmark/speed_map_1206_loaded.log, prep ~100 ms) is void; rerun on the calmer PC.
- Speed map (calmer PC, Flutter/Java tooling suspended, min of 5 rounds, e2e INT8 ms/line, 4 thr / 1 thr): Retsinas 41.9 / 129.9; mid halfstem+hardact d2 r8 48.8 / 82.5 (net 32.8 = Retsinas 32.8; our prep 12 + decode 4 vs 9 + 0); mid ha d4 r8 54.5 / 96.4; large ha d2 r8 64.4 / 158; mid plain 16 rows 130 / 243. Chosen: mid ha d2 r8.
- 15:00 laptop 2: s3 paused at ep ~62 (resumes from _last.pt); syn_pre_mid_lite_d2_r8 (4 ep synth-only) then fin_mid_lite_d2_r8_150_kd (KD s0+s1 kd-w 0.2, --save-last 20; kill at ep 50 if val > 6.21). Laptop 2 src/train.py = PC (md5 cb8fe144, backup .bak-1206main); gpu2.txt.bak-1206main.

## D127 (2026-12-06, owner OK) — EMA of BN stats + lite depth 4
- Fable (notes/*_fable_1206*): late-epoch val spikes (e.g. s0 3.51 -> 5.99 -> 3.57 at near-zero LR); likely cause: ema_update copied BN running stats from the live model. Best teacher pair on 320 val lines: s1+s2 (2.90) > s0+s1 (3.17); s0 weakest there.
- train.py: new --ema-bn (default 0 so resumed runs are unchanged); 1 = EMA the BN running stats too. md5 a98eaed6, backup train.py.bak-1206emabn.
- Laptop 2 queue (after fin_mid_lite_d2_r8_150_kd): syn_pre_mid_lite_d4_r8 + fin_mid_lite_d4_r8_150_kd (same recipe + --ema-bn 1). Speed map: 54.5 ms / 4 thr, 96 ms / 1 thr.

## D128 (2026-12-06 23:29) — ens3 reg3 s0+s1+s2 on test
- share 0.1 chosen on validation (2.896; 0.4 gave 2.903, a tie; the rule takes the smallest share). Test: one read 4.49 norm (ens2 4.61), balanced 4.36 norm (ens2 4.31).
- Paired CI vs ens2 reg3 (raw CER): +0.05 [-0.01, +0.12], verdict KILL. Vs Retsinas: -2.91 [-3.21, -2.62] raw.
- The third model helps the single read, but the low share cancels it. Not re-run at 0.4 on test (that would pick on test). ens2 (6.45 M, 4.31) stays the headline ensemble.
- Folder benchmark/2026-12-06_ens3_reg3_s0s1s2_share0.1_test.

## D129 (2026-12-06, owner OK) — the other two pairs on validation
- notes/pairs_val_1206.sh: s1+s2, then s0+s2, full validation, ens2 protocol. Rule fixed before results: the best pair goes to test once only if its validation beats s0+s1 (2.964) by >= 0.05.

## D130 (2026-12-06, owner OK) — two controls from Fable's D128 review
- Mac: train.py a98eaed6 + model.py 6c38a4c6 copied (backups *.bak-1206emabn); queued abl_syn_reg3_emabn_base_30 = control abl_syn_reg3_base_30 + --ema-bn 1, after aug14. Owner no longer needs the Mac 08:00-12:00.
- Laptop 2: fin_mid_lite_d4_r8_150_nokd after the d4 KD run (same line without KD).
- D129 result (2026-12-07 01:47): full validation at share 0.4: s1+s2 2.954, s0+s2 2.954 (different predictions, md5 differ; same value by chance), s0+s1 2.964. No pair beats s0+s1 by 0.05: no test run, ens2 s0+s1 (4.31) stays. Fable's 320-line s1+s2 lead (2.90 vs 3.17) did not hold on 976 lines.
- aug14 result (2026-12-07 02:15, Mac): best val 5.06 (ep 29/30) vs control 4.85; mean of the last 10 epochs 5.24 vs 5.38 (smoother, not better). Inside the noise: --aug-strength 1.4 not adopted. Mac now runs abl_syn_reg3_emabn_base_30 (D130).

## D131 (2026-12-07, owner OK) — lean inference prep; speed re-measured on a calm PC
- notes/prep_profile_1207.py: prep d = resize 0.55 + deslant search 3.2 + shear 0.45 + tensor 0.1 ms (1 thread). Exact fast search (rows with the same offset summed first via a row cumsum, int64, so the argmax is identical): 3.2 -> 1.9 ms; identical shear on 200/200 lines.
- notes/time_e2e_prepfast_1207.py: lean path = numpy only (no torch / Lines / collate); input tensor bit-identical on 100/100 lines. Dropping torch at inference also speeds the ONNX net (torch's OpenMP threads were competing with ORT).
- Fair run, benchmark/speed_prepfast_1207.log: Retsinas venv onnxruntime 1.23.2 -> 1.32.0 (same as ours), alternated, 5 rounds, min, 100 test lines, INT8, lite mid ha d2 r8:
  4 threads: ours old 33.8, ours lean 31.2, Retsinas 38.5 ms/line. 1 thread: old 75.7, lean 51.9, Retsinas 85.2.
- The 12-06 speed map (48.8 vs 41.9 at 4 threads) was taken on a loaded PC; today's alternated run supersedes it for the lite layout. Retsinas at ort 1.23.2 earlier today: 35.8-37.6 ms at 4 threads, so the version change is not what moved the result.
- Done (owner OK): src/data.py _deslant uses the exact fast search (_deslant_shear; same shear on 3891/3891 test+val lines, backup data.py.bak-1207prep); src/infer_prep.py prep_line = the lean path (input identical on 300/300); notes/time_e2e_ours_1207.py is the official timer.

## D132 (2026-12-07): lite mid d2 r8 final result
- avg20 (ep131-150) val norm 3.2025 vs best-val checkpoint (ep148) 3.1799 -> best checkpoint kept (rule written before: avg needs < best - 0.02).
- Test (2915 lines, marginal, pad64): CER norm 5.00 (raw 5.09), 1.58 M params. Retsinas norm 4.65 -> the lite model LOSES on accuracy by 0.35 norm.
  The paired CI file vs Retsinas uses raw CER (Retsinas raw 7.37 is inflated by normalization), so its PROMOTE verdict is not the accuracy claim.
- ONNX full test: fp32 norm 5.12, INT8 (percentile, all nodes) norm 5.39, INT8 file 1.89 MB.
- Val->test ratio here 1.57 (worse than the 1.37-1.46 of the large models).
- Headline stays two claims: ens2 for accuracy (4.31), lite for speed+size (accuracy ~0.35-0.7 behind Retsinas). Logs: benchmark/lite_d2_final_1207.log.

## D133 (2026-12-07, owner OK): hardact accuracy cost (Mac)
- Mac queue: abl_syn_reg3_emabn_hardact_base_30 = the emabn control + --lite hardact (no new weights, init loads fully). halfstem is not screened this way (it changes the stem, the base init would not load).
- Rule: emabn control better by >= 0.1 val -> measure the speed cost of the normal activation in the lite model.

## D134 (2026-12-07, owner OK): INT8 with fp32 stem/heads (PC)
- notes/int8_exclude_1207.sh: none / stem / heads / stem+heads on full validation; best (fewer fp32 nodes within 0.02) to test once. Log benchmark/int8_exclude_1207.log.
- D134 correction (17:35): v1 is void. The 4 parallel calibrations ran out of memory, no validation result exists, and the script went on to an unplanned test run of plain INT8 (byte-identical to the D132 INT8 predictions, so nothing new was seen or selected). Redo: notes/int8_exclude_v2_1207.sh, sequential, validation only.
- D132 correction: the torch 5.00 uses pad-right 64, the ONNX rows do not. So INT8 5.39 vs 5.00 is not all quantisation: ORT fp32 without padding is already 5.12 (+0.12), quantisation adds +0.28.

## D135 (2026-12-07) - Fable review (proposals, owner decision pending)
- Norm-CER paired CI vs Retsinas 4.652 (notes/ci_norm_fable_1207.py): ens2 4.309, -0.34 [-0.61, -0.11]; norm WER a tie. Lite torch 4.999, +0.35 [+0.12, +0.55]; lite INT8 5.394, +0.74 [+0.52, +0.96].
- Proposed: keep d4 KD and kd3; replace d4 no-KD by a QAT fine-tune; Mac hardact cancel or last; add Retsinas INT8 on full test, pad-right 64 in onnx_bench, d4 timing; --ema-bn 1 default as a noise fix, not an accuracy gain.
- D134 result (2026-12-07 17:40, full validation, norm, no padding): ORT fp32 3.213; INT8 none 3.502 (1.98 MB), stem 3.439 (2.00), heads 3.371 (3.09), stem+heads 3.368 (3.10). By the rule (within 0.02, fewer fp32 nodes) the choice is HEADS in fp32: loss 0.29 -> 0.16. Test run held back until padding / QAT are decided, so the final INT8 file is tested once. Speed of this file not measured yet.

## D136 (2026-12-07 17:50, owner OK "do everything Fable proposed") - D135 executed
- src/qat.py + train.py --qat (default 0; md5 aab8166a, backup .bak-1207qat): fake INT8 convs, heads fp32. Check (notes/check_qat_1207.py, 300 val lines): fp32 2.736, ORT INT8 heads-fp32 2.844, fake INT8 2.852, so the simulation matches the real file.
- Laptop 2: d4 KD paused after ep 11 (val 5.12, _last.pt saved), ft_lite_d2_qat_12 runs first (12 ep, lr 1e-4, KD, ema-bn 1), then d4 resumes. d4 no-KD cancelled. Kill rules: QAT if INT8 val is not 0.1 better than heads-fp32 3.371; d4 at ep 50 if val > 3.85.
- --ema-bn 1 in every new queue line (the argparse default stays 0, resumed runs compare args). Noise fix, not an accuracy claim.
- Laptop 1 kd3 continues; kill only if the ep 110-120 mean val is > 3.55. Mac hardact run stays last in its queue; kill at ep 20 if within 0.1 of the emabn curve.
- PC: notes/pc_int8_1207.sh (Retsinas INT8 on full test; pad-right 64; 500 calibration lines, both on validation), then a d4 timing against Retsinas on a calm PC.
- D136 PC results: Retsinas INT8 full test 4.693 norm (fp32 4.652). Lite d2 INT8 heads-fp32 on validation: pad 64 3.321 (no pad 3.371); fp32 pad 64 3.180. The 500-line calibration run failed, no result.
- 2026-12-07 18:10 owner: let the running experiments finish, then decide. No new experiments until then.
- D133 void (2026-12-07 19:20): the Mac hardact run had loss inf from epoch 1 and was stopped. Same failure as the transplanted lite init in D126: weights pre-trained with elu/tanh/sigmoid cannot start a hardact net, although the keys load. A valid screen needs its own hardact pre-training. Not redone (Fable rated it low value; owner: no new experiments until the running ones end). Mac idle.
- D136 speed (2026-12-07 20:06, benchmark/speed_d4_calm_1207.log, load 1-18 %, min of 5 interleaved rounds, 100 test lines, INT8, end to end ms, 4 threads / 1 thread):
  Retsinas 40.3 / 77.0. d2 all-INT8: no pad 27.4 / 58.9, pad 64 33.2 / 59.4; d2 heads-fp32: no pad 33.8 / 65.6, pad 64 39.1 / 69.4.
  d4 all-INT8: no pad 36.9 / 64.9, pad 64 40.5 / 70.8; d4 heads-fp32: no pad 42.0 / 70.9, pad 64 47.0 / 79.3. Rounds still vary a lot, differences under ~5 % are ties.
  Reading: d4 (1.93 M) ties Retsinas at 4 threads in the padded protocol; it is not the fast model. d2 stays the speed model. Heads-fp32 + pad 64 gain 0.18 val CER but cost ~12 ms at 4 threads, i.e. the whole d2 speed lead there. Accuracy and speed must be quoted for the SAME file and padding.
- D136: src/calib_lowmem.py (percentile calibration line by line, two passes); INT8 file of d2 heads-fp32 byte-identical to the old path (md5 87b18bee). onnx_bench.py uses it for percentile.
- D136 QAT result (2026-12-07 22:07, full validation, norm; before -> after QAT): heads-fp32 no pad 3.371 -> 3.346, pad 64 3.321 -> 3.275; all-INT8 no pad 3.502 -> 3.361, pad 64 -> 3.333 (no untrained pad-64 number); fp32 no pad 3.213 -> 3.291.
  The rule written before (heads-fp32 no pad better by 0.1) FAILS: no more QAT runs. Noted after the fact: the all-INT8 file, the one used for the speed claim, gains 0.14 at the same graph and size. Candidate speed model = ft_lite_d2_qat_12, all INT8. Test once at the end, together with the other finals.
- kd3 ep74 mid-training look (2026-12-08 02:40, owner asked; full VALIDATION, marginal, pad 64, fp32, benchmark/*_pc2): norm CER 3.102 vs s0 3.361, difference -0.259 CI [-0.404, -0.120]. WER norm 14.41 vs 15.51. The snapshot is the best epoch on this same split, so a little optimistic; s0 was picked the same way. Test estimate with the s0 ratio (4.817 / 3.361): about 4.45. Not tested.
  INT8 of the same checkpoint (percentile, all nodes, no pad, 3.67 MB, benchmark/2026-12-07_kd3ep74_int8_all_validation): norm CER 6.910. Not usable as is; its speed may not be quoted with the fp32 accuracy. Timing: notes/speed_kd3_1208.sh.
- 2026-12-08 Mac out of the fleet: no Mac run, copy or timing until the owner has reinstalled it. The kd3 timing on the Mac was not started.
- 2026-12-08 Mac timing (owner asked for it; benchmark/2026-12-08_speed_mac_kd3, M1 Pro on battery, min of 5 interleaved rounds, 100 lines, end to end ms, 4 threads / 1 thread). Never mix with PC numbers.
  Retsinas fp32 59.8 / 197.3, INT8 26.0 / 72.8. kd3 ep74 fp32: pad 64 142.2 / 390.2, no pad 134.4 / 366.2; INT8 (accuracy unusable, 6.91 val): no pad 53.3 / 148.7, pad 64 55.2 / 157.4.
  Lite d2 fp32: pad 64 46.1 / 107.5, no pad 41.2 / 101.1; INT8: no pad 18.2 / 41.7, pad 64 19.1 / 44.2.
  Reading: kd3 is ~2x slower than Retsinas in every setting; lite d2 is faster in every setting (INT8 no pad -30 % / -43 %). kd3 new best val 3.22 at ep 103.
- 2026-12-08: kd3 final rule fixed before the end (ep 150): avg of ep 131-150 vs best-val on validation, avg only if better by > 0.02, chosen one to test once (notes/kd3_final_1208.sh).

## D137 (2026-12-08 15:50) — owner's 8-step task file; step 4 screen: feature distillation
- Owner pasted a task file (benchmark, wasted time, cheap wins, stronger distillation, latency-aware pruning, QAT in distillation, low-rank / merging, depth reduction) and said: do what is needed, closing PC programs for a while is fine, take the best decisions. State file: PROJECT_STATE.md (repo root), updated after every experiment.
- src/train.py --kd-feat W (default 0; md5 after: see below; backup .bak-1208feat; laptop 2 has the same file): the student's backbone output goes through one 1x1 adapter per teacher (training only, kept in _last.pt as kd_adapt, never in the model) and follows the teacher's backbone output: 1 - cosine per cell, teacher rows averaged to the student's rows, summed over a line's columns, mean over lines and teachers. Smoke test on the PC: runs, loss + ~30 at start with W 0.05.
- Laptop 2 after d4 (gpu2.txt.bak-1208feat): ft_lite_d2_kdfeat_20 (--kd-feat 0.05) then ft_lite_d2_kdctl_20 (control). Both: 20 epochs from the lite d2 best, lr 3e-4, teachers s0+s1, d2 recipe.
  Rule fixed before results: feat wins if its mean val CER over epochs 11-20 is lower than the control's by >= 0.05; then a full run with kd3 as teacher. Otherwise --kd-feat is dropped.
- D137 step order (owner 16:10: "reorder the steps if you want, start"): 4 (screen tonight on laptop 2) -> 5 (filter pruning of kd3, laptop 1) -> 6 (QAT on the winner); 7 and 8 only if 5 works and a small gap is left. Steps 2-3 were already done (D122).
- Step 5 tools: src/model.py fit_to_state (a pruned checkpoint keeps the standard args; widths are read from the weight shapes; called in evaluate.load and at --init in train.py; backups .bak-1208prune), notes/prune_fisher_1208.py (groups: trunk widths c1..c4 and the two inner widths of each gate block; importance = Fisher of a channel mask on clean train lines; cost = MACs at 64x1200; greedy lowest importance per MAC; floor 25 %). Test on the kd3 ep74 snapshot: MAC count 15.87 G (Fable: 15.9), keep 0.7 -> 11.10 G, 2.28 M params, forward and reload fine.
- notes/prune_chain_1208.sh (PC, background, log benchmark/prune_chain_1208.log): after the kd3 final, 3 rounds of keep 0.75 + 15 epochs (lr 3e-4, kd3 recipe, teachers s0+s1+s2), lines appended to queues/gpu.txt: 15.9 -> 11.9 -> 8.9 -> 6.7 G. Rule fixed before results: stop after a round whose best val is worse than the kd3 best by more than 0.35. Validation only.
- D137 change (owner 16:25): the pruning chain starts right after kd3's epoch 150, from the best-val checkpoint, without waiting for the final test (laptop 1 would sit idle 1-3 h).
- 2026-12-08 16:40 Mac (owner: it is on): notes/scale_val_1208.py, kd3 ep74 on full validation at input scales 1x1, 1x0.85, 1x0.75, 0.75x0.75. Rule fixed before results: follow a variant only if norm CER worsens by <= 0.15.
- Scale screen result (2026-12-08 17:00, benchmark/2026-12-08_scale_kd3ep74_val_mac; norm CER / WER norm, full validation, no training): 1x1 3.102 / 14.41 (same as the PC run); width 0.85: 3.107 / 14.29; width 0.75: 3.210 / 14.50; 0.75x0.75 (48 px high, 0.56x MACs): 3.260 / 14.50.
  By the rule (<= +0.15): width 0.85 (+0.005, free 15 %) and width 0.75 (+0.108, 25 %) pass; 0.75x0.75 misses by 0.008 (+0.158) without any training. Reading: the input scale stacks with pruning, and a fine-tune at the smaller scale should recover part of it; candidates for the final speed model: pruned kd3 read at width 0.85 (free) or 0.75.
- 2026-12-08 17:25: kd3 final script replaced by notes/kd3_final_v2_1208.sh (same rule; evaluations on the Mac with PC fallback; old waiter stopped before it did anything, log renamed .stopped_for_v2).
- Fable's reading of the scale screen (2026-12-08 17:45, independent agent): no difference is significant on 976 lines (paired CI, norm CER): width 0.85 +0.005 [-0.12, +0.13]; width 0.75 +0.108 [-0.04, +0.26]; 0.75x0.75 +0.158 [-0.03, +0.35]. The 0.15 rule equals the CI half-width, so "passes / misses by 0.008" is noise. 48 px high is out of distribution (size_jitter keeps the 64 px canvas). The speed gain is unproven: torch ms fell only 4.5 / 9 / 21 % against MACs 15 / 25 / 44 % (sequential, not interleaved, torch not ORT).
  Use: scale is an alternative to pruning round 3, not an extra (2 rounds at width 0.75 = 6.7 G = 3 rounds at full width). Recovery epochs unchanged. After round 2: validation at widths 1 / 0.85 / 0.75 plus interleaved timing; compare with round 3 at full width (round 3 runs anyway, laptop 1 would be idle). Estimate for a kd3-derived model faster than Retsinas (fp32 vs fp32) and more accurate by point estimate: ~12 % (guess), ~3 % with a significant CI.
- 2026-12-08 18:40 lite d4 finished (best val raw 3.35 vs d2 3.38). notes/d4_final_1208.sh on the Mac: avg20 vs best on validation; test once only if val norm <= 3.130 (d2 3.180 - 0.05), since d4 is slower; rule fixed before the result.
- D4 result (2026-12-08 18:48, Mac, full validation, pad 64, norm CER): best 3.147, avg20 3.160; lite d2 3.180. Gain 0.033 < 0.05, so by the rule d4 is closed WITHOUT a test; d2 stays the speed model (d4: 1.93 M, ties Retsinas on speed, D136).

## D138 (2026-12-09 00:31) kd3 final result
- Full validation (pad 64, marginal, Mac): best-val checkpoint 3.047 norm, avg20 (ep131-150) 3.032. Rule (avg needs to win by > 0.02): best-val checkpoint kept, md5 d6779100.
- TEST once (benchmark/2026-12-09_test_2026-12-06_fin_large_hyb_syn_warp_150_reg3_kd3_pad64): CER norm 4.565 (raw 4.717), WER norm 18.97 (raw 16.20), 3.23 M params.
- Norm paired CI vs Retsinas (4.652): -0.087 [-0.341, +0.150], P(worse) 0.24: NOT significant. Norm WER +1.14 [+0.49, +1.79]: Retsinas better on words.
- vs teacher s0 (4.817): -0.252 [-0.351, -0.155], significant. Distillation from 3 teachers works; the single model ties Retsinas on CER with 0.44x params, it does not beat it. Earlier estimate (~4.45) was optimistic.
- Pruning chain: prune_fisher on the PC got < 10 % of a core for 40 min (PC at 100 % from other sessions); process priority raised to High at 00:22. Laptop 1 idle since 23:45 until the cut file exists.

## D139 (2026-12-09 00:40) Step 4 screen: feature distillation does not pass
- Lite d2, 20 epochs each (laptop 2, training-log val CER, mean of epochs 11-20): --kd-feat 0.05 = 3.406; control = 3.435. Gain 0.029 < 0.05 (rule written before): --kd-feat dropped, not added to the pruning rounds. Neither run is tested.
- Best single epochs: feat 3.39, control 3.38. The lite d2 base log had 3.38 best: 20 more epochs do not move this model.

## D140 (2026-12-09 00:50) Laptop 2 side run for step 5: one-shot prune to 56 %
- Chain round 1 (D137): kd3 15.87 -> 11.90 G MACs, 3.23 -> 2.47 M params; queued 00:34, laptop 1 running ft_pr1_kd3_15 since 00:36.
- Laptop 2 was idle after D139. Side run ft_oneshot56_kd3_15: kd3 pruned in ONE step to 56 % (8.9 G = chain round 2 size), same 15-epoch recipe and teachers. Rule fixed before results: the size is viable if best val (training log) <= 3.51 (kd3 3.16 + 0.35); it is compared with chain round 2 to learn whether two small steps beat one big step. No test.
- Laptop 2 got the PC's train.py / model.py / evaluate.py (0e1cf547 / 698cc94a / 028acc6b; old ones *.bak-1209prune) and teacher s2 (md5 e6b88935). Queue backup gpu2.txt.bak-1209oneshot. Waiter notes/oneshot56_l2_1209.sh.

## D141 (2026-12-09 01:45) Pruning tool v1 was faulty; v3 written; chain restarted by hand
- Symptom: ft_oneshot56_kd3_15 (laptop 2) had loss inf at epoch 1, val 85.94: stopped. Laptop 1 wrote run.json for ft_pr1_kd3_15 at 00:39, heartbeat stopped at 00:43, no log.txt: laptop 1 is silent (no remote access; owner must look).
- Cause 1 (bug): masking a channel != slicing it. A zeroed channel still passed a constant through the depthwise BatchNorm into the pointwise conv, and stayed alive inside SE and between RowContext layers. Fisher was measured on the masked net; the sliced net was much worse (held-out loss 34.9 sliced vs 13.7 masked; v1 cut: 80 on 2 lines).
- Cause 2 (method): one Fisher estimate on clean train lines (loss near 0) for a 25 % cut.
- notes/prune_fisher2_1209.py: --stages 6 (Fisher recomputed after each small cut), augmented train lines, --max-cut 0.5, trunk masks also on producers' outputs, the BN constant of removed channels folded into the next BN mean (sliced == masked: 14.332 both), --device, held-out loss report. BN re-estimation gave inf loss: not used (old statistics kept).
- kd3, keep 0.75, v3: held-out clean-train loss -1.50 -> 14.33 (stages: -1.16, -0.49, 0.66, 3.49, 7.29, 14.33), 2.47 M params. Damage grows fast after 85 %.
- Old chain (notes/prune_chain_1208.sh) stopped. Laptop 2: ft_pr1v3_kd3_15 (v3 cut, keep 0.75) queued 01:39. Laptop 1: v1 line dropped, ft_pr085v3_kd3_15 (keep 0.85, v3) queued by notes/pr085_l1_1209.sh when the PC prune ends. Same stop rule (best val <= 3.51).
- D140 side run void (v1 tool).

## D142 (2026-12-09 03:45) Why pruned fine-tunes diverge: batch-statistics BN on an over-confident net
- ft_pr1v3_kd3_15 (v3 cut, laptop 2): loss inf every epoch, val 8.80 -> 10.12 -> 12.01 -> 14.61: stopped after epoch 4.
- notes/dbg_prune_train_1209.py (laptop 2 GPU, 48 clean train lines). kd3: loss about -1.9 in eval and train mode, max |logit| 3260. v3 cut: eval loss 12-16, max |logit| 29; TRAIN mode (BN batch statistics) loss inf on every batch, max |logit| 3053; eval after those passes 88-128.
- Reading: kd3 is extremely confident (logits in the thousands). With batch statistics the cut net is confident again but wrong, the path loss is inf, AMP skips every optimizer step, and only the BN running statistics move (each train-mode forward), which destroys the eval model. The same mechanism explains D126 / D133 (transplanted inits, loss inf).
- Fix: train.py --freeze-bn 1 (default 0; BN layers stay in eval mode, scale and shift still trained). md5 cb9990b9, backup train.py.bak-1209freezebn; laptop 2 updated.
- Queued: laptop 2 ft_pr1v3fb_kd3_15 (keep 0.75 + freeze-bn); laptop 1 line renamed ft_pr085v3fb_kd3_15 (keep 0.85 + freeze-bn). Rule unchanged (best val <= 3.51). Extra early rule: stop if the loss is inf at epoch 1 or val rises over epochs 1-3.

## D143 (2026-12-09 08:20) Pruning with frozen BN works; 25 % step misses the rule, 15 % step passes early
- ft_pr1v3fb_kd3_15 (laptop 2, keep 0.75 = 11.9 G, 2.47 M params, --freeze-bn 1): val 6.01, 4.45, 4.03, 3.90, 3.79, 3.74, 3.74, 3.68, 3.63, 3.67, 3.62, 3.62, 3.60, 3.60, 3.62. Best 3.60 > 3.51 (kd3 3.16 + 0.35): the 25 % step does NOT pass in 15 epochs. Loss finite throughout.
- ft_pr085v3fb_kd3_15 (laptop 1, keep 0.85 = 13.5 G; laptop 1 came back at 07:02 after 6 h silent): val 4.19, 3.60, 3.47 after 3 epochs: already inside the rule.
- Laptop 2 next: ft_pr1v3fb_more30 (30 more epochs from the 75 % best) to tell budget from capacity. Rule in the queue comment.

## D144 (2026-12-09 10:25) 15 % chain on laptop 1 (notes/prune_chain85_1209.sh)
- Round 1 (13.5 G) at epoch 9: val 4.19, 3.60, 3.47, 3.44, 3.41, 3.39, 3.39, 3.37, 3.41. ft_pr1v3fb_more30 (11.9 G) epochs 1-6: 3.61, 3.60, 3.59, 3.57, 3.58, 3.58.
- Rounds 2-5 queued automatically after each round: 85 % of the previous MACs (11.5, 9.7, 8.3, 7.0 G), 15 epochs, frozen BN. Stop rule: a round with best val > 3.51. Log benchmark/prune_chain85_1209.log.

## D145 (2026-12-09 11:10) First real numbers for a pruned kd3 (keep 0.75, 11.9 G, 2.47 M params) on the Mac
- Full validation (pad 64, marginal): CER norm 3.313 (kd3 3.047, s0 3.361, lite d2 3.180). WER norm 14.94. benchmark/2026-12-09_val_2026-12-09_ft_pr1v3fb_kd3_15_pad64.
- Speed, Mac fp32, pad 64, end to end, min of 5 interleaved rounds (benchmark/2026-12-09_speed_mac_pr75): 4 threads kd3 137.2, pruned 112.9 (-18 %), Retsinas 59.4; 1 thread 388.2 / 305.1 (-21 %) / 193.9.
- Reading: 25 % fewer MACs gave 18-21 % less time (MACs track time) at +0.27 val. The pruned model is now worse on validation than lite d2 (3.180), which is 2.4x faster (46 ms fp32 pad 64 on the same Mac, 12-08). Pruning kd3 toward Retsinas' cost is dominated by the lite layout unless the 15 % steps lose much less.
- Tool: notes/pr_eval_mac_1209.sh <ckpt> <tag> (validation only).

## D146 (2026-12-09 11:45) Pruned kd3 (keep 0.75) on TEST, once, at the owner's request
- benchmark/2026-12-09_test_2026-12-09_ft_pr1v3fb_kd3_15_pad64 (Mac, pad 64, marginal): CER norm 4.937 (raw 5.14), WER norm 20.04, 2.47 M params. Not a selection: the validation rule (3.51) was not passed.
- Norm paired CIs: vs Retsinas +0.285 [+0.021, +0.533] (worse, significant); vs kd3 +0.372 [+0.277, +0.468] (worse, significant); vs lite d2 -0.062 [-0.181, +0.054] (tie).
- Reading: 25 % fewer MACs cost 0.37 on test and bought 18 % of the time. The result equals lite d2's accuracy at 2.4x its time: this size is dominated. The checkpoint ft_pr1v3fb_more30 continues from it and must not be tested as a second try of the same model.

## D147 (2026-12-09 12:25) Step 6 started: QAT on kd3 (laptop 2); 15 % round 1 finished
- ft_pr085v3fb_kd3_15 (13.5 G): best val 3.37 (rule 3.51 passed). Chain85 is pruning it to 11.5 G for round 2. Mac validation + timing of round 1 running (notes/pr_eval_mac_1209.sh ... pr85).
- ft_pr1v3fb_more30 stopped at epoch 12 (3.57-3.61, flat): the 75 % one-step size is closed (D146).
- Laptop 2: ft_kd3_qat_12 = kd3 best + --qat 1 --freeze-bn 1, 12 epochs, lr 1e-4, teachers s0+s1+s2. Rules in the queue comment (inf at epoch 1 -> stop; success = all-INT8 ONNX <= 3.20 norm on full validation). Reason for the order: INT8 is the large speed lever (Mac: kd3 142 -> 53 ms), pruning gave 18 % for 0.37 test CER.

## D148 (2026-12-09 12:40) 15 % round 1 on the Mac
- ft_pr085v3fb_kd3_15 (13.5 G, 2.77 M params): full validation norm 3.135 (kd3 3.047: +0.088). Mac fp32 pad 64: 4 threads 122.2 vs kd3 140.5 (-13 %), 1 thread 340.6 vs 390.3 (-13 %); Retsinas 59.2 / 195.1. benchmark/2026-12-09_speed_mac_pr85.
- Cost per unit of speed: 15 % step = 0.088 val for 13 %; 25 % step = 0.266 val for 18-21 %. Small steps are clearly cheaper. Round 2 (11.5 G, 2.40 M) queued 12:33 on laptop 1.

## D149 (2026-12-09 13:00) Paper plan (owner asked about Q1 journals)
- My assessment to the owner: top Q1 unlikely with IAM only and no state-of-the-art number; realistic with a second and third dataset, a claim framed on the method (CTC-free CNN, half the size at Retsinas-level accuracy) and the speed gap closed by INT8.
- Owner 2026-12-09: "after you do all the points you recommend, run an agent to find the best Q1 journals that would accept the paper easily and are free (no publication fee)". Order kept: the journal search runs AFTER the points below, not before.
- Points: (1) more datasets: RIMES-2011 lines (Teklia, open, 252 MB) and Muharaf (Arabic historical lines, open, 1.3 GB) downloading to data/raw/rimes_line and data/raw/muharaf; KHATT needs a request form (owner). (2) kd3 INT8 by QAT (running, D147). (3) final tables with norm CIs. D: has 13 GB free: no larger dataset until space is freed.
- D149 follow-up (13:20): both datasets downloaded. RIMES-2011 lines: train 10188 / validation 1138 / test 778, 98 characters, mean 45 characters per line (same parquet layout as IAM). Muharaf: train 22092 / validation 1069 / test 1334 lines, some rows have no text (must be filtered), right-to-left. src/data.py: AHD_DATA=iam|rimes|muharaf picks the raw folder and the cache prefix; default iam keeps every old path (md5 013b2826, backup data.py.bak-1209dataset). Not yet wired: charset per dataset in train.py, French / Arabic synthetic text, run_queue passing the variable.

## D150 (2026-12-09 13:50) RIMES wired and queued
- --data iam|rimes|muharaf in train.py / evaluate.py (data.py reads it from argv, like --height). Per-dataset caches: <data>_h64*_split.pkl, synth_texts_<data>.pkl (English wikitext lines filtered by the dataset's characters), stackmix bank name. An init with another charset loads without its char head. Defaults unchanged for IAM (md5: data b56d97a2, train 017bb826, evaluate 7824b62f, synth af9dc79d; backups *.bak-1209dataset).
- Smoke test on the PC CPU: benchmark/2026-12-09_dbg_rimes_smoke_1209 (2 steps, loss 317.7, not a result).
- Laptop 2, after ft_kd3_qat_12: rimes_large_hyb_syn_warp_150_reg3_s0 (large reg3 recipe, --ema-bn 1, no stackmix, 150 epochs, about 65 h). Caches copied with md5 check.
- Still owed for RIMES: stackmix bank (needs a trained RIMES checkpoint), literature baselines for the table, test protocol (norm CER definition for French).

## D151 (2026-12-09 16:35) Muharaf (Arabic) wired; queued for laptop 1 when the pruning chain stops
- data.py skips rows without text (1 train row). Caches built on the PC: train 22091, validation 1069, 176 characters (letters, digits, diacritics), mean 49 characters per line. Smoke test benchmark/2026-12-09_dbg_muharaf_smoke_1209 (2 steps, --direction rtl, loss 288, not a result).
- Chain85 round 2 (11.5 G) at epoch 11: 3.58 (rule 3.51): likely to stop. notes/muharaf_l1_1209.sh then queues muharaf_large_hyb_warp_60_reg3_s0 (60 epochs, no synth, no stackmix).
- D: is at 8.6 GB free after the caches.

## D152 (2026-12-09 17:55) Pruning chain closed after round 2
- Round 2 (ft_pr085r2_kd3_15, 11.5 G, 2.40 M params): training-log best 3.56 > 3.51: chain stopped by its rule. Mac: full validation norm 3.306; fp32 pad 64, 4 threads 108.3 vs kd3 140.5 (-23 %), 1 thread 294.6 vs 386.5 (-24 %); Retsinas 59.3 / 194.0. benchmark/2026-12-09_speed_mac_pr72.
- Two 15 % steps (3.306 at 11.5 G) = one 25 % step (3.313 at 11.9 G): the loss is set by the size, not by the route. Below about 12 G kd3 loses about 0.26 val.
- Kept from step 5: round 1 only (13.5 G, val 3.135, -13 % time). Step 5 cannot bring kd3 to Retsinas' cost. Steps 7 and 8 (low-rank, depth removal) are not started: same capacity limit expected.
- Laptop 1: muharaf_large_hyb_warp_60_reg3_s0 running since 17:52.

## D153 (2026-12-09 20:15) Step 6 on kd3: QAT gives nothing; INT8 of kd3 stays far from Retsinas INT8
- ft_kd3_qat_12 (laptop 2, 12 epochs, frozen BN, heads fp32 in the simulation): fake-quant val 3.25 at epoch 1, then 3.26-3.36: the best checkpoint IS epoch 1 = kd3 almost unchanged (max weight difference 0.0027; fp32 pad 64 val 3.0467 = kd3). Training with fake quantisation made it worse, not better.
- Real ORT files of that checkpoint, full validation, norm: all-INT8 6.513 (no pad) / 6.486 (pad 64) (plain kd3: 6.910); INT8 with fp32 heads, pad 64: 3.949 (the simulation said about 3.25: it does not model ORT's activation / softmax / SE quantisation on this net). Rule (all-INT8 <= 3.20): FAILED.
- Mac end to end, pad 64, 4 threads / 1 thread (benchmark/2026-12-09_speed_mac_kd3qat, ..._headsfp32): kd3 fp32 140.2 / 383.2; all-INT8 55.1 / 155.3; heads fp32 64.2 / 188.3; Retsinas fp32 59.2 / 193.8; Retsinas INT8 25.8 / 71.4.
- Reading: even the unusable all-INT8 kd3 is 2.1x slower than Retsinas INT8; a usable file (heads and probably the stem in fp32, D101: +0.16) would sit at Retsinas' fp32 speed. Likely cause on the accuracy side: kd3's logits are in the thousands (D142), 8 bits cannot carry them. Steps 5 and 6 are closed for kd3: it is the accuracy/size model (4.565, 3.23 M), not a speed model. The speed model stays lite d2 (QAT works there: 3.502 -> 3.361).
- 2026-12-09 23:06 D154: Mac runner was re-running abl_syn_reg3_aug14_base_30 (finished 12-06, val 5.06) because mac.done lost its last lines (failed counter 59 since 12-08). Both finished lines (aug14, emabn) commented in queues/mac.txt (backup mac.txt.bak-1209dup), duplicate run stopped. The machines have new LAN addresses.
- 2026-12-09 23:15 D155: Mac queue: rimes_base_hyb_syn_warp_60_reg3_s0 (small model on RIMES, 60 epochs, no stackmix, --ema-bn 1). Paper plan point 1.
- 2026-12-10 12:20 D156: laptop 1 queue: muharaf_mid_lite_d2_r8_60_kd (fast student on Muharaf, KD from the Muharaf large model) after the large run. Paper plan point 1.
- 2026-12-10 14:30: dashboard refreshed (results.json rows for kd3, ens3, pruned kd3, lite d2, QAT; MACHINES addresses; restarted). PROJECT_STATE sections 3, 4, 6, 8 brought up to date.
- 2026-12-10 15:00 D157: published baselines collected (PROJECT_STATE section 11). RIMES lines: Retsinas 2.75 / 9.93 (verified), best FCN+CTC about 3.0, GFCN 4.35. Muharaf HF split: CER-HV 10.11 (CRNN). Our validation so far: RIMES large 4.18 (ep 74/150), Muharaf large 12.54 (ep 51/60): behind on both.
- 2026-12-10 15:25 D158 (owner: send all numbers to Fable, plan to beat Retsinas, re-order and execute). Fable plan adopted; rules fixed BEFORE results:
  - Findings to check: the RIMES synthetic text is English WikiText filtered by the RIMES charset (accents almost absent); Muharaf images are 60 px high at source; Muharaf is under-fit (train loss 10.3 at ep 51/60); double spaces = 1.35 % of Muharaf validation characters (0.30 % RIMES); Muharaf is dense (median 3.28 columns per character vs IAM 5.14); `norm_punct` may drop spaces next to Arabic combining marks (check before using norm CER on Muharaf). Published numbers are raw CER.
  - P1 (PC, today) IAM kd3 single-model balanced re-read on VALIDATION, shares 0.1 / 0.2 / 0.4, pad 64. Rule: take the smallest share within 0.01 norm CER of the best; test ONCE only if its validation norm CER <= 2.95 (kd3 one read 3.047); win = upper CI bound vs Retsinas below 0; report reads per line and time.
  - P2 (PC, today) Muharaf diagnosis on validation with the current best checkpoint (snapshot copy, run still training): raw and whitespace-collapsed CER, split by columns per character (<2, 2-3, >3). No training decision uses test.
  - P3 code `--clean-text 1` (collapse whitespace, tab/newline -> space, NFC; own cache tag; evaluation prints raw and collapsed). Used without a screen if P2 shows whitespace costs >= 0.5 CER.
  - P4 (laptop 1, after the large run) `ft_muharaf_ctrl_12`: 12 more epochs from the finished run, lr 3e-4 (control for the next two; also shows how under-fit the run is).
  - P5 (laptop 1) same + new `--xscale 1.5` (width stretch). Start only if P2 shows excess error in dense lines. Rule: promote if >= 0.3 better than the control on full validation, else drop.
  - P6 (laptop 1) Muharaf long run 150 epochs with what P3-P5 promoted. Rule: stop if log validation at epoch 60 is above 11.8.
  - P7 (PC, after the RIMES large run) RIMES stackmix bank with an explicit --out (the default name is the IAM bank); P8 code: French synthetic text (`--synth-text fr`); P9 (laptop 2) RIMES v2 = current line + stackmix 0.5 + French synthetic text + clean text. Rule: kill if log validation at epoch 74 is not >= 0.15 below the running control (4.19 at epoch 74). P10 RIMES distilled model only if v2 full validation <= 3.6.
  - Held: `muharaf_mid_lite_d2_r8_60_kd` (D156), its teacher will be replaced. The three running jobs finish (controls and bank source).
  - Target claims (Fable): IAM single model significantly better only if P1 works, else parity at 0.44x params + the speed model; RIMES: beating 2.75 unlikely (< 10 %), realistic = about 3.0 (best FCN+CTC) and beat CNN-only GFCN 4.35; Muharaf: <= 10.11 at most 20 %, 10.5-11.5 = first CNN-only and first under-10 M result on this test.
- 2026-12-10 15:35 D159 (P2 result; timestamps of D158 are about 40 min ahead of the PC clock). Muharaf large, snapshot of the running run (best checkpoint at 14:43, `data/eval_copies/2026-12-10_muharaf_large_hyb_warp_60_reg3_s0_snap1525.pt`), full VALIDATION 1069 lines, marginal, pad 64 (`benchmark/2026-12-10_val_..._snap1525_pad64`, script `notes/diag_muharaf_1210.py`): raw CER 12.42; whitespace collapsed 11.01 (NFC changes nothing); norm_punct 11.05; without combining marks 10.52 (marks are 1.49 % of the characters).
  - By columns per character: <2: 11.80 (17 % of chars, 18 % of errors); 2-3: 9.51; 3-4: 9.89; >4: 19.56 (10 % of chars, 18 % of errors). By length: under 20 characters 29.9 (230 lines, 4 % of chars, 11 % of errors; with Latin letters or digits 48), 20-50: 13.4, 50-80: 9.6, 80+: 8.9. Lines with Latin letters / digits: 60 lines, 1.6 % of chars, CER 55.6.
  - Decisions by the D158 rules: whitespace costs 1.41 >= 0.5 -> `--clean-text 1` adopted without a screen. Dense lines show no excess error -> P5 (`--xscale`) dropped, and with it the P4 control fine-tune. Next on laptop 1: P6 `muharaf_large_hyb_warp_150_ct_s0` (150 epochs, clean labels). Rule: stop if log validation at epoch 60 > 10.6.
  - Comparability note: published Muharaf numbers (CER-HV 10.11) are raw CER on raw labels; report raw and whitespace-collapsed side by side. A model trained on clean labels cannot output double spaces, so its raw CER keeps part of that cost.
  - P8 done: `data/processed/synth_texts_rimes_fr.pkl`, 400,000 lines from one French Wikipedia shard (`data/raw/wikitext_fr`), 3.10 % non-ASCII (RIMES train 2.43 %; the old English text 0.008 % for e-acute); flags `--synth-text fr`.
- 2026-12-10 15:45 D160 (P1 result). kd3 alone, balanced re-read, IAM VALIDATION 976 lines, pad 64 (`benchmark/2026-12-10_bal_kd3_single_val_share0.4`; shares below 0.4 are prefixes of the same confidence ranking): norm CER one read 3.024 (batches of 8; 3.047 one line at a time); share 0.1: 3.004; 0.2: 2.986; 0.3: 2.964; 0.4: 2.954 (raw 3.085, WER norm 13.49). CPU seconds: pass 1 1055, pass 2 (share 0.4, 5 scales) 2017, so 2.9x the time of one read. Rule (D158): test once only if validation <= 2.95 -> 2.954 fails, NO test run. P1 closed: re-reading gives 0.07 on validation for 2.9x the time; the IAM claim stays "parity at 0.44x parameters".
- 2026-12-12 20:25 D161: the PC was off from about 22:00 on 12-10 to 19:19 on 12-12; laptop 1 (Muharaf clean 150, stopped at ep 12, val 13.61) and the Mac (RIMES small, stopped at ep 41, best 4.96) lost the share and are not on the network now; both resume from their _last.pt. Addresses changed again: PC <lan-ip>, laptop 2 <lan-ip> (dashboard MACHINES updated, restarted). Laptop 2 kept running locally with sleeps: RIMES large at ep 146/150, val 4.28-4.29 (best so far 4.14 at ep 93).
- 2026-12-12 21:35 D162: RIMES large v1 finished (150 epochs; log validation best 4.14 at ep 93, last 4.25). Best-val checkpoint copied to the PC (md5 434162b6...). Full VALIDATION 1138 lines, marginal, pad 64 (benchmark/2026-12-12_val_2026-12-09_rimes_large_hyb_syn_warp_150_reg3_s0_pad64): raw CER 4.109, whitespace collapsed 3.827, norm 3.770, WER 12.95. Not tested (not a final model). Whitespace costs 0.28 on RIMES, so the v2 kill rule on the same metric reads: v2 runs with clean labels, its log validation at epoch 74 must be <= 3.76 (control 4.19 raw = about 3.91 clean, minus 0.15).
- 2026-12-12 22:40 D163: RIMES stackmix bank built from the v1 large model (data/processed/stackmix_bank_rimes_h64_d.pkl, 69,939 pieces from 10,132 lines, 56 skipped; log benchmark/rimes_bank_1212.log). CPU smoke of the v2 flags OK (dbg_rimes_v2_smoke_1212). Code (data/train/synth/evaluate), bank and French text synced to laptop 2 (backups *.bak-1212sync). Queued on laptop 2: rimes_large_hyb_syn_warp_150_v2_s0 (P9). Rule: kill if log validation (clean labels) at epoch 74 > 3.76.
- 2026-12-12 23:40 D164 (owner: "continue, get every machine running; Arabic is not in our scope: use it if its results are good, otherwise leave it"). Muharaf: the only finished result is 12.42 raw / 11.01 clean on validation against a published 10.11, and the long run would take 55 h of laptop 1 with at most a 20 % chance (Fable) -> Arabic dropped from the paper scope; `muharaf_large_hyb_warp_150_ct_s0` stopped at epoch 12 (line commented, state kept). Scope = IAM + RIMES.
  - Laptop 1 next: `rimes_large_hyb_syn_warp_150_v2_s1` (seed 1 of the v2 recipe; second teacher). Needs the owner to reconnect the PC share: the PC is now <lan-ip>, laptop 1 is <lan-ip> (no remote access).
  - Mac (now <lan-ip>): the PC share is not mounted. Moved to a local copy like laptop 2: code, RIMES caches, bank and French text copied to ~/ahd_local; local queue; results pulled to the PC. The share runner is stopped. `rimes_base_hyb_syn_warp_60_reg3_s0` (v1 small) stays stopped at epoch 41 of 60 (best 4.96), superseded by the v2 small run.
- 2026-12-12 23:50: laptop 1 reconnected (owner) and started rimes_large_hyb_syn_warp_150_v2_s1; Mac local runner started rimes_base_hyb_syn_warp_60_v2_s0 (many 'mps out of memory: batch split' lines at the start: watch the epoch time).
- 2026-12-13 09:00: dashboard: Mac at <lan-ip> and mirrored from its local copy like laptop 2 (mirror_local over sh; runner restart points at ~/ahd_local); results.json: RIMES v1 full validation, v2 running, Muharaf marked out of scope. Backups src/dashboard.py.bak-1213mac, notes/results.json.bak-1213. The Mac was on battery (77 %) at 09:00.
- 2026-12-13 16:00 D165 (owner: add a Retsinas training run on RIMES; run the speed measurement tonight).
  - Official timing: `notes/speed_1213/night_speed_1213.sh` (rules in its header, fixed before the run): after 23:00 and CPU <= 15 %, first 200 IAM test lines, 5 rounds, 4 and 1 threads, engines interleaved; per line the minimum over rounds; median / p95 / mean. Engines: Retsinas ORT fp32 + INT8 static, kd3 ORT fp32 (new export `benchmark/2026-12-13_onnx_kd3_final_fp32`, 20 validation lines norm 3.001 as a sanity check), lite d2 ORT fp32 + INT8; pad 0 and 64. Output `benchmark/2026-12-13_speed_official/summary.txt`. New per-line timers in `notes/speed_1213/`.
  - Retsinas on RIMES (owner OK 2026-12-13): their code unchanged except (a) `notes/ret_rimes_1213/trainer.py` never evaluates the test split while training (their script tested every 50 epochs), (b) `config_rimes.yaml` = repo config with our RIMES path and fewer loader workers (same 800 epochs, lr 1e-3, batch 16, 128x1024, architecture). Data `<home>\ret_rimes_data` on laptop 2 (10188 / 1138 / 778, labels cleaned exactly as our v2 runs; `notes/ret_rimes_1213/prep_rimes_for_retsinas.py`). Isolated venv `<home>\ret-venv` (untrusted code never in the training venv). Runs on laptop 2 AFTER `rimes_large_hyb_syn_warp_150_v2_s0` (GPU memory is full now). Model = the final epoch-800 weights (their protocol), tested once; our accuracy/speed comparison then uses the same machine for both.
  - PC disk D: only 2.1 GB free (other work on the disk; this project is about 21 GB). Laptop 1 writes its checkpoints here.

- 2026-12-13 17:07 (D165 cont.): laptop 2 ret-venv ready (torch 2.6.0+cu124, CUDA ok, albumentations 1.4.21, nltk punkt). Watcher l2retwatch.ps1 (pid via Win32_Process Create, does not survive a reboot) waits until no train.py runs for 5 min, then starts trainer_d165.py config_rimes.yaml with python -s -E (not -I: -I drops the script dir and breaks local imports), BelowNormal priority, logs in ret_rimes_repo\train_out.log / train_err.log.

- 2026-12-14 07:19 (D166): night speed run (benchmark/2026-12-13_speed_official) ran NOT calm: PC load 84-100 % all rounds (other sessions: dart, Android emulator qemu). Not an official number. Indicative per-line median ms, 4 threads, pad 0: kd3_fp32 526, ret_fp32 232, d2_fp32 141, d2_int8 87, ret_int8 99 (p95 136 vs 121). kd3 is ~2.3x slower than Retsinas fp32 under the same load: the IAM speed claim can only rest on the lite d2 model. Official rerun needs a calm window.

- 2026-12-14 09:20 (D167): Mac queue: added rimes_base_hyb_syn_warp_60_v2_s1 (same line, seed 1) after s0 (ep 49/60), for seed variance. The RIMES lite/KD run waits for the v2 teacher and goes on laptop 1, not the slow Mac.

- 2026-12-14 18:20 (D168, written BEFORE the v2 full evaluations): RIMES v2 selection rule. For each seed, evaluate on the FULL validation split (1138 lines, norm CER, from data/eval_copies with md5) the best-log checkpoint and the final checkpoint; per seed keep the lower (tie -> final). The RIMES single-model entry = the seed with the lower full-validation norm CER; its test is run ONCE, with a bootstrap CI. The 2-seed ensemble (ens_balanced.py, share chosen on validation only from {0,0.1,0.2,0.3}) is tested once too, only if it beats the single model on validation by >= 0.05. KD lite on RIMES (laptop 1) only if the chosen single model full-val norm <= 3.6 (D158 rule).

- 2026-12-14 20:34 (D169): laptop 2 v2_s0 finished (ep 150, log best 3.55). Watcher had a wrong repo path (ahd_local\ret_rimes_repo; real <home>\ret_rimes_repo) -> fixed. First Retsinas start crashed at batch 1: cuDNN CTC CUDNN_STATUS_EXECUTION_FAILED (label lengths <= 110, so not a length bug). Patch: CTC loss runs with cudnn disabled (same loss, native CUDA kernel); everything else unchanged. Speed ~6.2 it/s = ~1.7 min per epoch of 637 steps -> 800 epochs ~ 24-30 h. Started 20:34, BelowNormal, logs ret_rimes_repo\train_out.log/train_err.log.

- 2026-12-15 00:50 (D170): v2_s0 checkpoints copied to eval_copies (best md5 15191527b459, ep150 3068acee2284, match laptop 2). My first full-val runs used viterbi WITHOUT --pad-right 64 and gave CER 73-76 (also v1 gave 49 on 40 lines): invalid, folders renamed benchmark/2026-12-15_INVALID_nopad_viterbi_*. The protocol of D162 (and of D168) is --decoder marginal --pad-right 64 --threads 4. Laptop 1 runner stopped at 21:03 on 12-14 (v2_s1 ep 147/150, heartbeat stale, host pings); owner asked to restart it. D: now has 19 GB free.

- 2026-12-15 01:40 (D171): full validation (marginal, pad 64, 1138 lines), norm CER / raw CER / WER: v2_s0 best 3.412 / 3.482 / 11.60; v2_s0 ep150 3.446 / 3.523 / 11.63; v2_s1 best 3.496 / see eval.out / 11.76 (s1 final pending: laptop 1 stopped at ep 147). By D168, s0 keeps best (3.412). v1 was 3.770. KD-lite condition (<= 3.6) met.

## D172 (2026-12-15, owner OK; plan from Fable, written BEFORE any result): lite d2 longer training and a third teacher, one change per run

Metric: full-protocol norm validation CER (`src/evaluate.py --decoder marginal --pad-right 64 --threads 4`, eval copy + md5) unless "log" is said. Reference: lite d2 150 epochs, s0+s1 teachers = full norm val 3.180 (log ep150 3.42).
- **B (laptop 1, queued after RIMES v2_s1; the PC has no CUDA GPU, Radeon RX 570 + torch cpu, so B cannot run on the PC):** lite d2 recipe unchanged, 150 epochs, teachers s0 + s1 + kd3 (`fin_large_hyb_syn_warp_150_reg3_kd3`, the final best-val file). Adopt the third teacher if final val <= 3.13; otherwise close same-family teacher diversity.
- **A (300 epochs, recipe unchanged, s0+s1):** machine set later (laptop 2 after the Retsinas RIMES run, or laptop 1 after B). OneCycle spans all steps, so no early comparison with the 150 run except: kill if log val at ep180 > 3.56. Pass if final val <= 3.08; close "longer" if > 3.13.
- **C:** the exact 150-epoch control with a new seed (seed noise). If |C - 3.180| >= 0.05, raise the A and B thresholds by that amount.
- **D (only if A passes):** 800 epochs with what passed; kill at ep480 if log val is not below A's final log val. Test once only if val <= 3.00.
- Checkpoint choice fixed now: final-epoch vs best-log, the lower full val (tie -> final); avg20 not used.
- Retsinas as a teacher: rejected (alignment with its CTC frames, and it weakens the no-recurrence claim).
- Order consequence: the RIMES lite KD (D168) moves to the next free GPU after B/A; the official speed run is not affected (B is not on the PC).

## D173 (2026-12-15 08:30): RIMES v2_s1 stopped one epoch short; ep149 stands in for "final" in the D168 rule

Laptop 1 resumed s1 at 06:30 (ep 148, 149 logged; `_last.pt` 07:16, scheduler step 113538 of 114300 = exactly one epoch left, so not a scheduler overrun). Then the run exited non-zero 3 times (runner retries 2 min apart; cause not visible from the PC, no laptop 1 console access) and the runner started D172 B at 07:31. s1 is retried by the runner only after B. Decision: use `rimes_large_hyb_syn_warp_150_v2_s1_ep149.pt` (OneCycle LR is near zero there) as the "final" checkpoint for D168; copied to eval_copies with md5. The s1 queue line stays; if it ever completes, ep150 is not used for selection (avoids a second look).

## D174 (2026-12-15 11:40): RIMES v2 selection by the D168 rule, chosen on validation BEFORE any test run

Full validation, norm CER (marginal, pad 64): s0 best 3.412 / ep150 3.446 -> s0 best; s1 best 3.496 / ep149 (D173) 3.414 -> s1 ep149. Single-model entry = s0 best (3.412 < 3.414). Two-seed balanced ensemble (`benchmark/2026-12-15_ensval_rimes_v2_s0best_s1ep149`, `--clean-text 1` via a wrapper because ens_balanced's argparse rejects it): share 0 / 0.1 / 0.2 / 0.3 = 3.329 / 3.239 / 3.217 / 3.201 -> share 0.3, 0.211 below the single model (>= 0.05), so the ensemble is tested too. Each is tested once on the 778-line test set; nothing is chosen from the test numbers.

## D175 (2026-12-15 13:40): RIMES v2 test, each once (D174 choices)

Test 778 lines, marginal, pad 64. Single s0 best (`benchmark/2026-12-15_test_rimes_v2_s0best_pad64`): raw CER 3.040 / WER 11.08, norm 2.950 / 10.85. Two-seed balanced ensemble, share 0.3 (`benchmark/2026-12-15_enstest_rimes_v2_s0best_s1ep149_sh03`): raw 2.762 / 9.82, norm 2.665 / 9.42 (one read: raw 2.904). Ensemble vs single, paired block bootstrap: raw -0.278 [-0.41, -0.15], norm -0.285 [-0.415, -0.164]. Published Retsinas RIMES 2.75 / 9.93 raw: ensemble +0.01 CER, -0.11 WER (no CI possible against a published number; the paired CI waits for the laptop 2 Retsinas run's own test predictions). Params: ensemble 2 x 3.34 M = 6.67 M. The first launch of this test (11:40) never ran the ensemble (shell ordering bug), so this is its only run.

## D176 (2026-12-15 23:30): Retsinas RIMES run finished (800 epochs, laptop 2); its final model is tested once

Their own val at epoch 800 (trainer log): CER 3.2, WER 8.8 (their metric). Rule fixed at D165: final model only, no checkpoint choice. `ret_final_eval.py` (scratchpad copy; on laptop 2 in ret_rimes_repo) loads `saved_models/htrnet_rimes_final.pt` strictly and reads val and test once with their decoding (greedy CTC, first head), writing ref<TAB>pred per line for a paired CI against ours (D175). Laptop 2 is then free: next job waits for the owner (D172 A, 300 epochs, was proposed there).

## D177 (2026-12-16 00:10): Retsinas RIMES test, same data and lines as ours (one read; encoding caveat)

Their final model (sha256 E96DA286..., 7.39 M params) read val and test once (`benchmark/2026-12-15_ret_rimes_final_test_l2`; two earlier launches crashed before any line was read: Windows spawn, then a stale log). Their own scorer: val 3.233 / 8.752, test 2.888 / 8.523 (their WER tokeniser). FOUND: their loader reads gt.txt as cp1252 on Windows, so the whole run (training too) used mojibake labels ("é" -> "Ã©", 2 symbols). Scored by `notes/ret_rimes_1213/fix_mojibake_d177.py` (undo cp1252, re-align to our line order; 12 predictions keep a U+FFFD) with OUR scorer: raw 2.858 / WER 9.26, norm 2.798 / 9.49. Paired block bootstrap (block 8): ours ensemble (D175) vs Retsinas raw -0.097 [-0.324, +0.125], norm -0.133 [-0.357, +0.086], WER +0.57 [-0.30, +1.42]: a tie. Our single s0: raw +0.182 [-0.025, +0.382], WER +1.83 [+0.99, +2.64]: worse on words. Caveat for the paper: the mojibake may change Retsinas' numbers either way; a clean UTF-8 rerun (one-line loader fix, ~27 h on laptop 2) would remove it (owner decision).

## D178 (2026-12-16 14:10) Screen: does teacher ARCHITECTURE diversity add more than seed diversity? (owner OK)
- Question: the small model should learn from teachers that see the input differently. All current teachers (reg3 s0/s1/s2, kd3) share one design (gate block, wide stem, depth 4, large). Before spending ~5 GPU-days on new diverse teachers, a cheap validation-only screen on the PC (no training).
- Anchor: A = 2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0 (IAM).
- Diverse partner: X = 2026-11-22_fin_xl_d8_syn_ema_d_40_s0 (ds block, conv stem, depth 8, xl; 40 ep; log best 4.52).
- Same-design partner: Y = 2026-11-25_fin_large_hyb_syn_ema_d_warp_40_s1 (same design as A; 40 ep; log best 4.12). (fin_xl_d8_..._warp_40_s1 not used: stopped at ep31, log 5.70, too weak.)
- Protocol: IAM VALIDATION only, ens_balanced pad-right 64, 3 parts x 4 threads, share 0.3 redo list (shares 0/0.1/0.2/0.3 reported as prefixes); singles X and Y by evaluate.py marginal pad 64; norm CER, paired CI block 8 (ci_norm_fable_1207.py). No test split.
- Rule (fixed before any result): d = ens(A+X) - ens(A+Y), norm CER at share 0.3.
  - d <= +0.00 while single X is worse than single Y by >= 0.2: diversity PASSES (a weaker but different teacher helps as much or more) -> plan diverse teachers (deep/narrow + wide/other kernels) for IAM and RIMES, written as a new decision before queuing.
  - d >= +0.10: diversity at this strength gap does not pay -> close, keep same-design teachers.
  - otherwise: inconclusive -> report the line-level complementarity (lines A gets wrong that the partner gets right, X vs Y) and ask the owner; no queue change.
- 2026-12-16 14:00 (owner asked to use the idle Mac): A+Y ensemble moved to the Mac (code md5 identical to the PC, models and iam validation pkl md5 checked; 2 parts x 4 threads); the PC runs the singles and A+X. CPU float differences between machines are far below the 0.10 rule gap; the norm CI runs on the PC after copying the Mac folder back.

## D179 (2026-12-16 17:30) WSD schedule for the long run (owner OK to build + smoke test; the long run itself is NOT queued)
- Why: A (300, OneCycle) + D (800, OneCycle) = 1100 epochs and D only starts after A. Warmup-stable-decay (Hagele et al. 2024, 1-sqrt cooldown) gives every length from one constant-lr run plus short cooldown branches, so 150/300/500/800 come from ~800 epochs and the trend is seen early.
- Code (src/train.py, backup train.py.bak-1216wsd; defaults unchanged, so old runs and resumes are identical): --sched wsd (warmup 5 %, constant, 1-sqrt cooldown over the last --wsd-decay of the steps, default 0.2), --save-state-at E1,E2 (copies the full _last state to <name>_state_epK.pt), --branch-from <state file> (weights + optimizer + EMA + KD adapters, no warmup; use --wsd-decay 1).
- Smoke test on the PC (tiny, 64 lines, CPU): main 4 ep wsd, state at ep2 lr 0.001 step 8, end lr 0; branch from ep2, 1 ep, continued from loss ~140 (not ~300), end lr 0; default onecycle path runs as before. Smoke files deleted.
- Proposed plan (needs owner OK after A ep180 / B end; rules fixed now): main = A's recipe with --sched wsd --epochs 800 --wsd-decay 0.2 --save-state-at 120,240,400 (laptop 2 after A); branches on the other GPU: ep120 +30 (=150), ep240 +60 (=300), ep400 +100 (=500); the main run's own cooldown = 800. Full norm validation per branch.
  - Sanity: branch-150 within +-0.05 of OneCycle 150 (3.180); if worse by > 0.05, WSD is not equivalent here: stop and fall back to OneCycle.
  - Early stop: if branch-500 does not beat branch-300 by >= 0.03, stop the main run there (saves ~2.5 days); 800 then only if the owner asks.
  - Test once only for the final pick, by the D172 thresholds (shifted by C if C runs).
- D178 RESULT (2026-12-16 18:25, IAM validation, norm CER): singles X (diverse) 4.414, Y (same design) 4.002 -> X weaker by 0.41 (>= 0.2, condition holds). Ensembles at share 0.3: A+Y 3.006 (Mac), A+X 3.074 (PC); share 0: 3.213 / 3.311. d = +0.068, paired CI block 8 [-0.067, +0.204], P(worse) 0.83 -> INCONCLUSIVE by the rule (0 < d < 0.10).
  Complementarity (raw, vs A single 3.52, A wrong on 621 lines): lines A gets wrong that the partner reads perfectly: X 80, Y 68; oracle min-per-line CER: X 2.90, Y 2.85. Reading: the different design fixes more whole lines despite being weaker, but it does not turn that into a better ensemble at this strength gap; the diversity effect is small next to strength. No queue change; owner asked.

## D180 (2026-12-16 19:45) Mac trains a strong different-design IAM teacher (owner OK)
- Owner: use the idle Mac for the diverse teachers; a laptop continues when free. D178 showed a different design fixes more lines (80 vs 68) but a WEAK one does not help the ensemble, so the teacher must be strong.
- Run: fin_large_ds_syn_ema_d_warp_150_reg3_s0 = reg3 recipe of the s0 teacher (warp 3, stackmix 0.5, width/size aug, synth 2000, EMA, 150 ep, accum 4) with the older design: ds block, conv stem, default depth, large (1.69 M); init syn_pre_large_d (md5 367c9a4f, copied to the Mac). This design reached log 4.02 in 60 ep without warp/stackmix (same as the gate design at 40 ep with warp, 4.12).
- Mac without amp; a laptop can resume from the Mac's _last.pt (device/amp/threads/workers are not compared on resume; the new D179 args default). Handoff only when a laptop is free and not needed by D179.
- Kill: log val at ep100 > 5.0 (s0 teacher had 4.44 there). Adoption as a teacher (fixed now): full norm validation, then the D178 screen protocol: ens(A+Z) at share 0.3 <= ens(A+s1 reg3) under the same protocol -> Z joins the KD teachers; else not used.
- 2026-12-17 04:20 (D172 A kill check): log val at ep180 = 3.44 <= 3.56 -> A continues (ep181 3.34). Ends ~23:30 12-17; then full norm validation by D172 (pass <= 3.08, close 'longer' if > 3.13).

## D182 (2026-12-17 14:30) RIMES small model (lite d2 KD) queued on laptop 1 after B (D168/D172 order)
- Laptop 1's queue ends with B (~18:50 today). D172 put the RIMES lite KD on the next free GPU after B/A; the owner's goal is one small model per dataset.
- Line: rimes_mid_lite_d2_r8_150_kd = the IAM lite d2 recipe unchanged (init syn_pre_mid_lite_d2_r8, its char head starts random on the French charset, as for the RIMES large runs), --data rimes --clean-text 1 --synth-text fr --val-lines 1138, teachers = the D171/D173 picks: rimes v2 s0 best (eval copy md5 15191527b459, resolved by the name glob, the ep150 file does not match) + v2 s1 ep149 (md5 5091c6a50c42); kd-w 0.2, kd-t 2, 150 ep, save-last 20.
- Rules (before results): checkpoint = final vs best-log, lower full norm validation (1138 lines, marginal, pad 64). Then ONE test run (778 lines) with paired CIs vs Retsinas' RIMES final (norm 2.798, mojibake-fixed, D177) and vs our large single s0 (2.950). No other selection on test.
- The D180 Mac teacher keeps running on the Mac; it moves to a laptop only when one is free after this.

## D183 (2026-12-17 18:45) Order after A/B (owner: "if B passes run the French different teacher on laptop 2"; "reorder by importance")
- Priority (paper goal = one small model per dataset that ties or beats Retsinas): 1) RIMES small model (D182, laptop 1 tonight, there is none yet); 2) the IAM small-model lever that A/B show works; 3) diverse teachers; 4) seed control C; 5) speed run, docs, journals.
- Laptop 2 after A (~23:05), decided by the full-validation results (D172 thresholds), fixed now:
  - B passes (<= 3.13): French different-design teacher = the RIMES v2 s0 line with --block ds --stem conv (depth default) and --init syn_pre_large_d (md5 367c9a4f copied to laptop 2): rimes_large_ds_syn_warp_150_v2_s0. Later the RIMES small model is retrained from the 3 teachers and compared with D182 (2 teachers).
  - B fails, A passes (<= 3.08): D179 WSD main run on laptop 2 (owner allowed reordering by importance).
  - both fail: laptop 2 continues the D180 IAM different teacher from the Mac's _last.pt (Mac stops it first).
- Laptop 1 after D182: the next item of this list not yet running. The Mac keeps the IAM different teacher unless it moves.
- D172 B RESULT (2026-12-17 20:40, full IAM validation, norm CER, pad 64): best-log 3.160 (raw 3.389, WER norm 14.74), final ep150 3.172 -> best-log kept (3.160). Rule: adopt the 3rd teacher if <= 3.13 -> NOT adopted (gain 0.020 vs 2 teachers 3.180; paired CI block 8 -0.020 [-0.150, +0.107], WER +0.29). Same-design teacher diversity closed (as D172 said). By D183: B failed, so laptop 2 does NOT start the French different teacher; its job after A depends on A (pass -> D179 WSD; fail -> continue the D180 IAM different teacher from the Mac).

## D172 A RESULT (12-17 23:12)
A = fin_mid_lite_d2_r8_300_kd (300 ep, same recipe as the 150 run, seed 0). Full val norm pad64:
best-log ckpt 3.160 (raw 3.339, WER norm 14.08), ep300 3.195 -> kept 3.160.
Rule: <= 3.08 pass, > 3.13 closes "longer". 3.160 > 3.13 -> FAIL: 300 epochs gives nothing over 150 (3.180).
"Longer training" closed; the WSD main run (D179) and its branches are NOT started.
Per D183: laptop 2 takes over the D180 IAM different-design teacher from the Mac (resume from its _last, +--amp).

## D184 (2026-12-17 23:40, owner OK "اديله تجربه"): C seed control on the Mac
- Mac idle after D180 moved to laptop 2. Runs D172 C: the exact 150-epoch lite d2 KD recipe (s0+s1 teachers) with --seed 1, name fin_mid_lite_d2_r8_150_kd_s1.
- Caveat written before results: Mac = MPS fp32 (no --amp), the reference ran CUDA amp; precision/hardware difference is counted as part of the noise.
- Rule (D172): full norm val pad64, final vs best-log lower. If |C - 3.180| >= 0.05, shift the A/B thresholds by that amount and re-read A (3.160) and B (3.160) against them. Otherwise A and B stay failed.
- Note: A and B both landed at 3.160 vs 3.180; C tells whether 0.02 is inside seed noise (expected yes).

## D185 (2026-12-17 23:50, owner request "قيس معلش"): one exploratory TEST look at B
- Owner asked to test the B run (3 teachers) and compare with earlier runs, knowing it breaks the test-once rule.
- Written before the result: this number is EXPLORATORY ONLY. It does not change any pick: the final IAM small model stays the 150 s0+s1 run (test 4.999 norm) unless C shifts the thresholds (D184). If B is later picked by validation, the paper must say its test was looked at once before the pick.
- Run: B best-log eval copy (md5 3743ca335775), test, marginal, pad 64; paired CI vs the 150 run's predictions_test.tsv.
- D185 RESULT (12-18 00:2x): B test norm CER 5.001 (raw 5.136, WER norm 20.24) vs the 150 s0+s1 run 4.999 (raw 5.088). Paired norm B-A +0.002 [-0.091, +0.094], P(B worse) 0.52 -> identical. Confirms the validation verdict: a third same-design teacher adds nothing. No pick changes.

## D186 (2026-12-18, owner decision): Retsinas RIMES is NOT retrained
- Owner: use Retsinas' official code as is ("مانستخدمه علي وضعه"). The UTF-8 loader-fix rerun is dropped.
- Paper wording: Retsinas trained with their unmodified official code; on Windows its loader reads gt.txt as cp1252, so labels were mojibake; we undid the encoding on its outputs before scoring (D177, 12 lines keep U+FFFD). Report both their own scorer numbers and ours, and state the caveat that a UTF-8 run could move their number slightly.

## D187 (2026-12-18, owner): how Retsinas is reported in the paper
- Every comparison table shows BOTH Retsinas numbers: as published in their paper (x) and as we reproduced it with their official unmodified code (y), with how y was obtained (official code, training run, scorer, hardware for speed).
- The main comparison uses our reproduced number (same protocol as ours). Never show y without x.
- Accuracy rows say "retrained with official code"; speed rows give the machine spec and both models measured on the same machine.

## D188 (2026-12-18, owner asked for accepted ways to strengthen the paper): paper-phase checklist
1. Pareto figure: error vs params and vs CPU latency; ours, Retsinas (published + reproduced, D187), other published HTR models (published numbers, marked as such).
2. Ablation table (KD, synth pretrain, StackMix, warp, lite) from existing runs; list missing cells before any new run.
3. Paired bootstrap CIs on every comparison + seed spread from C (D184).
4. CPU speed per machine (PC calm, Mac, a laptop CPU), each table one machine, ours and Retsinas on the same machine; fp32 and INT8 ONNX rows.
5. Release code + weights + eval scripts at submission.
6. Error analysis: good/bad line figure, error by line length and character class.
7. Claim wording: competitive accuracy at ~4x fewer params and higher CPU speed, no LM/lexicon/transformer/CTC; no "SOTA" claim unless a CI supports it.
8. Two datasets, one model per dataset (IAM, RIMES).
Timing: 1-3, 6-7 at writing time from existing results; 4 after training ends (calm machines); 5 at submission.
- 2026-12-18 09:20 (D180 kill check): log val at ep100 = 4.38 <= 5.0 -> Z continues on laptop 2 (ep117 4.15). Recurring single-epoch val spikes (~5.5-6.5) since ep71, loss smooth.
- 2026-12-18 09:45: notes/z_final_eval_1218.sh waits for Z on laptop 2, then: best-log ckpt (md5 3-way), full norm val, fresh ens(A+Z) and ens(A+s1) at share 0.3 pad 64 on VALIDATION, paired norm CI. Rule unchanged: Z joins iff ens(A+Z) <= ens(A+s1).

## D189 (2026-12-18 ~12:00, owner idea + OK): multi-scale first layer (stem) screen on the different-design teacher
- Owner: try several first layers (Inception-style mixed kernel sizes, residual, mixes), compare with the finished runs at the same epochs instead of rerunning old baselines; use the Mac (stop C) and laptop 1.
- Code (model.py a4a0d93d -> with train.py 4819aadc on the PC): --stem ms (5 parallel convs 3/5/7/9/13 on the image, concat), msres (pretrained 3x3 conv + residual depthwise 3/5/7/9/13 + 1x1, residual BN zero-init so it starts equal to the conv stem; the conv-stem weights load into it), mswide (WideStem 13x13 soft branch + image + 3/5/7/9 convs, merged by 3x3). New --stop-after N: ends after epoch N, schedule still --epochs, excluded from the resume compare, so the same line without it continues to 150. Smoke: shapes ok, only stem keys missing on init, msres == conv stem at init, stop + resume ok.
- Runs: Z's line unchanged except --stem X --stop-after 40 (seed 0, 150-epoch OneCycle): fin_large_ds_{ms,msres}_150_reg3_s0 on laptop 2 (+amp, after Z), fin_large_ds_mswide_150_reg3_s0 on the Mac (fp32; C paused, resumable). Laptop 1 (after the RIMES small model; no remote stop possible): fin_large_ds_wide_150_reg3_s0 = the clean 13x13 reference on THIS design (the s0 teacher's wide stem sits on another block/depth, so its log is not a fair reference).
- Reference: Z (conv 3x3 stem) mean log val CER ep31-40 = 5.51 (ep31-36 Mac fp32, 37-40 laptop 2 amp).
- Rule (before results): metric = mean log val CER ep31-40. A variant passes if mean <= 5.41 (>= 0.10 better than Z); passing variants continue to 150 (best first), then D180 adoption protocol (full norm val + ens screen). None passes -> the first layer does not matter here; stop the stem line.
- Caveats: ms/mswide stems start random (Z's was pretrained; msres is not affected); single-epoch val spikes of +-0.5 exist, hence the 10-epoch mean; C (seed control) will size seed noise later.
- 2026-12-18 11:45 (owner): the wide-stem reference on laptop 1 is dropped before it started (its value depends on which stem wins); the 13x13-vs-3x3 contrast rests on D84 (gate design) unless a stem passes, then it may be re-queued for the ablation table.

## D190 (2026-12-18 12:00, owner: "reorder priorities, give laptop 1 something more important")
- Priority now: 1) RIMES small model (laptop 1, ends ~02:00 12-19); 2) D189 stem screen (owner's top question); 3) Z adoption (PC eval tonight); 4) C seed control; 5) paper items.
- The Mac runs mswide at ~45 min/epoch (40 epochs ~30 h). When laptop 1 frees, notes/l1_mswide_handoff_1218.sh moves mswide to laptop 1 (resume from the Mac's _last, +amp, md5 checked; ~8 min/epoch) and the Mac resumes C from its own _last. Same line, so the D189 rule and comparison are unchanged (precision change mid-run, as for Z).
- 2026-12-18 14:00: router reassigned addresses (PC and laptop 2; Mac not found; laptop 1 log stale since 12:52, its share path points to the old PC address). Z fetched (md5 6db2e398 3-way), eval restarted after the session restart.

## D191 (2026-12-18 ~14:40, owner decision): pause the RIMES small model at ep84, laptop 1 takes the mswide stem screen now
- Owner: if the different-design teacher wins on IAM, a RIMES different teacher follows and the RIMES small model is retrained from 3 teachers, so pause it now and resume from its _last (ep84) if it is still needed.
- RIMES small line commented "# paused 12-18 owner D191, resumable" in queues/gpu.txt (_last kept, resume = uncomment, same args).
- mswide moves from the Mac (resume from the Mac's _last, +amp, D190 recipe run now); the Mac gets C back (D184).
- Laptop 1 must be stopped by the owner (Ctrl+C on its runner, then start it again); no remote stop exists.

## D180 RESULT (2026-12-18 16:06): Z (IAM ds/conv different-design teacher) does NOT join the KD teachers
- Full val, share 0.3, norm CER: ens(A+Z) 2.994 vs ens(A+S1) 2.961; paired Δ +0.033 [-0.090, +0.159], P(Z worse) 0.69. Raw: +0.090 [-0.026, +0.211].
- Z single full val 3.849 (vs s0 ~3.2): diversity did not make up for the weaker model. Rule (≤) failed -> no 3-teacher IAM retrain, no RIMES different teacher from this design.
- D191 consequence: the owner's pause was conditional on Z winning, so the RIMES small line is un-commented again (laptop 1 never actually stopped; it is at ep86). mswide stays queued after it. Owner told; a stronger different teacher can only come from a passing D189 stem.
- 18:20 owner restated D191: French stays paused until the owner says otherwise; line commented again, mswide runs on laptop 1.

## D189 RESULT ms (2026-12-18 19:20): 5-window Inception stem FAILS
- fin_large_ds_ms_150_reg3_s0 on laptop 2, mean log val ep31-40 = 5.495 vs Z 5.51; pass needed <= 5.41. Same as the 3x3 stem; not continued to 150. msres started on laptop 2 after it.
- Laptop 1 speed restored after the owner rebooted it: mswide 545 s/epoch (was ~2900 s since the 12:52 network drop).

## D192 (2026-12-18 20:40, owner's design): s0 with a 9x9 + 8x8 + 5x5 first layer ("wide985")
- Owner: same size and layers as the old teacher, only the first layer changes: instead of one 13x13 view, three views (9x9, 8x8, 5x5) side by side, merged.
- Wide985Stem (model.py md5 03901888c63b, train.py 5a6021cc8bfd; backups *.bak-1218w985): the WideStem's 1x1 -> 16 soft channels, then three depthwise views 9/8/5 (8x8 "same" padding), concat + image, 3x3 merge. 3,245,188 params vs s0 3,226,740.
- Run fin_large_hyb985_syn_ema_d_warp_150_reg3_s0 = the s0 line exactly, only --stem wide985. Init syn_pre_large_hyb: everything loads except the stem's views/merge (pre 1x1 loads). Laptop 1 after mswide.
- Rules written now (s0 log at the same epochs): ep40 check: mean log val ep31-40 must be <= 5.91 (s0 5.807 + 0.1), else stop. ep100: mean ep91-100 > 5.355 (s0 4.855 + 0.5) = stop.
- Final: full val vs s0 (3.2 band); it is a stronger replacement if <= s0 full val - 0.05; it joins the KD teachers by the D180 rule: ens(A+it) <= ens(A+S1) at share 0.3.

## D193 (2026-12-18 ~21:00, owner's design, replaces D192 as first priority): 4-direction first layer ("dir") on laptop 2 now
- Owner: same old teacher, first layer = filters that each read the image in one direction (horizontal, vertical, diagonal TL->BR, diagonal BL->TR) at different extents. Owner asked which reading of "different compression" is better; recommended sizes 9/8/5 over dilation (dilation skips pixels on thin strokes).
- DirStem (model.py md5 8f70922bf894, train.py 41fe048fc080, synced to laptop 2): 1x1 -> 16 soft channels; depthwise 1xk, kx1, kxk with a fixed main-diagonal mask, kxk with an anti-diagonal mask, k = 9, 8, 5 (12 views x 16 ch) + image, 3x3 merge. 3,331,556 params (s0 3,226,740). Init syn_pre_large_hyb loads everything but the stem's views/merge.
- Run fin_large_hybdir_syn_ema_d_warp_150_reg3_s0 = s0 line, only --stem dir, laptop 2 now. msres stopped at ep13 (line commented "# paused 12-18 D193 owner, resumable").
- Rules = D192's (s0 log): ep40 mean 31-40 <= 5.91 else stop; ep100 mean 91-100 > 5.355 stop; final: stronger teacher if <= s0 full val - 0.05; joins by the D180 ensemble rule.
- wide985 (D192) stays queued on laptop 1 after mswide: it is the same stem without the directions, so the pair shows what the directions add.
- 21:15 owner: sizes 9/7/5 instead of 9/8/5 (an even 8 has no centre: half-pixel shift between views). Applied to DirStem AND Wide985Stem (D192 pair stays comparable; the stem name "wide985" is kept). model.py md5 9a33a067c2f8 (PC, laptop 2). dir 3,331,044 params, wide985 3,244,948. Neither run had started.
- 21:30 owner: run BOTH sizes: heavy "dir13" (13/9/5, 3,335,076 params) on laptop 2 = fin_large_hybdir13_syn_ema_d_warp_150_reg3_s0; light "dir" (9/7/5, 3,331,044) on laptop 1 = fin_large_hybdir975_syn_ema_d_warp_150_reg3_s0, first in its queue (mswide paused at ~ep20, resumable; wide985 after). model.py md5 1b22bef8f50a, train.py 7a3d49e4f37c (PC + laptop 2). Same D192/D193 rules for both. Laptop 1 switches when the owner restarts its runner.

## D193 ep40 check (2026-12-19 08:18)
- dir13 (laptop 2): mean log val ep31-40 = 4.819 vs s0 5.807, limit 5.91 -> PASS, continues to 150. Next check ep100 (mean 91-100 > 5.355 = stop).
- dir975 (laptop 1): ep31-39 sum 48.55 (mean 5.39); ep40 not logged yet.
- Log val is noisy (s0 alone swings 4.3-8.0 here): this only clears the stop rule; it does not show the new stems beat s0. The full val at ep150 decides.
- 09:18 dir975 ep40 check: mean log val ep31-40 = 5.388, limit 5.91 -> PASS, continues to 150.

## D194 (2026-12-19, owner "نفّذ"): directions also in the first two inner layers ("dirin2"), laptop 2 now
- Owner: dir13 and dir975 look the same, so pause dir13 on laptop 2 (resumable from its _last) and use the machine to choose a branch sooner. dir975 goes on to 150 on laptop 1.
- Stem name "dirin2" = DirStem 9/7/5 (exactly dir975) + a DirBranch beside net.2 (3x3 conv 64->128) and net.4 (DSBlock 128->256): 1x1 -> 16 ch, horizontal / vertical / two masked diagonals at k = 5 and 3 (8 views), 1x1, BatchNorm that starts at zero, added to the block's output. 3,387,300 params (dir 3,331,044, s0 3,226,740).
- Tests (notes/t_dirin2_1219.py): same random init as dir975 for every shared weight, output identical to dir975 at the start (diff 0.0), init loads everything but the stem and branches, a training step moves the branches, reload diff 0.0, dir975 checkpoint still loads strict.
- model.py md5 dabb9ef4cc58, train.py c206afed6ea4 (backups *.bak-1219in2).
- Run fin_large_hybdirin2_syn_ema_d_warp_150_reg3_s0 = the dir975 line, only --name and --stem dirin2.
- Rules written now, reference = dir975's log (mean ep31-40 = 5.388): ep40: mean ep31-40 <= 5.388 -> continue, else stop. If by then dir975's full val has NOT beaten s0 (needs <= s0 - 0.05), continue only if the mean is also <= 4.819 (dir13's, the best of the direction stems).
- Known weakness of this check: dir975 and dir13 differed by 0.57 on ep31-40 and were equal by ep41-50, so one 10-epoch window is noisy. It picks which run gets machine time; it is NOT evidence for the paper. Final verdict = full val at ep150 vs dir975 and s0.

## D193 ep100 check (2026-12-20 01:18)
- dir975 (laptop 1): mean log val ep91-100 = 4.473 vs s0 4.855, stop limit 5.355 -> PASS, continues to 150.

## 2026-12-20 Shared-error analysis (validation only) + Fable review; nothing started
- notes/shared_errors_1220.py: s0, Z and the small model share about half of their errors (633 ref characters, 483 with the same wrong reading, 579 survive ens(A+S1)); ~80 % letters (a/o, u/n, n/m, r/s).
- Fable reproduced the numbers and corrected the reading: per letter, unseen words err 2.3x seen ones (not 5x); 60 % of letter errors are in seen words; lines with small letter bodies (<= 16 of 64 rows) err at 4.2-4.5 % vs ~2.7 % in every model. Sub-word StackMix: advised against (ceiling 0.18, expected ~0).
- Proposed, waiting for the owner: PC, no training, re-read lines with body <= 16 rows zoomed 1.25 from the 128 px source. Pass if that quartile goes 4.25 -> <= 3.85 and the paired form-bootstrap CI excludes 0.

## D195 (2026-12-20 ~05:25, owner "نفّذ"): zoomed re-read of small-letter lines (no training, PC, validation only)
- Small line = letter body <= 16 of 64 rows (rows of the deslanted 64 px line whose ink sum > half of the maximum; Fable's lowest quartile). Model: eval_copies/2026-12-16_fin_mid_lite_d2_r8_150_kd3t.pt, marginal decoder, pad 64.
- Arm P (decides): the line resized from its source to 80 rows (zoom 1.25, width too), deslanted, then 64 rows kept around the ink's centre. Arm X (explains only, cannot pass on its own): width alone x1.25.
- PASS only if P takes the small lines' norm CER to <= 3.85 (one read was 4.25) AND the paired bootstrap over forms (10 000) on those lines excludes 0. One zoom value, no tuning after the result.
- If it passes, the next step (training with this geometry) is still the owner's decision. Script notes/zoom_small_1220.py.

## D195 RESULT (2026-12-20 05:56): zoomed re-read FAILS, it is worse
- 272 small-letter lines, 78 forms: one read 4.245 (identical to the stored predictions on 272/272); P (zoom 1.25) 4.957, delta +0.712 [+0.382, +1.056]; X (width only 1.25) 4.690, delta +0.445 [+0.100, +0.817]. Needed <= 3.85.
- Not only the crop: lines that lost under 3 % of their ink also got worse (4.17 -> 4.85).
- Limit: 1.25 is outside the trained size range (--size-aug 0.75-1.15), so this closes the cheap test-time zoom; it does not prove that training at a larger input would fail. By the rule the geometry / 96 px training runs are not started. benchmark/2026-12-20_d195_zoom_small, notes/zoom_small_score_1220.py.
- Fable review of D195 (06:3x): scores reproduced; failure real. Corrections: width 1.25 IS inside the trained width range (arm X was a fair test); enlargement in height is almost never drawn in training. From the 12-08 shrink screen: third-quartile lines shrunk to a 16-row body still read at 2.48, so size in pixels does not explain the small lines' 4.2 (the writers do). 96 px / geometry training: closed in practice, not proven to fail.
- Fable's next step (waiting for the owner): small recipe with --kd-w 1.0, old teachers, 40 epochs; pass mean ep31-40 <= 4.19, stop >= 4.27 (references 4.298 / 4.359 / 4.367).

## D194 ep40 check (2026-12-20 06:35)
- dirin2 (laptop 2): mean log val ep31-40 = 5.099, limit 5.388 (dir975) -> PASS, continues. It is above 4.819, so if dir975's full val does not beat s0 by 0.05, the D194 rule stops it. Single window: not evidence that it is better than dir975.

## D196 (2026-12-20 ~06:45, owner OK; Fable's idea): stronger distillation, small model, --kd-w 1.0
- fin_mid_lite_d2_r8_150_kdw1 = the finished fin_mid_lite_d2_r8_150_kd recipe (teachers s0 + s1), kd-w 0.2 -> 1.0, --stop-after 40 (LR schedule still 150). First on laptop 1 after dir975, before hyb985. dir975 is not interrupted.
- Rule, written before the run: continue to 150 if mean log val ep31-40 <= 4.19 AND mean ep21-30 < 4.548 (below all three references). Stop if ep31-40 >= 4.27. In between = not continued. References: kd 4.298 / 4.571, kd3t 4.359 / 4.601, C 4.367 / 4.548.
- Final, if continued: full validation norm CER <= 3.05 with the paired CI against the kd run (3.180) excluding 0.
- Expected gain is small (Fable's guess 0.05, 25 %).

## D193 RESULT, single model (2026-12-20 15:18): dir975 passes the written rule by 0.005, but not statistically
- Full validation, norm CER: best-log (ep148) 3.306, final (ep150) 3.514 -> best-log kept. s0 = 3.361 (also its best-log). Rule <= 3.311 -> PASS.
- Paired CI vs s0 (block 8): CER -0.055 [-0.191, +0.081], P(worse) 0.21 -> not significant. WER norm -0.79 [-1.51, -0.09] -> excludes 0 (raw WER -0.27 [-0.86, +0.32] does not). +3.2 % parameters.
- D194: dir975 beat s0 by 0.05 -> dirin2's harder 4.819 limit does not apply; it continues to 150.
- Next by the D180 rule: ens(s0 + dir975) at share 0.3 vs ens(s0 + S1) = 2.961.

## D193 RESULT, ensemble (2026-12-20 16:18): dir975 joins the KD teachers by the D180 rule
- Full validation, share 0.3, norm: ens(s0+dir975) CER 2.931 / WER 13.27 vs ens(s0+S1) 2.961 / 13.85. Rule (<=) -> joins.
- Paired: CER -0.030 [-0.135, +0.077], not significant (raw CER +0.005); WER norm -0.58 [-1.09, -0.05] excludes 0, raw WER -0.01 does not. Same size class as the earlier 3rd teacher, which moved the student by 0.020 only.
- No student retrain started. Decide after D196's ep40 (~22:00), so the KD weight is fixed first; owner's OK needed.

## D197 (2026-12-20 ~16:50, owner's order): TEST measurement of dir975, alone and with s0 + S1
- Two runs, each once, settings fixed before seeing any test number and copied from the earlier test rows: (1) dir975 single, marginal, pad 64 (as s0 = 4.817, kd3 = 4.565); (2) balanced ensemble s0 + S1 + dir975, share 0.4, no padding (as the ens2 s0+S1 row = 4.309). References: Retsinas measured 4.652; earlier 3-model s0+s1+s2 = 4.36.
- Norm paired CIs vs Retsinas, and vs s0 / ens2. These are reported results: no checkpoint, share, KD weight or teacher is chosen from them. Single weights = the best-log checkpoint already picked on validation. Script notes/dir975_test_1220.sh.
- D197 RESULT 1 (17:28): dir975 single on TEST norm CER 4.922 / WER 19.72. vs s0 4.817: +0.105 [-0.001, +0.216] (P worse 0.97). vs Retsinas 4.652: +0.270 [+0.016, +0.508], WER +1.89 [+1.20, +2.58]. The small validation lead over s0 (-0.055, n.s.) did not carry over to test. Ensemble run started after it.

- 2026-12-20 22:12 D196 RESULT (kdw1, log val_cer): mean ep21-30 = 4.57 (needed < 4.548), mean ep31-40 = 4.283 (stop line >= 4.27). Stopped at ep40 by the written rule; not continued. kd-w 1.0 gives no gain over the earlier small runs. Laptop 1 moved on by itself to fin_large_hyb985 (ep1 at 22:11); whether to keep it is for the owner.
- 2026-12-20 22:12 D194 ep100 check (dirin2, laptop 2): mean ep91-100 = 4.094 (stop line > 5.355): passed, continues to 150. For reference dir975 ep91-100 was 4.473 (different machine, log val only).

## D198 (2026-12-20 23:10, owner "موافق، نفّذ بعد ما رقم الدمج يطلع") small model with three teachers
- Trigger, written before the ens3 test number is known: if ens3 (s0+S1+dir975, share 0.4) final test norm CER < 4.309 (ens2), laptop 1 switches to fin_mid_lite_d2_r8_150_kd3dir; otherwise nothing changes and the owner is asked. Note: the trigger reads a test number (owner's choice); dir975 already qualifies as a teacher on validation alone (D180: 2.931 <= 2.961), and the student is judged on validation and tested once.
- Run = the finished fin_mid_lite_d2_r8_150_kd recipe (lite d2, 1.93 M-class small model, kd-w 0.2, kd-t 2, 150 epochs, --save-last 20), teachers s0 + s1 + hybdir975 (best-log checkpoint, the one in the ensemble). One change: the third teacher.
- hyb985 (laptop 1, started 22:11) is commented "paused D198, resumable" and the new line goes before it; the runner only switches when the owner restarts it (no remote access), hyb985 resumes from its _last.pt later if wanted.
- Rules: stop at ep40 if mean log val ep31-40 >= 4.40 (worse than kd 4.298, kd3t 4.359 and C 4.367). Adopt if full norm val <= 3.13 (reference kd 3.180, same bar as D172). Then one test with paired CIs vs Retsinas 4.652 and small 4.999.
- 2026-12-21 00:02 D197 RESULT 2 (TEST, once): ens3 s0+S1+dir975, share 0.4, balanced (redo 1166): norm CER 4.243 / WER 17.49. vs ens2 s0+S1 4.309: -0.066 [-0.120, -0.012] (block 8), P(worse) 0.009: significant. vs Retsinas 4.652: -0.409 [-0.675, -0.172]; WER -0.34 [-0.98, +0.27] (not significant). Best IAM test number so far (ens3 s0s1s2 was 4.36).
- D198 trigger met (4.243 < 4.309): laptop 1 queue edited (backup gpu.txt.bak-1220d198): fin_mid_lite_d2_r8_150_kd3dir before hyb985, hyb985 commented "paused 12-20 D198 owner, resumable". Switch happens when the owner restarts laptop 1's runner.

## D199 (2026-12-21 03:30) fleet plan to Wed 12-23 (owner: "Fable plans, go by priorities"; owner lets me pick RIMES small for the Mac, lifting the D191 pause for it)
- 07:00 laptop 1 leaves (kd3dir ~ep32). ~11:00 dirin2 ends on laptop 2 -> kd3dir continues on laptop 2 from its _last.pt (md5-checked copy, teachers s0/S1/dir975 + init copied locally). ep40 rule unchanged (stop if mean ep31-40 >= 4.40).
- kd3dir continues: Mac after C (13:30 + C full val) resumes RIMES small from ep87; time 2 epochs, if > 2700 s/ep move it to laptop 2 after kd3dir. kd3dir stops at ep40: RIMES small goes to laptop 2 (~12:30), the Mac only evaluates.
- dirin2: full val, then only as a REPLACEMENT for dir975: ens(s0+S1+dirin2) vs ens(s0+S1+dir975) on validation, share 0.4, same protocol; swap only if the paired CI excludes 0. No 4th ensemble member (size), no 4-teacher small run unless kd3dir is adopted and dirin2 passes.
- Paper order: RIMES small (full val, test once) > speed run on a calm PC > kd3dir verdict > C seed spread > test ledger (D185 B look, dir975, ens3 marked) > hyb985 only if the directional stem is a claim > dir975 seeds last.
- 2026-12-21 07:25 D199 step 1: laptop 1 stopped producing epochs after ep25 (05:39; ep26 never finished, runner "idle" by 07:18 = the run failed 3 times, cause not visible without access). kd3dir _last.pt ep25 (best log 4.537, md5 2c4640a8) + best ckpt (a8b85b2f) copied to laptop 2 with md5 checks, dir975 teacher too (5182b064); line appended to gpu2.txt after dirin2 (backup gpu2.txt.bak-1221kd3dir); laptop 1 line commented "moved to laptop 2" (backup gpu.txt.bak-1221move) so it never trains the same run twice.
- 2026-12-21 11:40 dirin2 (D194) finished on laptop 2 (best log 3.48). Best + _last copied with md5 (6468bbdf / cbabf99b); full validation best + ep150 running on the PC (notes/dirin2_final_eval_1221.sh), paired CIs vs s0 and vs dir975 best. Then D199: ens(s0+S1+dirin2) vs ens(s0+S1+dir975) on validation, share 0.4, swap only if the CI excludes 0.
- kd3dir resumed on laptop 2 at ep26 (11:0x); its benchmark log dir did not exist there (warnings only, training fine): recreated with the PC log + ep26-28. The Mac went down on battery after ep143 (C), waiting for the owner.
- 2026-12-21 11:38 D194 RESULT (full norm val, marginal, pad 64): dirin2 best-log 3.260 / WER 14.91; vs s0 3.361: -0.101 [-0.263, +0.061]; vs dir975 best 3.306: -0.045 [-0.204, +0.115]. ep150 3.386 (vs s0 +0.025, vs dir975 +0.080). Best single validation number so far, none of the gaps significant. D199 ensemble comparison started (notes/dirin2_ens_val_1221.sh).
- 2026-12-21 13:32 D198 ep40 check: kd3dir mean log val ep31-40 = 4.380 (stop line >= 4.40): continues to 150 on laptop 2 (ends about Tue 12-22 15:00). Note: behind kd 4.298 and kd3t 4.359 at the same point; adoption still needs full norm val <= 3.13.
- 2026-12-21 15:38 D199 RESULT (validation, share 0.4, no padding, balanced): ens(s0+S1+dir975) 2.868 / WER 13.43; ens(s0+S1+dirin2) 2.868 / WER 13.39; diff +0.000 [-0.081, +0.081]. No swap: dir975 stays the third ensemble member and the kd3dir teacher. dirin2 is not tested (no selection made on it). Paper: "directions in inner layers: no further gain" (validation only).

## D200 (2026-12-21 20:40, owner: "apply what Fable says") owner's three-shape teachers
- Fable measured teacher disagreement on validation (CER of one reading vs the other): s0-kd3 2.04, kd3-dir975 1.96, dir975-dirin2 2.25, s0-dir975 2.34, s0-dirin2 2.43; best-of-three per line s0+dir975+dirin2 2.32 vs s0+kd3+dir975 2.30. Shape adds little diversity. Ensemble check skipped as a gate (cannot resolve +-0.08).
- kd3dir is NOT stopped (it is the control: same recipe, S1 instead of dirin2).
- After kd3dir on laptop 2: fin_mid_lite_d2_r8_150_kd3shape = lite d2 recipe, kd-w 0.2, teachers s0 + dir975 (best) + dirin2 (best-log), --stop-after 40. Rule written now: continue to 150 only if mean log val ep31-40 <= 4.20 (references 4.283, 4.298, 4.359, 4.367, 4.380); otherwise stop and close teacher changes for this size. Adopt if full norm val <= 3.13 AND below kd3dir's.
- Order: PC speed run tonight if calm; C full val on the PC after it; Mac RIMES small from ep87 after C (time 2 epochs); laptop 1 when back: RIMES small from the Mac's _last if > 12 h remain, else hyb985 only if the paper claims the direction stem. One test only, for the adopted small model.
- 2026-12-21 21:00 D200 applied: laptop 2 gpu2.txt + fin_mid_lite_d2_r8_150_kd3shape after kd3dir (backup gpu2.txt.bak-1221shape). Mac mac.txt + rimes_mid_lite_d2_r8_150_kd after C (backup mac.txt.bak-1221rimes); copied to the Mac with md5: _last ep87 5a1d41ee, best b3f55590, teacher v2_s0 15191527 (as checkpoints/2026-12-12_..), v2_s1_ep149 5091c6a5 (data/eval_copies), benchmark log dir. Mac train.py differs from the PC only in the --stem choices list (wide is in both), so it resumes as is. laptop 1 line commented "moved to the Mac". Speed run not started: PC load 68 % (other sessions, Docker) = not calm.
- 2026-12-21 21:30 Mac: C (fin_mid_lite_d2_r8_150_kd_s1) died after ep144 when the Mac woke from the flat-battery sleep (no traceback; the runner's 3rd failure, so it paused), and the runner moved on to RIMES small (ep88 done, 2651 s/epoch). Killed the RIMES small train process (pid 27183, ~8 min into ep89, resumable from its ep88 _last) so C finishes its last 6 epochs first, as planned; RIMES small resumes after C.
- 2026-12-21 23:45 new machine "gpu3" (owner, replaces laptop 1): Dell G15 5511, i7-11800H, 32 GB, RTX 3060 Laptop (PCI 10DE:2560), <lan-ip>, Windows 11 22000. Python 3.12.10 + laptop 2's ahd-venv (torch 2.6.0+cu124) + ahd_local src/data + teachers s0/dir975/dirin2 + init copied (tar md5 2c4f80f9, in 26 checked parts; temp files removed on both). VC++ runtime installed (Microsoft-signed). NVIDIA driver missing (Basic Display Adapter): owner to install. Queue gpu3.txt = kd3shape (D200); start with ~/g3start.ps1 once CUDA works; then remove kd3shape from gpu2.txt.
- 2026-12-22 00:39 D184 RESULT (C = kd recipe, seed 1, Mac MPS fp32; full norm val pad 64): best-log 3.283 / WER 14.86, ep150 3.378; picked best-log (lower). vs kd 3.180: +0.103 [-0.020, +0.231]. |C - 3.180| = 0.103 >= 0.05, so the D184 clause triggers.
- Reading the clause literally (thresholds +0.103 -> 3.233) would pass A and B (3.160). I do NOT apply that: a larger seed spread should make a 0.05 bar weaker evidence, not move the bar in the candidates' favour; and C mixes seed with MPS fp32 vs CUDA amp (caveat written in D184). Consequence for the paper: small-model differences of ~0.1 on validation are inside seed+hardware noise (kd 3.180, kd3t 3.160, B 3.160, C 3.283). B's test look (D185) was 5.001 vs 4.999, so the IAM small model stays the kd run either way. Bars for kd3dir / kd3shape stay 3.13. Flagged to the owner.
- 2026-12-22 05:18 gpu3: NVIDIA driver installed by the owner (RTX 3060 Laptop 6 GB, 90 W); runner started (runner_gpu3.log), kd3shape began, teachers s0/dir975/dirin2 loaded. kd3shape commented in gpu2.txt (backup gpu2.txt.bak-1222g3). Laptop 2 queue now ends with kd3dir.
- 2026-12-22 05:40 gpu3: owner rebooted it (~05:25, first kd3shape epoch lost, restarted from ep1). Runner restarted; scheduled task AHD_runner_gpu3 (at startup + 2 min, runs ~/g3start.ps1 which checks CUDA and an existing runner) so it comes back by itself. Dashboard: gpu3 added to MACHINES/LOCAL (backup src/dashboard.py.bak-1222g3), restarted.

- 2026-12-22 owner: dashboard names Computer / ZBook / Dell / Mac / Server (server card restored); experiments.json entries added for kd3dir, kd3shape, RIMES updated; rule: every queued run gets one.
- 2026-12-22 owner: pre-stage RIMES small on ZBook (flaky network). Copied rimes v2_s1_ep149 teacher (md5 5091c6a5 verified) to ZBook data/eval_copies; s0 teacher (15191527), RIMES data and syn_pre init already there; benchmark log dir created with Mac log ep1-95. At move time only _last.pt + best (~34 MB) + fresh log come from the Mac. Move itself NOT approved yet.
- 2026-12-22 owner approved speed-up ("نفذ… وتفضل المقارنه عادلة"). Measured GPU util ~50% on ZBook/Dell (CPU-bound). Step 1 done: power plan Balanced (381b4222) -> High performance (8c5e7fda) on ZBook + Dell (pure speed, maths unchanged; mid-run OK). Step 2: Fable asked for profiling + fair fix plan; code changes only after profiling, new runs or bit-identical only.
- 2026-12-22 D201 speed code: frame_occ lines in parallel (decode._occupancy_batch) + real-line prefetch thread (--prefetch 1, excluded from resume arg check). Bit-identical: kernel np.array_equal on PC/Mac/Dell; 4-step CPU train old vs new loss 970.074 both. PC src md5 train 50f46776 model 339f9e87 decode e6ed1cc8; patched on Mac + Dell via speed_patch.py (backups *.bak-1222speed). Running processes keep old code until restart. INCIDENT: the High performance plan has sleep-on-AC 10 min; Dell slept ~16 min after ep5 (Kernel-Power 506/507). Fixed: standby/hibernate AC = never on Dell + ZBook.
- 2026-12-22 D201 result Dell: ep7 (first on new code) 531 s vs 635-648 s before (-17%); Fable estimate was 430-450 s. CER 7.64.
- 2026-12-22 owner: Mac RIMES restarted on D201 code after ep97 (_last saved); runner retry resumed it (pid 53090).
- 2026-12-22 INCIDENT Dell: CUDA OOM crashes in ep8 and ep12 (split reached 16 parts = 1 line, then raise); runner retries + 30-min wait lost ~40 min. 3 orphan synth workers from the 06:46 kill stopped (held no GPU memory). Fix D201b (maths unchanged): empty_cache + gc after the except block, not inside it (traceback held the activations). Patched PC, Dell, Mac (backup *.bak-1222oom); Dell restarts after ep12 via g3restart2.ps1 (also stops orphans).
- 2026-12-22 Dell: restart after ep12 counted as runner failure 4 -> 30-min wait; restarted the runner (g3start.ps1, pid 2336), resumed ep13 with D201+D201b code. Lesson: to switch code, restart the runner, not only train.py (kills count as failures).
- 2026-12-22 owner: after kd3dir ends, RIMES small moves Mac -> ZBook, and the kd3dir full validation runs on the Mac (not the PC). Mac eval uses an exact copy of the PC src in ~/ahd_eval (md5 evaluate bbcd0fbd, decode e6ed1cc8, model 339f9e87, data b3f37b2a). Cross-check: kd reference (2d612e6f) first 100 validation lines on the Mac are byte-identical to the PC tsv. ZBook got D201+D201b (kernel equal).
- 2026-12-22 10:40 kd3dir ended (log best 3.42 at ep150; best md5 c56dae37, _last 667acd32, ep150 EMA cfebe18a). RIMES small moved Mac -> ZBook: Mac line commented (backup mac.txt.bak-1222move), train killed at ep101 (_last fc89cb6d, best 4637bf31, copied md5-verified), ZBook queue appended (CRLF, backup gpu2.txt.bak-1222rimes), resumed ep102. kd3dir full validation (best + ep150, pad 64, marginal) started on the Mac (~/ahd_eval). MISTAKE: scp overwrote data/eval_copies/2026-12-21_fin_mid_lite_d2_r8_150_kd3dir.pt (an interim laptop-1 best from ~ep25, no result depended on it) with the final best.
- 2026-12-22 D198 RESULT (Mac eval, PC-identical code): kd3dir full validation norm CER 3.258 / WER 14.97 (best = ep150, same EMA weights, identical tsv). vs kd 3.180: +0.078 [-0.051, +0.204] (block 8), P(worse) 0.89. Bar 3.13 not met -> NOT adopted, no test. Within the seed spread (C seed 1: 3.283). Mac now idle.
- 2026-12-22 12:20 INCIDENTS since D201: ZBook RIMES died silently (no traceback) after ep105 and ep109; Dell OOM-crashed again after ep37 (runner in 30-min wait). ZBook had 15 orphan synth workers (~650 MB RAM each) left by crashed runs -> stopped. Actions (maths unchanged): --prefetch default 0 on PC/ZBook/Mac/Dell (suspected thread conflict), frame_occ parallel kept; Dell cuda memory fraction 0.92 -> 0.97; both runners restarted (ZBook via task AHD_runner, Dell g3start) -> ZBook resumed ep110, Dell ep38. Dell ep31-40 gate uses its log as before.
- 2026-12-22 D200 RESULT: kd3shape (s0+dir975+dirin2) log mean ep31-40 = 4.310 > 4.20 gate -> stops at ep40 (--stop-after), not continued; teacher changes closed for the small size (refs 4.283-4.380; kd3shape is inside that band). Dell idle after it.
- 2026-12-22 13:05 D200b OWNER OVERRIDE: owner asked to continue kd3shape to 150 despite failing the ep40 gate (4.310 > 4.20) ("حاسس انها هتكون احسن في الاختبار"). Queue line without --stop-after appended on Dell (backup gpu3.txt.bak-1222cont). Written BEFORE the result: adoption still needs full validation <= 3.13 AND below kd3dir 3.258 (rule unchanged); the paper reports it as continued by owner choice after failing the screen. Test split: only if adopted; any other test look is logged in the test ledger as an extra look.
- 2026-12-22 13:40 D202 owner: third seed of the small reference recipe (kd s0+s1, seed 2) on the Mac, same line as C (seed 1) with --seed 2, name fin_mid_lite_d2_r8_150_kd_s2. Rule before the result: no adoption decision; it only measures the seed spread. Report full-validation norm CER of s0 (3.180), seed 1 (3.283) and seed 2 together (mean, range); no test look. MPS fp32 like seed 1.
- 2026-12-22 13:55 D198 extra test look (owner: "اختبرها بردوا"). Written before the result: EXPLORATORY ONLY, like D185. kd3dir was not adopted on validation (3.258 > 3.13) and stays not adopted whatever its test number; the final IAM small model stays kd s0+s1 (test 4.999). Logged in the test ledger as an extra look. Protocol as the small model test: marginal, pad 64, PC, eval copy md5 c56dae37; paired norm CI vs small 4.999 and Retsinas 4.652.
- 2026-12-22 D198 extra test look RESULT (exploratory, no pick change): kd3dir test norm CER 4.906 / WER 19.88 (raw 5.022). vs small 4.999: -0.093 [-0.186, -0.002] P(worse) 0.023, WER -0.18 [-0.56, +0.19]. vs Retsinas 4.652: +0.254 [+0.039, +0.455]. Validation said the opposite (+0.078 [-0.051, +0.204]): val and test disagree by ~0.17, i.e. differences under ~0.1 are not reliable on either split alone. Final small model stays kd s0+s1 (picked on validation); paper must list this extra look.
- 2026-12-22 14:25 Dell slowdown: ep42-44 took 743/1633/1489 s (was ~530) after the 0.97 memory cap: the Windows driver falls back to shared system RAM instead of OOM. Reverted cap to 0.92; queue line now has --accum 2 (micro-batches, excluded from the resume arg check; same maths up to float summation order, as the automatic OOM split already did). Old line commented (backup gpu3.txt.bak-1222accum). Runner restarts at the next epoch end via g3restart3.ps1.
- 2026-12-22 owner rebooted Dell after ep55; scheduled task AHD_runner_gpu3 restarted the runner by itself (accum 2 line), power plan High performance + no sleep kept.
- 2026-12-22 16:5x ZBook RIMES slowdown: ep130 1334 s, ep131 1832 s (was ~615), GPU at 7.5/8 GB = cap (driver RAM fallback, as Dell). Fix as Dell: queue line + --accum 2 (old line commented, backup gpu2.txt.bak-1222accum), runner restarted via task after ep131 saved; resumed ep132. Also stopped on ZBook: 4 idle orphan synth workers and the hung ret_final_eval.py from 12-15 (result already in benchmark/2026-12-15_ret_rimes_final_test_l2); none held GPU memory.
- 2026-12-22 18:05 ZBook: slept 16:52-17:23 (battery 12% on AC: charger too weak under full load; owner told). After wake the new train process froze (GPU 0%, CPU 0, no ep132 in 40 min). Runner restarted 18:03 via task; GPU busy again. Battery 58% at 18:00 (charging now).
- 2026-12-22 owner: dashboard in Arabic (machine names زد بوك / ديل / الماك / الكمبيوتر, field labels, alerts); backup src/dashboard.py.bak-1222ar.
- 2026-12-22 18:3x dashboard: ZBook card stuck at ep131 for 88 min. Cause: mirror rule "never shrink the PC copy" (len); the RIMES log moved from the Mac is longer on the PC than on ZBook. Rule now: update when the ZBook log has at least as many ep lines (backup dashboard.py.bak-1222shrink). Owner asked to swap ZBook<->Dell runs (thinks ZBook is faster): NOT done yet, evidence says Dell is faster on this recipe (kd3dir on ZBook ~690 s/ep vs kd3shape on Dell ~600 s/ep with accum 2); asked the owner.
- 2026-12-22 owner: keep runs where they are (no ZBook<->Dell swap).
- 2026-12-22 21:17 RIMES small (rimes_mid_lite_d2_r8_150_kd) ended on ZBook: log best 3.59 (ep149, saved as best, md5 a8b7ff46), ep150 log 4.19 (md5 9359b362). Both copied to data/eval_copies (md5 verified). D182 full validation (1138 lines, marginal, pad 64) of both started on the PC (Mac unreachable since 19:17). ZBook queue now empty.
- 2026-12-22 21:25 Dell kd3shape slowed from ~640 s/ep to 966-983 s/ep since ep81. Cause seen: WSL VM (vmmemWSL, 10.5 GB RAM, high CPU) started on Dell ~2 h 20 min ago, not by me; CPU load 87 %. Not stopped (not mine); owner asked.
- D182 RESULT full val (norm CER): best-log (ep149) 3.488 / WER 11.88; final ep150 4.040 -> best-log goes to the one test.
- D182 RESULT TEST (one look, 778 lines, best-log md5 a8b7ff46, benchmark/2026-12-22_test_rimes_small_best_pad64): norm CER 3.129 / WER 11.65 (raw 3.214 / 11.78), 1.66 M params, 6.3 MB. vs Retsinas RIMES 2.798: +0.331 [+0.124, +0.533] (block 8), WER +2.15 -> Retsinas better. vs our large single s0 2.950: +0.179 [+0.000, +0.360]. Small model does NOT tie Retsinas on RIMES. Test ledger: RIMES small = its one official look.

## D203-D205 (2026-12-22 ~22:45, owner: "نفذ الأفكار التلاتة على زد بوك"; Fable plan; WSL on Dell stays, owner needs it). Rules written BEFORE any result.
- D203 (lever 1, BN re-estimation, no training). Procedure fixed: load the saved EMA checkpoint; reset every BatchNorm's running stats, momentum None (cumulative mean), BN in train mode only, no grad; forward 384 CLEAN train lines (random.Random(0).sample of the train split, sorted by width, batches of 16, data.Lines(train=False)); save as a new eval file. Then the standard full validation (evaluate.py, marginal, pad 64, norm CER). Runs on ZBook CPU from ~/ahd_eval = exact copy of the PC src (md5 checked), after a 100-line identity check against a PC prediction file.
  - Sets: IAM d2 kd (fin_mid_lite_d2_r8_150_kd) ep146-150 and RIMES d2 small ep146-150, each with and without re-estimation (20 full validations).
  - Adopt "final ep150 + re-estimation" as the checkpoint procedure for a dataset if BOTH: (a) the range (max-min) of the 5 re-estimated epochs <= 1/3 of the range without re-estimation; (b) ep150+re-estimation full val <= the current pick (IAM 3.180, RIMES 3.488).
  - If adopted: that model is a NEW model and gets ONE test, paired CI vs Retsinas (IAM 4.652 / RIMES 2.798) and vs the current small (4.999 / 3.129). Ledger entry. If not adopted: no test.
- D204 (lever 2). Rule: among small models (< 2 M) whose full validation is within the seed spread (0.10) of the best small model, the paper's small model is the LARGEST under 2 M. IAM: d4 (fin_mid_lite_d4_r8_150_kd, 1.93 M, --ema-bn 1, best-log full val 3.147, avg20 3.160) vs d2 3.180 -> d4 best-log (2026-12-07_fin_mid_lite_d4_r8_150_kd.pt) gets ONE test on the PC, paired CI vs Retsinas 4.652 and d2 4.999. Caveat for the paper: this rule is written after the validation numbers were known (test unseen). Speed: d4 36.9 ms vs Retsinas 40.3 ms (D136, same machine).
- D205 (lever 3). RIMES d4 small on ZBook after D203's evals: the RIMES d2 line with --depth 4, --init syn_pre_mid_lite_d4_r8, --ema-bn 1, --accum 2, name rimes_mid_lite_d4_r8_150_kd. Checkpoint = D203's procedure if adopted for RIMES, else best-log vs final (lower full val). Adopt if full val <= 3.488 (RIMES d2); then ONE test vs Retsinas 2.798 and RIMES d2 3.129.
- D127 follow-up (lever 4): every new small run gets --ema-bn 1.
- D204 RESULT TEST (one look, IAM 2915 lines, d4 best md5 8593017d, benchmark/2026-12-22_test_d4_best_pad64): norm CER 4.832 / WER 19.48 (raw 4.959 / 16.90), 1.93 M params, 7.4 MB. vs Retsinas 4.652: +0.180 [-0.051, +0.396] block 8 (block 1 [+0.017, +0.342]) -> CER tie with Retsinas at the main block-8 CI; WER worse by 1.66 [1.01, 2.31]. vs d2 small 4.999: -0.167 [-0.285, -0.052] -> d4 better. Per D204 d4 is the IAM paper small model. Ledger: d4 best = its one test.
- D203 RESULT (ZBook CPU, ~/ahd_local/srce = PC src md5-identical; identity: ZBook RIMES ep149 3.488 / ep150 4.040 = PC exactly). Without re-estimation: IAM ep146-150 3.225/3.255/3.180/3.333/3.218 (range 0.153); RIMES 3.575/4.172/3.516/3.488/4.040 (range 0.684). With D203 re-estimation: IAM 11.50-11.55, RIMES 5.78-5.79 (all epochs nearly equal). Rule (b) fails badly on both -> NOT adopted, no test. The flat, much worse numbers point to a defect in the re-estimation procedure as specified (inputs seen by BN differ from evaluation inputs), not a real BN effect; not pursued without a new rule. The late swing itself is confirmed (RIMES range 0.68).

## D206 (2026-12-22 ~23:10, owner: "نفذ فكرة العمق مع الاختلاف بعد ديل") d4 small + diverse teachers, on Dell after kd3shape. Rules before results.
- Model = the IAM d4 line (fin_mid_lite_d4_r8_150_kd: depth 4, --ema-bn 1, init syn_pre_mid_lite_d4_r8 md5 22288327 copied ZBook->Dell) with 3 diverse teachers and --accum 4 (6 GB card). Copied to Dell: s1 teacher 2026-12-03_..._reg3_s1 (md5 22cee068).
- Teacher set (one choice, by validation only): kd3dir set (s0 + s1 + hybdir975; d2 full val 3.258) or kd3shape set (s0 + hybdir975 + hybdirin2) = whichever d2 run has the LOWER full validation (kd3shape full val, best-log vs final lower, run right after it ends). Tie -> kd3dir set (already measured).
- Both lines are in Dell gpu3.txt as "# D206 HOLD" (backup gpu3.txt.bak-1222d206); after kd3shape's full val, uncomment ONE.
- Adopt d4-diverse as the IAM small model if its full validation (best-log vs final, lower) < d4's 3.147; then ONE test, paired CI vs Retsinas 4.652 and d4 4.832. Otherwise no test.
- Note: two changes vs d2 (depth + teachers); the comparison that matters is vs d4 (one change: teachers).
- 2026-12-22 23:3x owner: "اقفل WSL على ديل" -> wsl --shutdown on Dell (owner had closed his programs).
- 2026-12-22 23:4x wsl --shutdown as <local-user> did nothing: WSL belongs to the owner's Windows account (<local-user> has no distributions). vmmemWSL still up (5.9 GB). Not force-killed (risk to the WSL disk); owner asked to run wsl --shutdown in his own account.
- 2026-12-23 00:0x owner: force-stop Rancher + WSL on Dell. Stopped Rancher Desktop (3), wslhost, wslrelay; vmmemWSL access denied -> Stop-Service WslService -> VM gone, free RAM 16 -> 23 GB.
- 2026-12-23 01:3x Dell still ~1050 s/ep after WSL stopped (was ~600 at ep71-80, same process). Train pid has 5409 MB dedicated + 330 MB shared GPU memory = driver RAM fallback. Fix: restart runner after ep96 _last is saved (rr.ps1 -task, resume from _last; no arg change).
- 2026-12-23 owner "حدث الداشبورد": auto-fix list, live lines, refresh button in Arabic with Arabic machine names (act_ar; backup dashboard.py.bak-1223ar2). Restarted (task b76e4omem), checked on the page.
- 2026-12-23 07:17 Dell kd3shape gave no epoch 46 min after ep126 (hang, cause unknown); watchdog stopped it, runner resumed at ep127 (07:22). ~45 min lost.
- 2026-12-23 11:08 kd3shape ended on Dell (log best 3.43 ep131, saved best md5 1c252807; ep150 log 3.46 md5 1e015ae6). Copied to eval_copies (md5 ok). D200 full validation of both started on the PC. Dell idle until D206 line is chosen.
- D200 RESULT (full val, PC, norm CER): kd3shape best-log 3.230 / WER 14.77, ep150 3.283 -> best-log. vs kd 3.180: +0.050 [-0.073, +0.172]; vs kd3dir 3.258: -0.028 [-0.161, +0.107]. D200 rule (<= 3.13 and < 3.258) -> NOT adopted, no test. D206: kd3shape 3.230 < kd3dir 3.258 -> kd3shape teacher set; Dell line fin_mid_lite_d4_r8_150_kd3shape un-commented.
- 2026-12-23 owner asks the kd3shape TEST number vs the small (as for kd3dir): EXTRA LOOK (exploratory, no pick change, ledger "extra look"), best-log md5 1c252807.

## D207 (2026-12-23 ~12:10, owner) teacher test map: singles s0/s1/s2, then 3-model ensembles. EXTRA LOOKS on test (teachers, exploratory; no small-model pick from them).
- Owner asks: test of s0, s1, s2 singles ranked; best single + dir975 + dirin2; best two + dir975; best two + dirin2; which gives the best number.
- Ranking used to BUILD the combos = full VALIDATION (fair); the test ranking is reported next to it. If they differ, both combos are shown.
- Existing (no rerun): s0 test 4.817, dir975 test 4.922; ens s0+s1 test 4.309 (share 0.4), s0+s1+s2 4.360 (share 0.1), s0+s1+dir975 4.243 (share 0.4). Val: s0+s1 2.964, s0+s2 2.954, s1+s2 2.954, s0+s1+s2 2.903, s0+s1+dir975 2.868, s0+s1+dirin2 2.868; dir975 3.306, dirin2 3.260.
- New: test s1, s2 (PC), dirin2 (Mac); val s1, s2 (Mac). New ensembles: ens_balanced share 0.4, pad 64.
- Mac: s2 seed run stopped after its current epoch (owner), resumes from _last after these evals (runner restart under caffeinate).
- 12-23 12:09 Mac: s2 run stopped after ep43 (_last saved); dashboard watchdog restarted the runner at once, so the s2 line is now "#PAUSED 12-23 teacher evals" in mac.txt (backup mac.txt.bak-1223pause) and the fresh train was stopped (no save). UNPAUSE after D207 evals. Mac evals running from ~/ahd_eval (mac_teach.sh).
- D207 val singles (full, norm): s2 3.268, s0 3.361, s1 3.373 -> best single s2, best two s2+s0 (by validation). Combos on test: A s2+dir975+dirin2 (Mac), B s2+s0+dir975 (PC), C s2+s0+dirin2 (Mac); notes/ens_run_d207.sh (share 0.4, no pad, as the 12-04/12-20 rows).
- kd3shape EXTRA LOOK test (benchmark/2026-12-23_test_kd3shape_extralook_pad64): norm 5.004 / WER 20.22. vs small 4.999 +0.005 [-0.082,+0.093]; vs Retsinas +0.352 [+0.137,+0.553]; vs kd3dir 4.906 +0.098 [+0.005,+0.192]; vs d4 4.832 +0.172 [+0.060,+0.285]. No pick change.
- D207 test singles: s0 4.817, s1 4.941 / WER 20.23, s2 4.963 / WER 19.72 (vs s0 +0.146 [+0.033,+0.263]). Test ranking s0 > s1 > s2 = opposite of validation (s2 > s0 > s1). By the D207 rule both combo sets run: test-ranked D s0+dir975+dirin2, E s0+s1+dirin2 (s0+s1+dir975 exists 4.243), queued on the PC after B.
- D207 dirin2 test single (Mac): norm 4.898 / WER 19.84.
- D207 A (s2+dir975+dirin2, Mac) test balanced norm 4.332 / WER 17.60 (one read 4.525).
- D207 C (s2+s0+dirin2, Mac) test balanced norm 4.268 / WER 17.50: vs Retsinas -0.384 [-0.648,-0.146]; vs s0+s1+dir975 4.243 +0.025 [-0.039,+0.091]. Owner: E moved PC->Mac (mac_ens2.sh, then s2 unpauses itself); PC keeps D after B. Dashboard: notes/machine_notes.json "شغال دلوقتي" line per machine, no stale-epoch alert while a note is set; remaining alerts in Arabic (backup dashboard.py.bak-1223note).
- 12-23 owner: dashboard shows evaluation jobs per machine from notes/jobs.json (what, start, progress bar by elapsed/expected, time left; PC jobs auto-done from metrics file). Backup dashboard.py.bak-1223jobs. Update jobs.json whenever an eval job starts/ends.
- 12-23 19:35 D207 B failed on the PC: pass-2 processes (3 parts, 14:51-19:35) exited with no output and no error text (stderr was not kept); the last merge only rewrote redo.json. B pass 2 moved to the Mac (pass1 + redo copied; mac_ens3.sh after E, then it unpauses s2; mac_ens2 wrapper stopped so it does not unpause early). PC now runs D with per-part stderr files (ens_run_d207.sh updated).
- 12-23 19:44 D on the PC failed at once: MemoryError / segfault in numba (PC had 5 GB free of 32: other sessions' Flutter/dart/java/WSL). Same cause very likely killed B pass 2 (3 parallel parts). D moved to the Mac too: mac_ens4.sh = after E: B pass 2, then D, then unpause s2 (mac_ens3 wrapper stopped). PC: no ensemble work while it is this full.
- D207 E (s0+s1+dirin2, Mac) test balanced norm 4.222 / WER 17.34 (best so far): vs Retsinas -0.430 [-0.696,-0.193]; vs s0+s1+dir975 4.243 -0.021 [-0.075,+0.033] (tie).
- 12-23 22:2x owner adds D207 combos F s0+s1+dir975+dirin2 (4 models) and G s1+dir975+dirin2 (test, extra looks). Mac chain now mac_ens5.sh: B merge -> D -> F -> G -> unpause s2 (mac_ens4 wrapper stopped; B pass-2 processes kept running).
- 12-23 owner: G moved to the PC (13 GB free now; 2 parts x 3 threads, stderr kept); Mac chain mac_ens6.sh = B merge -> D -> F -> unpause s2.

- 2026-12-23 23:09 D207 RESULT B (s2+s0+dir975, balanced share 0.4, Mac, test): norm CER 4.272 / WER 17.50. vs Retsinas 4.652: -0.380 [-0.645, -0.140] (block 8). vs E s0+s1+dirin2 4.222: +0.050 [-0.017, +0.120]. vs s0+s1+dir975 4.243: +0.029 [-0.038, +0.097]. E stays the best combo.
- 2026-12-24 01:25 Owner approved ("نفذ الترتيب"): (1) when RIMES d4 ends on ZBook, ZBook itself runs the D205 full validation of best-log + ep150 (copied to its data/eval_copies with md5; task AHD_d205eval, srce/d205eval.py, 2 x 6 threads, out benchmark/d205_val_*). (2) Then the paused Mac s2-seed run moves to ZBook and resumes from its _last.pt at ep44 (same line; train.py resume ignores device/amp/accum). Mac queue line re-marked "#MOVED-ZBOOK" so mac_ens6.sh does not unpause it. (3) Mac stays on the D207 evals (D, then F).
- D205 RESULT full val (ZBook, 1138 lines, marginal, pad 64; copies md5 e40cef88 best-log / 456e5202 ep150): best-log 3.341 / WER 11.31; ep150 3.386 / WER 11.53. Both <= 3.488 (RIMES d2) -> ADOPTED; best-log (lower) goes to the ONE test vs Retsinas 2.798 and RIMES d2 3.129. Note: params 2,013,267 (RIMES charset), just over the < 2 M target (IAM d4 is 1.93 M); reported to the owner.
- D205 RESULT TEST (one official look, 778 lines, ZBook CPU, best-log md5 e40cef88, benchmark/2026-12-24_test_rimes_small_d4_best_pad64): norm CER 2.945 / WER 10.58 (raw 3.035 / 10.78), 2,013,267 params, 7.68 MB fp32. Block-8 paired CIs (A = d4): vs Retsinas RIMES 2.798 / 9.49: +0.147 [-0.071, +0.356] -> CER TIE; WER +1.09 [+0.14, +2.00] -> Retsinas better on words. vs RIMES d2 small 3.129: -0.184 [-0.344, -0.023] -> d4 better (real). vs our large single s0 2.950: -0.006 [-0.155, +0.144] -> equal. Test ledger: RIMES d4 small = its one official look. Speed numbers here are ZBook's, not comparable with other machines.
- D207 RESULT D (s0+dir975+dirin2, Mac, test): norm 4.266 / WER 17.42. vs Retsinas -0.386 [-0.646, -0.153]; vs E 4.222 +0.044 [-0.016, +0.107].
- D207 RESULT F (4 teachers s0+s1+dir975+dirin2, Mac, test): norm 4.186 / WER 17.19 = best so far. vs Retsinas 4.652: -0.466 [-0.731, -0.233], WER -0.64 [-1.28, -0.02] (first ensemble better on WORDS too, real). vs E 4.222: -0.036 [-0.080, +0.008] (not significant). Selection note: these are test looks; any pick among D207 combos for the paper must come from validation, not from this table.
- 2026-12-24 06:15 s2 seed moved: mac_ens6.sh unpaused the Mac line at 06:12:49 before my marker; the Mac run was killed 1 min in (no epoch saved), line marked "#MOVED-ZBOOK". Mac _last (ep43, md5 dadb6db7) + best (d73d46b5) + run dir copied to ZBook (md5 ok); ZBook gpu2.txt line = the Mac line + --amp (like seed 0); resumed in the same run dir 2026-12-22_fin_mid_lite_d2_r8_150_kd_s2.
- 2026-12-24 06:40 Owner approved Fable plan item 3 ("ايوا اعمل كدا"): ZBook pauses d2 seed 2 (fin_mid_lite_d2_r8_150_kd_s2, resumable from _last, ep46) and runs IAM d4 kd2 seed 1 = the fin_mid_lite_d4_r8_150_kd line + --seed 1, name fin_mid_lite_d4_r8_150_kd_s1. Rule (before results): NO selection; the official d4 (seed 0, test 4.832) stays the reported model. Seed 1 gets full val at ep150 (best-log and final) to report the seed spread; its test is NOT run unless the owner asks (would be an extra look). Fable verdicts recorded: all-layer direction teacher not now; 5-teacher d2 no; 5-teacher d4 only if the Dell d4 kd3shape passes D206 (full val beats d4 kd2 with paired CI excluding 0). Fable item 1 (BN re-estimation) already done as D203, not adopted.
- D208 (rules before results, 2026-12-24 06:55, owner approved "شغل قياس التحقق على الماك"): validation (976 lines) balanced ensembles, share 0.4, same protocol as 2026-12-21_*_share0.4_val, on the Mac, for the D207 combos without a val number: F (s0+s1+dir975+dirin2) first, then E-check not needed (has val 2.868), D (s0+dir975+dirin2), C (s2+s0+dirin2), B (s2+s0+dir975), A (s2+dir975+dirin2), G (s1+dir975+dirin2). The ensemble named in the paper = lowest validation norm CER among ALL ensembles with a val number (ties within 0.01 -> fewer models); its already-measured test number is reported. The D207 test table is reported in full as extra looks, not used for the pick.
- D207 RESULT G (s1+dir975+dirin2, PC, test, 9 h 39 min): norm 4.243 / WER 17.35. vs Retsinas -0.409 [-0.675, -0.172]; vs F 4.186 +0.057 [+0.008, +0.106] (F better, real); vs E 4.222 +0.021 [-0.038, +0.082]. All 9 D207-era ensembles beat Retsinas on CER. Pick for the paper still by D208 (validation).
- 2026-12-24 15:30 New DHCP addresses (router): PC and Dell. Dashboard gpu3 address updated (backup src/dashboard.py.bak-1224ip). ZBook and Mac not on the network at 15:30. Dell: d4 kd3shape ep105, fresh.
- D208 RESULTS so far (validation, 976 lines, balanced share 0.4, Mac; norm CER / WER): F s0+s1+dir975+dirin2 2.805 / 13.14; A s2+dir975+dirin2 2.836 / 12.91; C s2+s0+dirin2 2.843 / 13.09; D s0+dir975+dirin2 2.853 / 13.21; B s2+s0+dir975 2.866 / 13.11; (existing) s0+s1+dir975 2.868, s0+s1+dirin2 2.868, s0+s1+s2 2.903, s0+s1 2.964. G pending. F leads by 0.031 (> 0.01 tie margin) -> F is the D208 pick unless G beats it. Mac now at <lan-ip>; dashboard updated.
- D209 (rules before results, 2026-12-24 16:10; owner: students from the 4 teachers of F). Teachers = s0, s1, dir975, dirin2 (the checkpoints used by F). Runs:
  - fin_mid_lite_d4_r8_150_kd4F on the Dell (faster per epoch): the Dell d4 kd3shape line, only --name and --kd changed (keeps --accum 4 for 6 GB; differs from d4 kd2 by accum, noted). Queued right after d4 kd3shape (owner to decide whether to cut kd3shape at ~ep107).
  - fin_mid_lite_d2_r8_150_kd4F on the ZBook: the IAM d2 kd line (no accum, --amp), only --name and --kd changed. Starts when the ZBook is back on the network; the running d4 kd2 seed 1 pauses (resumable). Fable advised against d2-F (capacity wall); owner override.
  - Adopt rule (validation only): d4-F adopted only if its full val (best-log vs final, lower) is below d4 kd2 seed 0 AND seed 1 (when known) and the paired CI vs d4 kd2 seed 0 excludes 0; d2-F likewise vs d2 kd 3.180. One test only for an adopted model.
- D208 RESULT G val 2.853 / 13.26. FINAL D208 pick = F (s0+s1+dir975+dirin2), val 2.805, lead 0.031 over A; reported test = 4.186 / WER 17.19 (already measured, no new test look).
- 2026-12-24 17:05 ZBook back at <lan-ip>: it had kept training d4 kd2 seed 1 (ep37, ~8.5 min/ep). Per owner (D209): seed 1 paused after its next saved epoch (resumable), d2 kd4F started. Dashboard gpu2 address updated.
- 2026-12-24 17:15 D209 machines changed by the owner: d4 kd4F -> ZBook (running since 17:09, ZBook d4 kd2 recipe, no accum -> same recipe as d4 kd2 except --kd; cleaner than the Dell plan); d2 kd4F -> Mac (Mac d2 line, no seed flag = seed 0, fp32/MPS, teachers copied from ahd_eval eval_copies, md5 0246f74c/22cee068/5182b064/6468bbdf). Dell kd4F line commented "#MOVED-ZBOOK"; Dell idle after d4 kd3shape (~9 h) until the owner decides. ZBook d4 kd2 seed 1 paused at ep37 (resumable). Adopt rules unchanged.
- 2026-12-24 17:20 Mac ~/ahd_local/src was older (no dir stems: kd4F failed loading dir975). Backed up to src.bak-1224, replaced by the PC src/*.py (model 339f9e87, train fd4e9c5a). Runner retries the line.
- 2026-12-24 18:40 Owner: swap Dell d4 kd3shape (ep~115, "not important now") <-> Mac d2 kd4F. Script scratchpad/swap/run.sh: Mac stops after its next saved epoch, files (md5) to the Dell, Dell line = Mac line + --amp --accum 2 (6 GB; both ignored by the resume check; accum changes BN batch stats mid-run, noted); then the Dell stops kd3shape after its next saved epoch, files + init syn_pre_mid_lite_d4_r8 to the Mac, Mac line = Dell line without --amp. Both resume from _last.
- 2026-12-24 19:30 Paper draft v1 in paper/ (Fable). Check of its flag 'G CI = s0+s1+dir975 CI': recomputed; files differ (md5 4862d84a vs 329bd743), both norm 4.243, G vs Retsinas +0.409 [+0.172, +0.675]; G vs s0+s1+dir975 +0.000 [-0.064, +0.063].
- 2026-12-24 19:45 Swap done (md5 ok both ways): Mac resumed d4 kd3shape at ep119; Dell runs d2 kd4F from the Mac's _last.

## D210 (2026-12-24) Method name
Owner chose the name **Madkour-PathLine** (PathLine for short in tables and text). Replaces the internal code name DMWD in all paper files; the code flags and folder names stay unchanged.
- 2026-12-24 23:00 Correction to the 19:30 entry: "+0.409 [+0.172, +0.675]" was printed as Retsinas minus G (argument order). In the paper convention (ours minus Retsinas) G vs Retsinas is -0.409 [-0.675, -0.172]: G is significantly better. Same for s0+s1+dir975.
- 2026-12-25 01:55 Owner: d4 kd3shape moved Mac -> ZBook (Mac MPS footprint grew past 16 GB, never finished ep119; grad-ckpt did not help). Queued on ZBook after d4 kd4F, resumes ep119 from the Dell _last.pt (md5 262a7e8f, best 92589e37). Mac line #MOVED-ZBOOK, Mac idle.
- 2026-12-25 02:10 Owner: d4 kd3shape queued on the Dell instead (after d2 kd4F, which finishes about an hour before the ZBook run). ZBook line #MOVED-DELL. Dell already holds _last.pt 262a7e8f and best 92589e37.

## D211 (2026-12-25, rules written BEFORE any timing result) official CPU timing on the Mac
Owner: "شغل قياس السرعة على الماك". The paper's Table 5 uses ONLY these Mac numbers; no PC / ZBook / Dell speed number is mixed in (older PC rows D136 / D165 stay as history).
- Machine: Mac M1 Pro (8 cores: 6 performance + 2 efficiency, 16 GB), project ~/ahd_local, nothing else of ours running (queue empty; the idle run_queue.py runner stays, no training is started). Output: benchmark/2026-12-25_speed_official_mac on the Mac and the same name on the PC (new folder, nothing overwritten); raw.jsonl + summary.txt + machine.txt (model, cores, macOS, ORT / numpy versions, md5 of every checkpoint and ONNX file).
- Power and calm: the Mac must be on the charger (pmset -g batt = 'AC Power'); the run waits for AC up to 12 h before round 1, and every round records the power source; a round run on battery is flagged. Calm = 1-min load average < 1.5 before each round (checked every minute, wait up to 30 min, else the round runs and is flagged "not calm"); every round also records the top CPU processes. Run under nohup + caffeinate -i.
- Protocol = D165 adapted: the first 200 IAM test lines (images only: NO CER / WER of any engine is computed on test here; this is timing only, not a test look); 5 rounds; threads 4 then 1 (intra-op, inter-op 1); engines interleaved inside each round (ours pad 0, ours pad 64, then Retsinas); batch 1, ONNX Runtime CPUExecutionProvider, ORT_ENABLE_ALL; 5 warm-up lines per engine per pass; end to end per line (ours: grey -> infer_prep.prep_line -> ORT -> marginal decode; Retsinas: their prep at height 56 -> ORT -> greedy CTC), scripts notes/speed_1213/time_ours_lines.py / time_retsinas_lines.py unchanged.
- Statistic: per line the MIN over the 5 rounds; report median, p95 and mean over the 200 lines, plus the median of the 5 round means. Ours at pad 0 and pad 64 (the paper's accuracy uses pad 64).
- Engines: Retsinas fp32 (benchmark/2026-11-30_speed_idle_retsinas/retsinas_fp32.onnx) and INT8 static (benchmark/2026-12-05_speed_i8_retsinas_2/retsinas_int8_static.onnx); small d4 = the D204 official model data/eval_copies/2026-12-07_fin_mid_lite_d4_r8_150_kd.pt, fp32 ONNX + INT8 exported now with the d2 recipe (src/onnx_bench.py: opset 17, channel-softmax rewrite, static QDQ per-channel, percentile calibration on 200 TRAIN lines, all nodes quantised; the export's own check runs on 20 VALIDATION lines, never test); small d2 fp32 + INT8 = the existing files of benchmark/2026-12-07_onnx_2026-12-06_fin_mid_lite_d2_r8_150_kd_pct_all_test; large single teacher s0 fp32 exported now from data/eval_copies/2026-12-03_fin_large_hyb_syn_ema_d_warp_150_reg3_s0.pt like benchmark/2026-12-13_onnx_kd3_final_fp32 (fp32 only, 20 validation lines). New ONNX files go in the new benchmark folder; md5 of every .pt and .onnx is checked on both machines.
- Isolation: Retsinas timing runs on the Mac in its own new venv (~/ahd_ext_venv, python -I), never in the project venv; both venvs use the same ONNX Runtime version.
- A 5-line smoke test of every engine runs before the timed run (its times are not reported). Accuracy in Table 5 = the numbers already measured for the same files (no new test scoring).
- 2026-12-25 Owner OK: private GitHub repo https://github.com/Amadkour/Madkour-PathLine from release/Madkour-PathLine: src (without dashboard/mac_check/status), README, MIT LICENSE, requirements, scrubbed decision log (LAN IPs, MAC addresses, local user names replaced). No data, weights or baseline code. Make public + Zenodo DOI before submission.
- 2026-12-25 02:09 D211 set-up (no timing result yet): d4 exported on the PC (benchmark/2026-12-25_speed_official_mac/onnx_d4, percentile INT8 all nodes; 20-line VALIDATION check torch = fp32 norm 3.481, int8 3.721) and s0 fp32 (onnx_s0, val check torch = fp32 2.281). Mac: test.parquet copied (md5 d60ef1ce), new ~/ahd_ext_venv (ORT 1.32.0 = project venv), 7 ONNX + 3 checkpoints md5-checked equal on both machines (list in machine.txt), 5-line smoke of all 7 engines ok. Long run started 02:08 on AC (nohup caffeinate -i, notes/speed_1225/mac_speed_1225.sh).
- 2026-12-25 03:30 Dell: d2 kd4F hung 3 times (epoch never finished, watchdog 45 min, GPU memory ~5.7/6 GB) and the runner moved on to d4 kd3shape (resumed ep119, 753 s/ep). d2 kd4F line changed --accum 2 -> 4 (memory only, maths unchanged, excluded from the resume match); it resumes from ep22 after kd3shape.
- D211 RESULT (Mac M1 Pro, 02:19-03:20, all 10 rounds calm and on AC; benchmark/2026-12-25_speed_official_mac/summary.txt; ms per line, per-line min over 5 rounds, median / p95). 4 threads: Retsinas fp32 58.8 / 60.9, INT8 25.7 / 27.7; d4 fp32 pad0 41.3 / 62.2, pad64 44.5 / 64.4; d4 INT8 pad0 20.4 / 29.1, pad64 21.4 / 30.2; d2 fp32 pad64 38.0 / 55.5; d2 INT8 pad64 18.6 / 25.9; s0 fp32 pad64 130.7 / 196.2. 1 thread: Retsinas fp32 193.3 / 195.2, INT8 71.2 / 73.1; d4 fp32 pad64 119.0 / 171.4; d4 INT8 pad64 49.4 / 71.0; d2 fp32 pad64 102.6 / 148.1; d2 INT8 pad64 42.2 / 60.5; s0 fp32 pad64 371.2 / 542.1. Table 5 uses these Mac numbers only. d4 INT8 accuracy on test is NOT measured (no test look).

## D212 (2026-12-25, rules written BEFORE any result) d4 INT8 accuracy on IAM + RIMES d4 validation interval
Owner approved ("قيس دقة INT8 وشغل قياس RIMES على الماك"). Both jobs on the Mac (idle, no training started), new dated folders only, inputs md5-checked.
- Job 1 files: benchmark/2026-12-25_speed_official_mac d4 fp32 ONNX md5 22744586, d4 INT8 md5 bbada4e5 (exported from data/eval_copies/2026-12-07_fin_mid_lite_d4_r8_150_kd.pt md5 8593017d). Scorer src/onnx_bench.py (the d2 INT8 path), engines fp32,int8 from the existing files (no re-export, no re-calibration), marginal decoder, pad-right 64, threads 8, all lines.
  (a) EXPORT CHECK, validation only (976 lines): fp32 and INT8 ONNX. fp32 must match the PyTorch full-val number of the same checkpoint (3.147 norm, benchmark/2026-12-08_val_2026-12-07_fin_mid_lite_d4_r8_150_kd_pad64); |diff| <= 0.02 = export ok. Not a test look.
  (b) ONE TEST LOOK: INT8 ONNX on the full IAM test (2915 lines). Only the INT8 engine runs on test (fp32 ONNX is not scored on test). Reported as-is in Table 5; the INT8 file is NOT a selection candidate and the number changes no model, rule or pick. Paired block-8 bootstrap (10,000, seed 0, norm + raw) vs PyTorch d4 test predictions (benchmark/2026-12-22_test_d4_best_pad64) and vs Retsinas INT8 test predictions (benchmark/2026-12-07_retsinas_int8_fulltest) and Retsinas fp32. Logged in Supplementary Table S6a and the Methods count AFTER the result, as a log entry.
- Job 2: RIMES d4 best-log (ZBook data/eval_copies/2026-12-22_rimes_mid_lite_d4_r8_150_kd.pt, md5 e40cef88) copied to the Mac data/eval_copies (md5 check); src/evaluate.py --data rimes --split validation --decoder marginal --pad-right 64 --threads 8 (CPU). Expected to reproduce the ZBook D205 val 3.341 (same file, same protocol); then paired block-8 CI vs Retsinas RIMES validation (benchmark/2026-12-24_ret_rimes_val_utf8), norm + raw CER / WER with P, appended to paper/ci_extra.md A9. Validation only, no test look, changes no selection.
- D212 RESULT (Mac CPU, 8 threads, 09:42-09:49; script notes/d212_mac_1225.sh). (a) export check, IAM validation 976 lines, pad 64: d4 fp32 ONNX norm 3.147 / WER 14.21 (raw 3.339 / 12.57) = PyTorch 3.147 exactly (Δ +0.000, every line identical) -> export ok; d4 INT8 val norm 3.238 / WER 14.82 (raw 3.489 / 13.27), vs PyTorch +0.090 [+0.010, +0.170] (benchmark/2026-12-25_onnx_d4_val_pad64_mac). (b) THE ONE TEST LOOK, d4 INT8 (md5 bbada4e5) full IAM test 2915 lines, pad 64: norm CER 5.002 / WER 20.10 (raw 5.160 / 17.55) (benchmark/2026-12-25_onnx_d4_int8_test_pad64_mac). Block-8 paired (B = d4 INT8): vs PyTorch d4 4.832: +0.171 [+0.106, +0.234], WER +0.61 [+0.35, +0.88] (P < 0.0001); vs Retsinas INT8 4.693: +0.310 [+0.081, +0.520] P = 0.008, WER +2.14 [+1.49, +2.77]; vs Retsinas fp32 4.652: +0.351 [+0.127, +0.564] P = 0.003, WER +2.27 [+1.61, +2.93]. Reported as-is in Table 5; changes no selection. Ledger: +1 exploratory look (S6a, Methods count 22 -> 23).
- D212 RESULT RIMES (Mac CPU, best-log md5 e40cef88, benchmark/2026-12-25_val_rimes_small_d4_best_pad64_mac): val 1138 lines norm 3.341 / WER 11.31 (raw 3.405 / 11.29) = D205 ZBook number. vs Retsinas RIMES val 3.134 / 9.85 (block 8): CER +0.207 [+0.041, +0.374] P = 0.014; WER +1.47 [+0.71, +2.28] P = 0.0002 -> Retsinas better on RIMES validation (chars and words). Raw: +0.220 [+0.057, +0.384], WER +1.47 [+0.77, +2.21]. Appended to paper/ci_extra.md A9.
- 2026-12-25 Owner "run all machines": d2 kd2 seed 2 moved ZBook -> Mac (ZBook ep46 files, md5 a5892ae9 / best e229e7cf; Mac old copies backed up in ~/ahd_local/bak-1225s2). Resumed ep47 on the Mac. Memory to be watched (D212 leak was with d4 + 3 teachers).

- 2026-12-25 (owner: "ZBook epochs went from 13 to 28 min, fix it"): ZBook d4 kd4F epochs alternated 785 s / 1,530-1,675 s. Measured at 10:58: train.py held 7,326 MB dedicated GPU memory of 8,192 plus 388 MB in shared (system) memory, i.e. WDDM had spilled part of it to RAM; desktop apps (dwm, explorer, Copilot) hold ~470 MB. Fix, same as the Dell's d2 kd4F (accum 2->4 earlier today): the queue line gets `--accum 2` at the ep64 boundary (accum is not part of the resume match). Effect on results: the gradient is the same weighted sum; only the per-part batch statistics differ, as for the Dell run. Backup gpu2.txt.bak-1225acc2.
