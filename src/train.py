"""Train DMWD or the CTC baseline.

python src/train.py --name NAME [--size tiny|base]
       [--grid g9|g5|h3] [--no-carry] [--lines N] [--epochs E]
       [--device cpu|mps] [--threads 10] [--seed 0]
Writes checkpoints/NAME.pt and benchmark/<date>_NAME/ (run.json, log.txt,
metrics). Never overwrites an existing benchmark folder.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import evaluate as E
import model as M


def file_hashes():
    src = os.path.dirname(os.path.abspath(__file__))
    return {f: hashlib.sha1(open(os.path.join(src, f), "rb").read()).hexdigest()[:12]
            for f in sorted(os.listdir(src)) if f.endswith(".py")}


def safe_save(obj, path, tries=6):
    """Write to a temp file, then rename. A file locked by another machine
    reading it (SMB share) must never kill a training run (D24)."""
    tmp = path + ".tmp"
    for k in range(tries):
        try:
            torch.save(obj, tmp)
            os.replace(tmp, path)
            return True
        except OSError as e:
            print(f"warning: save {os.path.basename(path)} failed ({e}), "
                  f"retry {k + 1}/{tries}", flush=True)
            time.sleep(10)
    return False


def retry(fn, what, tries=12):
    """Any share read / write: a short SMB drop must not kill a run (D25)."""
    for k in range(tries):
        try:
            return fn()
        except OSError as e:
            print(f"warning: {what} failed ({e}), retry {k + 1}/{tries}", flush=True)
            time.sleep(10)
    return None


def append(path, text):
    def w():
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    retry(w, f"write {os.path.basename(path)}")


def write_json(obj, path):
    def w():
        with open(path, "w") as f:
            json.dump(obj, f, indent=1)
    retry(w, f"write {os.path.basename(path)}")


def new_run_dir(name):
    base = f"{D.ROOT}/benchmark/{datetime.date.today():%Y-%m-%d}_{name}"
    out, k = base, 1
    while os.path.exists(out):
        k += 1
        out = f"{base}_{k}"
    os.makedirs(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dmwd"], default="dmwd")
    p.add_argument("--name", required=True)
    p.add_argument("--size", default="tiny")
    p.add_argument("--grid", default="g9")
    p.add_argument("--no-carry", dest="carry", action="store_false")
    p.add_argument("--shortcut", type=float, default=0.0)
    p.add_argument("--aux", type=float, default=0.0,
                   help="D103: path loss on the c3 stage too, this weight; training only")
    p.add_argument("--direction", default="ltr")
    p.add_argument("--lines", type=int, default=0)
    p.add_argument("--val-lines", type=int, default=200)
    p.add_argument("--val-split", default="validation")
    p.add_argument("--no-aug", dest="aug", action="store_false")
    p.add_argument("--freeze-bn", type=int, default=0, help="D142: 1 = BatchNorm layers stay in eval mode (running statistics fixed, scale/shift still trained). Needed to fine-tune a pruned net: with batch statistics its loss is inf")
    p.add_argument("--ema-bn", type=int, default=0, help="D127: EMA the BN running stats too (default 0 keeps the old copy, so resumed runs are unchanged)")
    p.add_argument("--qat", type=int, default=0, help="D136: 1 = fake INT8 convs (src/qat.py, heads stay fp32); fine-tune with --init")
    p.add_argument("--stop-after", type=int, default=0,
                   help="D189: end the run after this epoch (LR schedule still spans --epochs); _last.pt lets the same line without it continue")
    p.add_argument("--save-last", type=int, default=0,
                   help="D126: also keep the eval weights of each of the last N epochs (<name>_epK.pt) for checkpoint averaging")
    p.add_argument("--sched", default="onecycle", choices=["onecycle", "wsd"],
                   help="D179: wsd = warmup 5 %%, constant lr, then a 1-sqrt cooldown over the last --wsd-decay of the steps")
    p.add_argument("--wsd-decay", type=float, default=0.2,
                   help="D179: fraction of the steps used by the wsd cooldown (1 = the whole run, for a branch)")
    p.add_argument("--save-state-at", default="",
                   help="D179: comma-separated epochs; also copy the full training state there (<name>_state_epK.pt) to branch a cooldown from")
    p.add_argument("--branch-from", default="",
                   help="D179: a <name>_state_epK.pt file; start from its weights, optimizer and EMA (no warmup), for a wsd cooldown branch")
    p.add_argument("--aug-strength", type=float, default=1.0,
                   help="scales the augmentation ranges; >1 adds noise (D35)")
    p.add_argument("--warp", type=float, default=0.0,
                   help="elastic warp, displacement sd in px, e.g. 3 (D69)")
    p.add_argument("--blots", type=float, default=0.0,
                   help="probability of 1-3 blots per line, e.g. 0.5 (D69)")
    p.add_argument("--local-stretch", action="store_true",
                   help="per-word random width and slant (D69)")
    p.add_argument("--perspective", type=float, default=0.0,
                   help="keystone, corner shift as a share of height, e.g. 0.05 (D69)")
    p.add_argument("--width-aug", type=float, default=0.1,
                   help="fable_review R3: half-range of the random width scale; 0.1 = as before, Retsinas uses 0.25")
    p.add_argument("--size-aug", default="",
                   help="fable_review R3: 'lo,hi' whole-line size change inside the canvas for half of the lines, e.g. 0.75,1.15")
    p.add_argument("--stackmix", type=float, default=0.0,
                   help="fable_review R1: share of the real lines replaced by a line stacked from aligned word pieces")
    p.add_argument("--stackmix-bank", default="",
                   help="word-piece bank written by src/stackmix_bank.py (default data/processed/stackmix_bank_h<H>_<prep>.pkl)")
    p.add_argument("--block", default="ds", choices=["ds", "gate"],
                   help="gate: Yousef-style gated blocks at every same-width block (D81)")
    p.add_argument("--stem", default="conv", choices=["conv", "wide", "ms", "msres", "mswide", "wide985", "dir", "dir13", "dirin2"],
                   help="wide: Yousef-style 13x13 depthwise stem (D82)")
    p.add_argument("--grad-ckpt", action="store_true",
                   help="gradient checkpointing in the backbone: fits a bigger micro-batch in GPU memory (D87)")
    p.add_argument("--amp", action="store_true",
                   help="CUDA fp16 mixed precision with a GradScaler; the heads and the path DP stay float32 (D92)")
    p.add_argument("--depth", type=int, default=0,
                   help="extra blocks at the 16-row stage (D70)")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--mixconv", action="store_true")
    p.add_argument("--se", action="store_true", help="squeeze-excitation (D39)")
    p.add_argument("--inception", action="store_true", help="Inception blocks (D46)")
    p.add_argument("--proj-res", action="store_true", help="projection shortcuts (D46)")
    p.add_argument("--wide-ctx", action="store_true",
                   help="RowContext dilations 1..16: ~4x wider horizontal reach (D54)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--fast", default="", choices=["", "r8", "x8", "r8x8", "r8x8u", "r8x8v"],
                   help="one more pooling before the c4 stage for CPU speed (D101)")
    p.add_argument("--lite", default="", help="cheaper layout parts for INT8 CPU speed, comma-separated: "
                   "halfstem, dsnet2, hardact, dwhead (D123)")
    p.add_argument("--gru", type=int, default=0,
                   help="hidden size of one bidirectional GRU per feature row; 0 = CNN only (D98)")
    p.add_argument("--height", type=int, default=64,
                   help="input line height in px; read by data.py from argv (D97)")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="timing probe")
    p.add_argument("--accum", type=int, default=1,
                   help="split each batch into N micro-batches (less GPU memory), D53")
    p.add_argument("--ema", type=float, default=0.0,
                   help="weight EMA decay, e.g. 0.999; validated and saved (D53)")
    p.add_argument("--clean-text", type=int, default=0, help="D158: NFC + collapsed whitespace in the labels (data.py reads it from argv)")
    p.add_argument("--xscale", type=float, default=1.0, help="D158: stretch the line images in width (data.py reads it from argv)")
    p.add_argument("--data", default="iam", choices=sorted(D.RAW), help="D149: dataset (data.py reads it from argv); iam keeps every old path")
    p.add_argument("--prep", default="none",
                   help="preprocessing letters: c contrast, d deslant, s size (D58)")
    p.add_argument("--synth", type=int, default=0,
                   help="synthetic lines per epoch, rendered on the fly (D56)")
    p.add_argument("--prefetch", type=int, default=0,   # 12-22: off, suspected crashes
                   help="D201: build the real lines of the next batches in one background thread, "
                        "same ds.rng and same order (bit-identical); 0 = in the loop as before")
    p.add_argument("--workers", type=int, default=3,
                   help="background processes drawing synthetic lines (D67)")
    p.add_argument("--synth-text", default="", help="D158: text source of the synthetic lines; fr = French Wikipedia (synth.py reads it from argv)")
    p.add_argument("--synth-only", action="store_true",
                   help="pretraining: synthetic lines only, no IAM lines")
    p.add_argument("--init", default="",
                   help="start from this checkpoint's weights (fine-tuning)")
    p.add_argument("--val-decoder", default="marginal", choices=["viterbi", "marginal"],
                   help="decoder for the per-epoch validation and best-checkpoint pick (D53)")
    p.add_argument("--kd", default="",
                   help="teacher checkpoints (paths or run names, comma-separated): "
                        "distil their column frames (D111)")
    p.add_argument("--kd-w", type=float, default=0.0, help="weight of the distillation term")
    p.add_argument("--kd-t", type=float, default=2.0, help="distillation temperature")
    p.add_argument("--kd-feat", type=float, default=0.0,
                   help="2026-12-08: weight of feature distillation: the student's backbone output, through one 1x1 adapter "
                        "per teacher (training only, never saved in the model), follows each teacher's backbone output "
                        "(1 - cosine per cell, rows averaged to the student's rows, summed over a line's columns)")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)  # cpu (PC) or mps (Mac); DirectML dropped, D16
    if dev.type == "mps":    # 16 GB Mac: cap the GPU share so it never swaps (D72)
        torch.mps.set_per_process_memory_fraction(0.7)
    if dev.type == "cuda":   # stay inside the card's own memory: Windows would
        # silently spill into system memory (copy engine busy, epochs 4x
        # slower, D87); past the cap PyTorch raises out-of-memory instead,
        # and the batch is split below (D88)
        torch.cuda.set_per_process_memory_fraction(0.92)

    train = D.load_split("train", prep=a.prep)
    val = D.load_split(a.val_split, prep=a.prep)[: a.val_lines]
    cs = D.Charset.from_texts([t for _, t in train])
    if a.lines:
        train = train[: a.lines]
    kw = dict(grid=a.grid, carry=a.carry, shortcut=a.shortcut,
              dropout=a.dropout, mixconv=a.mixconv, se=a.se,
              inception=a.inception, proj_res=a.proj_res, wide_ctx=a.wide_ctx,
              depth=a.depth, block=a.block, stem=a.stem, gru=a.gru, aux=a.aux,
              fast=a.fast, lite=a.lite)
    model = M.build(a.model, len(cs), size=a.size, **kw).to(dev)
    if a.grad_ckpt and hasattr(model, "backbone"):
        model.backbone.grad_ckpt = True
    amp = a.amp and dev.type == "cuda"      # fp16 needs CUDA (D92)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    extra = dict(warp=a.warp, blots=a.blots, stretch=a.local_stretch,
                 persp=a.perspective)
    if a.width_aug != 0.1:
        extra["wx"] = a.width_aug
    if a.size_aug:
        extra["size"] = tuple(float(v) for v in a.size_aug.split(","))
    sm = None
    if a.stackmix:
        assert a.direction == "ltr", "stackmix pieces are cut in ltr order"
        sm = D.StackMix(a.stackmix_bank or
                        f"{D.ROOT}/data/processed/stackmix_bank_{'' if D.DATASET == 'iam' else D.DATASET + '_'}h{D.HEIGHT}_{a.prep}.pkl",
                        train, a.prep)
    ds =D.Lines(train, cs, train=a.aug, direction=a.direction, seed=a.seed,
                 strength=a.aug_strength, extra=extra, stackmix=sm,
                 stackmix_p=a.stackmix)
    rng = random.Random(a.seed)
    syn = None
    if a.synth:
        import synth as SY
        syn = SY.SynthLines(cs, a.synth, a.direction, a.seed, a.aug_strength, a.prep)
        syn_order = SY.EpochBatches()
        syn_loader = (torch.utils.data.DataLoader(
            syn, batch_sampler=syn_order, collate_fn=list, num_workers=a.workers,
            worker_init_fn=SY.reseed, persistent_workers=True, prefetch_factor=4)
            if a.workers > 0 else None)
    n_real = 0 if a.synth_only else len(train)
    steps_per_ep = math.ceil(n_real / a.bs) + math.ceil(a.synth / a.bs)
    if a.init:
        init = a.init                       # kept as given: resume compares args
        if not os.path.exists(init):        # a run name: its latest best checkpoint
            import glob
            found = sorted(glob.glob(f"{D.ROOT}/checkpoints/*_{init}.pt")
                           + glob.glob(f"{D.ROOT}/checkpoints/*_{init}_[0-9].pt"),
                           key=os.path.getmtime)   # also a restarted run's _2, _3 (D64)
            assert found, f"no checkpoint for --init {init}"
            init = found[-1]
        ck = torch.load(init, map_location="cpu", weights_only=False)
        sd = ck["state"]
        if a.fast and not ck.get("args", {}).get("fast", ""):
            # D101: the fast pool (no weights) is backbone.net.6, so a standard
            # checkpoint's net.6 and later move up by one
            import re
            sd = {re.sub(r"^backbone\.net\.(\d+)\.",
                         lambda g: f"backbone.net.{int(g.group(1)) + (int(g.group(1)) >= 6)}.", k): v
                  for k, v in sd.items()}
        if list(ck.get("chars", cs.chars)) != list(cs.chars):   # D149: another dataset's charset: its char head is not loaded
            sd = {k: v for k, v in sd.items() if not k.startswith("char_head.")}
            print("init has another charset: char head starts random", flush=True)
        if a.stem == "msres" and ck.get("args", {}).get("stem") in (None, "conv"):
            # D189: the msres stem's first 3x3 conv is the conv stem: keep its pretrained weights
            sd = {(k.replace("backbone.net.0.", "backbone.net.0.first.", 1)
                   if k.startswith("backbone.net.0.") else k): v for k, v in sd.items()}
        if M.fit_to_state(model, sd):       # pruned init (D137): widths come from the weights
            print("pruned init:", M.n_params(model), "params", flush=True)
        print("init from", init, model.load_state_dict(sd, strict=False), flush=True)
    teachers = []
    for spec in [s for s in a.kd.split(",") if s]:
        path = spec
        if not os.path.exists(path):
            import glob
            found = sorted(glob.glob(f"{D.ROOT}/checkpoints/*_{spec}.pt")
                           + glob.glob(f"{D.ROOT}/data/eval_copies/*{spec}.pt"),
                           key=os.path.getmtime)
            assert found, f"no checkpoint for --kd {spec}"
            path = found[-1]
        tm_, tcs, _ = E.load(path)
        assert tcs.chars == cs.chars, f"teacher {spec} has another charset"
        tm_.eval().to(dev)
        for q in tm_.parameters():
            q.requires_grad_(False)
        teachers.append(tm_)
        print("teacher", path, flush=True)

    if a.qat:
        import qat
        print("qat:", qat.attach(model), "convs", flush=True)

    total = steps_per_ep * a.epochs
    adapt, feats, last_fl = None, {}, 0.0
    if a.kd_feat and teachers:
        cs_ = model.char_head.in_channels
        adapt = torch.nn.ModuleList([torch.nn.Conv2d(cs_, t.char_head.in_channels, 1) for t in teachers]).to(dev)
        grab = lambda key: (lambda mod, i, o: feats.__setitem__(key, o[0] if isinstance(o, (tuple, list)) else o))
        model.backbone.register_forward_hook(grab("s"))
        for k_, t in enumerate(teachers):
            t.backbone.register_forward_hook(grab(k_))

    def feat_loss(widths):
        fs = feats["s"].float()                                   # [B, Cs, Rs, Xs], with the graph
        xl = ((widths + model.xstride - 1) // model.xstride).clamp(max=fs.shape[3]).to(fs.device)
        mask = (torch.arange(fs.shape[3], device=fs.device)[None] < xl[:, None]).float()   # [B, Xs]
        tot = 0.0
        for k_, ad in enumerate(adapt):
            ft = F.adaptive_avg_pool2d(feats[k_].detach().float(), fs.shape[2:])
            d = 1 - F.cosine_similarity(ad(fs), ft, dim=1)       # [B, Rs, Xs]
            tot = tot + (d.mean(1) * mask).sum(1).mean()
        return tot / len(adapt)

    opt = torch.optim.AdamW(list(model.parameters()) + (list(adapt.parameters()) if adapt else []),
                            lr=a.lr, weight_decay=1e-4)
    if a.sched == "wsd":                    # D179: warmup-stable-decay (Hagele et al. 2024), 1-sqrt cooldown
        warm = 0 if a.branch_from else int(0.05 * total)
        d0 = int(total * (1 - a.wsd_decay))

        def wsd(s):
            if s < warm:
                return 1 / 25 + (1 - 1 / 25) * s / warm   # OneCycle also starts at lr / 25
            if s < d0:
                return 1.0
            return max(0.0, 1 - math.sqrt(min(1.0, (s - d0) / max(1, total - d0))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, wsd)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total,
                                                    pct_start=0.05)

    ema = ({k: v.detach().clone().float() for k, v in model.state_dict().items()}
           if a.ema else None)

    def ema_update():
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point and ("running" not in k or a.ema_bn):   # D127: --ema-bn also averages BN running stats
                    ema[k].mul_(a.ema).add_(v.detach().float(), alpha=1 - a.ema)
                else:
                    ema[k].copy_(v)        # BN running stats, counters

    last = f"{D.ROOT}/checkpoints/{a.name}_last.pt"
    start, best, step = 0, 1e9, 0
    st = None
    if os.path.exists(last):
        st = torch.load(last, map_location="cpu", weights_only=False)
        same = lambda d: {k: d.get(k, p.get_default(k)) for k in vars(a)
                          if k not in ("device", "threads", "accum", "workers", "grad_ckpt", "amp", "stop_after", "prefetch")}   # new args = default; accum/workers do not change the maths
        if st["epoch"] >= a.epochs or same(st["args"]) != same(vars(a)):
            st = None                      # finished, or a different setup
    if st:                                 # resume an interrupted run (D24)
        model.load_state_dict(st["state"]); model.to(dev)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.setstate(st["rng"]); ds.rng.setstate(st["ds_rng"])
        torch.set_rng_state(st["torch_rng"])
        if ema is not None and st.get("ema"):
            ema = {k: v.to(dev) for k, v in st["ema"].items()}
        if adapt is not None and st.get("kd_adapt"):
            adapt.load_state_dict(st["kd_adapt"])
        start, best, step, out = st["epoch"], st["best"], st["step"], st["out"]
        # the saved path is the other machine's (Z:\..., /Volumes/AHD/...): keep
        # only the folder name and rebuild it on this machine (D44)
        out = f"{D.ROOT}/benchmark/{out.replace(chr(92), '/').rstrip('/').split('/')[-1]}"
        run = retry(lambda: json.load(open(f"{out}/run.json")), "read run.json") \
            or dict(args=vars(a))
        print(f"resuming {a.name} at epoch {start + 1}", flush=True)
    else:
        if a.branch_from:                   # D179: a cooldown branch of a wsd run: its weights, optimizer, EMA
            assert a.sched == "wsd", "--branch-from needs --sched wsd"
            bs_ = torch.load(a.branch_from, map_location="cpu", weights_only=False)
            assert list(bs_["chars"]) == list(cs.chars), "branch state has another charset"
            model.load_state_dict(bs_["state"]); model.to(dev)
            opt.load_state_dict(bs_["opt"])
            for g in opt.param_groups:      # the scheduler restarts here: lr from the base value down to 0
                g["initial_lr"] = a.lr
                g["lr"] = a.lr * wsd(0)
            if ema is not None and bs_.get("ema"):
                ema = {k: v.to(dev) for k, v in bs_["ema"].items()}
            if adapt is not None and bs_.get("kd_adapt"):
                adapt.load_state_dict(bs_["kd_adapt"])
            print("branch from", a.branch_from, "epoch", bs_["epoch"], flush=True)
        out = new_run_dir(a.name)
        run = dict(args=vars(a), date=datetime.datetime.now().isoformat(),
                   hashes=file_hashes(), threads=a.threads,
                   params=M.n_params(model), torch=torch.__version__)
        write_json(run, f"{out}/run.json")
    ckpt = f"{D.ROOT}/checkpoints/{os.path.basename(out)}.pt"
    for ep in range(start, a.epochs):
        model.train()
        if a.freeze_bn:
            for m_ in model.modules():
                if isinstance(m_, torch.nn.modules.batchnorm._BatchNorm):
                    m_.eval()
        t0, tot = time.time(), 0.0
        batches = [] if a.synth_only else [("r", b) for b in D.width_batches(train, a.bs, True, rng)]
        batches += [("s", list(range(k, min(k + a.bs, a.synth))))
                    for k in range(0, a.synth, a.bs)]
        rng.shuffle(batches)
        if syn is not None:
            syn_order.batches = [b for s_, b in batches if s_ == "s"]
            syn_order.epoch = ep
            syn_it = iter(syn_loader) if syn_loader is not None else None
        real_q = None
        if a.prefetch:
            # D201: one thread draws the real lines in exactly the loop's order
            # with the same ds.rng, so the numbers are unchanged; joined before
            # the epoch ends, so the saved ds.rng state is the same too
            import queue, threading
            real_q = queue.Queue(maxsize=6)
            real_bis = [b for s_, b in batches if s_ == "r"]

            def _draw(bis=real_bis, q=real_q):
                try:
                    for b in bis:
                        q.put({i: ds[i] for i in b})
                except BaseException as ex:      # handed to the loop, raised there
                    q.put(ex)
            real_th = threading.Thread(target=_draw, daemon=True)
            real_th.start()
        for src_, bi in batches:
            src_ds = syn if src_ == "s" else ds
            pre = None
            if src_ == "s" and syn_it is not None:
                got = next(syn_it)                      # drawn in a worker
                pre = dict(zip(bi, got))
            if src_ == "r" and real_q is not None:
                items = real_q.get()
                if isinstance(items, BaseException):
                    raise items
            else:
                items = {i: pre[i] if pre else src_ds[i] for i in bi}
            n = max(1, min(a.accum, len(bi)))
            oom_retry = False
            while True:
                if oom_retry:               # D201b: free the failed attempt only after the
                    import gc               # exception (and the activations its traceback held) is gone
                    gc.collect(); (torch.mps if dev.type == "mps" else torch.cuda).empty_cache()
                    oom_retry = False
                opt.zero_grad()
                parts = [bi[k::n] for k in range(n)]
                lsum = 0.0
                try:
                    for part in parts:
                        x, widths, tgt, _ = D.collate([items[i] for i in part])
                        xd = x.to(dev)
                        kd = (M.teacher_frames(teachers, xd, widths, a.kd_t, amp)
                              if teachers else None)
                        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                            loss = model.loss(xd, widths, tgt, kd=kd, kd_w=a.kd_w,
                                              kd_t=a.kd_t) * len(part) / len(bi)
                        if adapt is not None:
                            fl = feat_loss(widths)
                            loss = loss.to(dev) + a.kd_feat * fl * len(part) / len(bi)
                            last_fl = float(fl)
                        # the DP loss is on the CPU: scale it on the GPU (D92)
                        scaler.scale(loss.to(dev) if amp else loss).backward()
                        lsum += loss.item()
                    break
                except RuntimeError as e:
                    # Mac: a very wide batch can exceed the GPU share; redo
                    # this batch in smaller parts instead of dying (D72)
                    if (dev.type not in ("mps", "cuda") or "out of memory" not in str(e)
                            or n >= len(bi)):
                        raise
                    loss = x = xd = kd = None   # D113: the teacher frames held the memory too
                    opt.zero_grad(set_to_none=True)
                    (torch.mps if dev.type == "mps" else torch.cuda).empty_cache()
                    n = min(len(bi), n * 2)
                    oom_retry = True
                    print(f"  {dev.type} out of memory: batch split into {n} parts", flush=True)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                ema_update()
            tot += lsum; step += 1
            if dev.type == "mps" and step % 20 == 0 and \
                    torch.mps.driver_allocated_memory() > 6 * 2**30:
                torch.mps.empty_cache()     # only when the cache nears the limit (D72)
            if a.max_steps and step >= a.max_steps:
                line = (f"{step} steps {time.time() - t0:.1f}s "
                        f"{(time.time() - t0) / step:.2f}s/step  loss {tot / step:.3f}"
                        + (f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
                           if dev.type == "cuda" else ""))
                print(line, flush=True); append(f"{out}/log.txt", line + "\n")   # readable from the PC (D92)
                return
        if real_q is not None:
            real_th.join()                  # D201: all real lines drawn, ds.rng final
        model.cpu()
        if dev.type == "mps":
            torch.mps.empty_cache()
        if ema is not None:                 # validate and keep the EMA weights
            live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.cpu() for k, v in ema.items()})
        preds, _, _, _ = E.predict(model, val, cs, a.direction, bs=8,
                                   decoder=a.val_decoder)
        keep = {k: v.clone() for k, v in model.state_dict().items()}
        if ema is not None:
            model.load_state_dict(live)
        model.to(dev)
        cer, wer = D.cer_wer(preds, [t for _, t in val])
        line = (f"ep {ep + 1} loss {tot / steps_per_ep:.3f} val_cer {cer:.2f} "
                f"val_wer {wer:.2f} {time.time() - t0:.0f}s" + (f" feat {last_fl:.2f}" if adapt is not None else ""))
        print(line, flush=True); append(f"{out}/log.txt", line + "\n")
        if cer < best:
            best = cer
            safe_save(dict(state=keep, chars=cs.chars,
                           args=vars(a), epoch=ep + 1, val_cer=cer), ckpt)
        if a.save_last and ep + 1 > a.epochs - a.save_last:
            safe_save(dict(state=keep, chars=cs.chars, args=vars(a), epoch=ep + 1, val_cer=cer),
                      f"{D.ROOT}/checkpoints/{a.name}_ep{ep + 1}.pt")
        safe_save(dict(state=model.state_dict(), chars=cs.chars, args=vars(a),
                       epoch=ep + 1, val_cer=cer, opt=opt.state_dict(),
                       sched=sched.state_dict(), rng=rng.getstate(),
                       ds_rng=ds.rng.getstate(), torch_rng=torch.get_rng_state(),
                       best=best, step=step, out=out,
                       kd_adapt=adapt.state_dict() if adapt is not None else None,
                       ema={k: v.cpu() for k, v in ema.items()} if ema else None), last)
        if a.save_state_at and str(ep + 1) in a.save_state_at.split(","):   # D179: branch point for a cooldown
            import shutil
            retry(lambda: shutil.copyfile(last, f"{D.ROOT}/checkpoints/{a.name}_state_ep{ep + 1}.pt") or True,
                  "copy branch state")
        if a.stop_after and ep + 1 >= a.stop_after and ep + 1 < a.epochs:   # D189: screen, the schedule stays --epochs
            print(f"stop after epoch {ep + 1} (--stop-after; _last kept, rerun without it to continue)", flush=True)
            break
    run.update(best_val_cer=best, ckpt=ckpt)
    write_json(run, f"{out}/run.json")
    print(f"best val CER {best:.2f} -> {ckpt}")


if __name__ == "__main__":
    main()
