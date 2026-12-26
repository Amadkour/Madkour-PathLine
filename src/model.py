"""DMWD and the fair CNN+CTC baseline (same backbone).

Feature map F: [B, C, R=16, X=W/4]. One fine column = 4 px, one row = 4 px.
DMWD heads give, at every cell (r, x), a character distribution (K + blank)
and a distribution over moves (dx, dy) to the next cell. The training loss
sums over every monotonic path (2D-CTC style, spec section 3).
"""

import math

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

GRIDS = {
    "h3": [(1, 0), (2, 0), (3, 0)],
    "g9": [(d, v) for d in (1, 2, 3) for v in (-1, 0, 1)],
    "g5": [(1, 0), (2, 0), (3, 0), (2, -1), (2, 1)],
}
SIZES = {
    "tiny": (16, 32, 48, 64),
    "base": (32, 64, 128, 192),
    "mid": (48, 96, 192, 288),      # between base and large, size/speed trade-off screen (2026-12-01)
    "large": (64, 128, 256, 384),   # capacity test (D31)
    "xl": (64, 128, 320, 512),      # max-accuracy screen, with --depth (D70)
}
NEG = -1e5


def cbr(i, o, k=3, d=1, g=1):
    p = (k // 2) * d if isinstance(d, int) else tuple((k // 2) * e for e in d)
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, dilation=d, groups=g,
                                   bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class MixDW(nn.Module):
    """MixConv depthwise: channel groups with 3x3, 5x5, 7x3 (tall: dots,
    ascenders) and 3x7 (wide: joins along the line) kernels."""

    KS = ((3, 3), (5, 5), (7, 3), (3, 7))

    def __init__(self, c, d):
        super().__init__()
        n = len(self.KS)
        self.split = [c // n + (1 if k < c % n else 0) for k in range(n)]
        self.convs = nn.ModuleList(
            nn.Conv2d(g, g, k, padding=((k[0] // 2) * d, (k[1] // 2) * d),
                      dilation=d, groups=g, bias=False)
            for g, k in zip(self.split, self.KS))
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        xs = torch.split(x, self.split, 1)
        return F.relu(self.bn(torch.cat([c(t) for c, t in zip(self.convs, xs)], 1)))


class SE(nn.Module):
    """Squeeze-and-excitation: a learned importance weight per channel from
    the block's global average (Hu et al. 2018), D39."""

    def __init__(self, c, r=8):
        super().__init__()
        h = max(8, c // r)
        self.fc = nn.Sequential(nn.Conv2d(c, h, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(h, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean((2, 3), keepdim=True))


class Inception(nn.Module):
    """Inception-style block (GoogLeNet), kept light: four parallel branches,
    1x1 | 1x1 -> 3x3 dw | 1x1 -> 5x5 dw | 3x3 max pool -> 1x1, each o/4
    channels, concatenated (D46). Replaces depthwise + pointwise of a DSBlock."""

    def __init__(self, i, o, d):
        super().__init__()
        q = [o // 4 + (1 if k < o % 4 else 0) for k in range(4)]
        self.b1 = cbr(i, q[0], 1)
        self.b2 = nn.Sequential(cbr(i, q[1], 1), cbr(q[1], q[1], 3, d, g=q[1]))
        self.b3 = nn.Sequential(cbr(i, q[2], 1), cbr(q[2], q[2], 5, d, g=q[2]))
        self.b4 = nn.Sequential(nn.MaxPool2d(3, 1, 1), cbr(i, q[3], 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)


class DSBlock(nn.Module):
    """Depthwise-separable residual block with dilation (+ optional SE).
    inc: an Inception block instead of depthwise + pointwise (D46).
    proj: a 1x1 projection shortcut where the channel count changes, so every
    block is residual (D46)."""

    def __init__(self, i, o, d, mix=False, se=False, inc=False, proj=False):
        super().__init__()
        if inc:
            self.dw, self.pw = nn.Identity(), Inception(i, o, d)
        else:
            self.dw = MixDW(i, d) if mix else cbr(i, i, 3, d, g=i)
            self.pw = cbr(i, o, 1)
        self.se = SE(o) if se else nn.Identity()
        self.res = i == o
        self.proj = (nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))
                     if proj and i != o else None)

    def forward(self, x):
        y = self.se(self.pw(self.dw(x)))
        if self.res:
            return x + y
        return y + self.proj(x) if self.proj is not None else y


class GateBlock(nn.Module):
    """Gated residual block of Yousef et al. 2018 (arXiv 1812.11894), with
    DMWD's dilation and optional SE (D81). P1 halves the channels; two tanh
    transforms H1, H2 and a sigmoid gate T read it; the block adds
    P2((H1 - H2) * T) to its input. Every conv is depthwise-separable with
    BatchNorm between the depthwise and the pointwise part."""

    def __init__(self, c, d, se=False, hard=False):
        super().__init__()
        h = c // 2
        self.hard = hard          # D123 lite "hardact": relu / hardtanh / hardsigmoid fuse into INT8 convs

        def ds(i, o):
            return nn.Sequential(
                nn.Conv2d(i, i, 3, padding=d, dilation=d, groups=i, bias=False),
                nn.BatchNorm2d(i), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))

        self.p1, self.h1, self.h2, self.t = ds(c, h), ds(h, h), ds(h, h), ds(h, h)
        self.p2 = ds(h, c)
        self.se = SE(c) if se else nn.Identity()

    def forward(self, x):
        if self.hard:
            y = F.relu(self.p1(x))
            y = (F.hardtanh(self.h1(y)) - F.hardtanh(self.h2(y))) * F.hardsigmoid(self.t(y))
            return x + self.se(F.relu(self.p2(y)))
        y = F.elu(self.p1(x))
        y = (torch.tanh(self.h1(y)) - torch.tanh(self.h2(y))) * torch.sigmoid(self.t(y))
        return x + self.se(F.elu(self.p2(y)))


class WideStem(nn.Module):
    """Yousef et al.'s stem (D82): 1x1 conv to 16 soft-assigned channels
    (softmax over channels), a 13x13 depthwise conv over them, concatenated
    with the input image. Their layer normalisation of the input is left out:
    over a padded batch it would depend on the padding (the data pipeline
    already normalises each line)."""

    def __init__(self, o):
        super().__init__()
        self.pre = nn.Conv2d(1, 16, 1)
        self.dw = nn.Conv2d(16, 16, 13, padding=6, groups=16, bias=False)
        self.out = cbr(17, o)

    def forward(self, x):
        return self.out(torch.cat([self.dw(self.pre(x).softmax(1)), x], 1))


class MSStem(nn.Module):
    """D189 "ms": Inception-style multi-scale stem. Five parallel convs read
    the 1-channel line image with 3, 5, 7, 9 and 13 px kernels; their
    channels are concatenated (BN + ReLU), so the first layer sees fine
    strokes and whole letter parts at once."""

    KS = (3, 5, 7, 9, 13)

    def __init__(self, o):
        super().__init__()
        n = len(self.KS)
        self.split = [o // n + (1 if k < o % n else 0) for k in range(n)]
        self.convs = nn.ModuleList(nn.Conv2d(1, g, k, padding=k // 2, bias=False)
                                   for g, k in zip(self.split, self.KS))
        self.bn = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.bn(torch.cat([c(x) for c in self.convs], 1)))


class MSResStem(nn.Module):
    """D189 "msres": a 3x3 conv, then a residual multi-scale block: depthwise
    3/5/7/9/13 kernels on channel groups, a 1x1 mix, added back to the 3x3
    output (Inception + residual in the first layer)."""

    KS = (3, 5, 7, 9, 13)

    def __init__(self, o):
        super().__init__()
        n = len(self.KS)
        self.first = cbr(1, o)
        self.split = [o // n + (1 if k < o % n else 0) for k in range(n)]
        self.dws = nn.ModuleList(nn.Conv2d(g, g, k, padding=k // 2, groups=g, bias=False)
                                 for g, k in zip(self.split, self.KS))
        self.bn1 = nn.BatchNorm2d(o)
        self.pw = nn.Conv2d(o, o, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        nn.init.zeros_(self.bn2.weight)   # starts as the plain 3x3 stem (its weights load from a conv-stem init)

    def forward(self, x):
        h = self.first(x)
        y = torch.cat([c(t) for c, t in zip(self.dws, torch.split(h, self.split, 1))], 1)
        y = self.bn2(self.pw(F.relu(self.bn1(y))))
        return F.relu(h + y)


class MSWideStem(nn.Module):
    """D189 "mswide": the WideStem's 13x13 soft-channel branch (16 ch), the
    image itself, and plain 3/5/7/9 convs (8 ch each) side by side, merged by
    one 3x3 conv (as the WideStem's output conv)."""

    KS = (3, 5, 7, 9)

    def __init__(self, o):
        super().__init__()
        self.pre = nn.Conv2d(1, 16, 1)
        self.dw = nn.Conv2d(16, 16, 13, padding=6, groups=16, bias=False)
        self.convs = nn.ModuleList(nn.Conv2d(1, 8, k, padding=k // 2, bias=False) for k in self.KS)
        self.out = cbr(17 + 8 * len(self.KS), o)

    def forward(self, x):
        return self.out(torch.cat([self.dw(self.pre(x).softmax(1)), x] + [c(x) for c in self.convs], 1))


class Wide985Stem(nn.Module):
    """D192 "wide985" (owner's design): the WideStem with its one 13x13 depthwise view replaced by three views of
    the same 16 soft-assigned channels, 9x9, 8x8 and 5x5 depthwise side by side (each sees a different extent of the
    stroke), concatenated with the image and merged by one 3x3 conv. The 8x8 kernel uses "same" padding (one more
    pixel right/bottom). New names (dw9/dw8/dw5/merge) so an old WideStem checkpoint loads its 1x1 "pre" only."""

    KS = (9, 7, 5)

    def __init__(self, o):
        super().__init__()
        self.pre = nn.Conv2d(1, 16, 1)
        self.views = nn.ModuleList(nn.Conv2d(16, 16, k, padding="same", groups=16, bias=False) for k in self.KS)
        self.merge = cbr(1 + 16 * len(self.KS), o)

    def forward(self, x):
        s = self.pre(x).softmax(1)
        return self.merge(torch.cat([v(s) for v in self.views] + [x], 1))


class DirStem(nn.Module):
    """D193 "dir" (owner's design): the WideStem's 1x1 -> 16 soft-assigned channels, then oriented depthwise views,
    each reading the line in one direction: horizontal (1 x k), vertical (k x 1), diagonal top-left -> bottom-right
    (k x k, only the main diagonal free) and diagonal bottom-left -> top-right (only the anti-diagonal free), each
    direction at three extents k = 9, 8, 5. The 12 views (16 ch each) and the image are concatenated and merged by
    one 3x3 conv, as in the WideStem. Diagonal kernels keep a fixed 0/1 mask (buffer), so they stay lines."""

    KS = (9, 7, 5)

    def __init__(self, o, ks=None):
        super().__init__()
        if ks:
            self.KS = ks                 # "dir13": 13, 9, 5 (owner 12-18)
        self.pre = nn.Conv2d(1, 16, 1)
        conv = lambda kh, kw: nn.Conv2d(16, 16, (kh, kw), padding="same", groups=16, bias=False)
        self.hor = nn.ModuleList(conv(1, k) for k in self.KS)
        self.ver = nn.ModuleList(conv(k, 1) for k in self.KS)
        self.dia = nn.ModuleList(conv(k, k) for k in self.KS)
        self.anti = nn.ModuleList(conv(k, k) for k in self.KS)
        for k in self.KS:
            e = torch.eye(k)
            self.register_buffer(f"m_dia{k}", e.view(1, 1, k, k))
            self.register_buffer(f"m_anti{k}", e.flip(1).view(1, 1, k, k))
        self.merge = cbr(1 + 16 * 4 * len(self.KS), o)

    def forward(self, x):
        s = self.pre(x).softmax(1)
        out = [c(s) for c in self.hor] + [c(s) for c in self.ver]
        for k, d, a in zip(self.KS, self.dia, self.anti):
            out.append(F.conv2d(s, d.weight * getattr(self, f"m_dia{k}"), padding="same", groups=16))
            out.append(F.conv2d(s, a.weight * getattr(self, f"m_anti{k}"), padding="same", groups=16))
        return self.merge(torch.cat(out + [x], 1))


class DirBranch(nn.Module):
    """D194: the DirStem's idea inside the backbone, as a side branch: 1x1 -> 16 channels, then horizontal,
    vertical and two diagonal depthwise views at k = 5 and 3 (8 views x 16 ch), 1x1 to the block's width. The last
    BatchNorm starts at zero, so a new model begins exactly as the one without the branch (pretrained weights kept).
    Built under fork_rng, so the rest of the model gets the same random init as without it."""

    KS = (5, 3)

    def __init__(self, i, o, m=16):
        super().__init__()
        self.m = m
        conv = lambda kh, kw: nn.Conv2d(m, m, (kh, kw), padding="same", groups=m, bias=False)
        with torch.random.fork_rng(devices=[]):
            self.pre = cbr(i, m, 1)
            self.hor = nn.ModuleList(conv(1, k) for k in self.KS)
            self.ver = nn.ModuleList(conv(k, 1) for k in self.KS)
            self.dia = nn.ModuleList(conv(k, k) for k in self.KS)
            self.anti = nn.ModuleList(conv(k, k) for k in self.KS)
            self.bn = nn.BatchNorm2d(4 * m * len(self.KS))
            self.pw = nn.Conv2d(4 * m * len(self.KS), o, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(o)
        for k in self.KS:
            e = torch.eye(k)
            self.register_buffer(f"m_dia{k}", e.view(1, 1, k, k))
            self.register_buffer(f"m_anti{k}", e.flip(1).view(1, 1, k, k))
        nn.init.zeros_(self.bn2.weight)

    def forward(self, x):
        s = self.pre(x)
        out = [c(s) for c in self.hor] + [c(s) for c in self.ver]
        for k, d, a in zip(self.KS, self.dia, self.anti):
            out.append(F.conv2d(s, d.weight * getattr(self, f"m_dia{k}"), padding="same", groups=self.m))
            out.append(F.conv2d(s, a.weight * getattr(self, f"m_anti{k}"), padding="same", groups=self.m))
        return self.bn2(self.pw(F.relu(self.bn(torch.cat(out, 1)))))


class DirCBR(nn.Sequential):
    """cbr (same weight names 0 / 1) + a DirBranch added to its output (D194)."""

    def __init__(self, i, o):
        super().__init__(*cbr(i, o))
        self.dirs = DirBranch(i, o)

    def forward(self, x):
        return self[2](self[1](self[0](x))) + self.dirs(x)


class DirDSBlock(DSBlock):
    """DSBlock (same weight names) + a DirBranch added to its output (D194)."""

    def __init__(self, i, o, *a, **k):
        super().__init__(i, o, *a, **k)
        self.dirs = DirBranch(i, o)

    def forward(self, x):
        return super().forward(x) + self.dirs(x)


class WideStemHalf(nn.Module):
    """D123 lite "halfstem": the WideStem at half resolution (2x2 average of the
    image, 7x7 depthwise), output at H/2 x W/2, so the MaxPool after it goes."""

    def __init__(self, o):
        super().__init__()
        self.pre = nn.Conv2d(1, 16, 1)
        self.dw = nn.Conv2d(16, 16, 7, padding=3, groups=16, bias=False)
        self.out = cbr(17, o)

    def forward(self, x):
        x = F.avg_pool2d(x, 2)
        return self.out(torch.cat([self.dw(self.pre(x).softmax(1)), x], 1))


class RowContext(nn.Module):
    """Horizontal context per row: depthwise 1D convs along x, dilated."""

    def __init__(self, c, dils=(1, 2, 4)):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, c, (1, 5), padding=(0, 2 * d),
                                    dilation=(1, d), groups=c, bias=False),
                          nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c),
                          nn.ReLU(inplace=True)) for d in dils)

    def forward(self, x):
        for l in self.layers:
            x = x + l(x)
        return x


class Backbone(nn.Module):
    def __init__(self, size="tiny", mix=False, se=False, inc=False, proj=False,
                 wide_ctx=False, depth=0, block="ds", stem="conv", fast="", lite=""):
        super().__init__()
        c1, c2, c3, c4 = SIZES[size]
        # lite (D123), comma-separated: halfstem, dsnet2 (net.2 depthwise-separable), hardact (gate blocks)
        lt = set(filter(None, lite.split(",")))
        assert lt <= {"halfstem", "dsnet2", "hardact", "dwhead"}, lite
        self.c3 = c3
        # fast (D101): one more pooling before the c4 stage, where ~60 % of the
        # CPU time goes: r8 halves the rows (16 -> 8), x8 the columns (W/4 -> W/8)
        # r8x8u / r8x8v: the c4 stage runs at 8 rows x W/8, then its output is
        # upsampled back to 16 x W/4 and added to a 1x1 skip from the c3 stage
        # (starts at zero), so the heads and the path keep the full grid; u
        # upsamples after RowContext, v before it
        self.up = fast[4:] if fast.startswith("r8x8") else ""
        pool = {"": [], "r8": [nn.MaxPool2d((2, 1))], "x8": [nn.MaxPool2d((1, 2))],
                "r8x8": [nn.MaxPool2d(2)], "r8x8u": [nn.MaxPool2d(2)],
                "r8x8v": [nn.MaxPool2d(2)]}[fast]
        self.xstride = 8 if fast in ("x8", "r8x8") else 4
        if self.up:
            self.skip = nn.Sequential(nn.Conv2d(c3, c4, 1, bias=False), nn.BatchNorm2d(c4))
            nn.init.zeros_(self.skip[1].weight)
        # block "gate": every same-width block is a GateBlock (D81)
        same = ((lambda c, d: GateBlock(c, d, se, "hardact" in lt)) if block == "gate" else
                (lambda c, d: DSBlock(c, c, d, mix, se, inc, proj)))
        # depth: extra c4 blocks at the 16-row stage, dilations 1/2/4 (D70)
        extra = [same(c4, (1, 2, 4)[k % 3]) for k in range(depth)]
        self.net = nn.Sequential(
            ((WideStemHalf(c1) if "halfstem" in lt else WideStem(c1)) if stem == "wide" else
             {"ms": MSStem, "msres": MSResStem, "mswide": MSWideStem, "wide985": Wide985Stem, "dir": DirStem, "dirin2": DirStem, "dir13": lambda c: DirStem(c, (13, 9, 5))}[stem](c1) if stem in ("ms", "msres", "mswide", "wide985", "dir", "dir13", "dirin2") else
             cbr(1, c1)),   # D189 multi-scale stems
            nn.Identity() if "halfstem" in lt else nn.MaxPool2d(2),
            nn.Sequential(cbr(c1, c1, 3, g=c1), cbr(c1, c2, 1)) if "dsnet2" in lt else
            DirCBR(c1, c2) if stem == "dirin2" else cbr(c1, c2),   # D194 dirin2: DirStem + directions in net.2 and net.4
            nn.MaxPool2d(2),
            (DirDSBlock if stem == "dirin2" else DSBlock)(c2, c3, 1, mix, se, inc, proj), same(c3, 2), *pool,
            DSBlock(c3, c4, 2, mix, se, inc, proj), same(c4, 4),
            same(c4, 1), *extra,
            RowContext(c4, (1, 2, 4, 8, 16) if wide_ctx else (1, 2, 4)))   # D54
        self.out_ch = c4

    def forward(self, x):
        if (getattr(self, "grad_ckpt", False) and self.training and not self.up
                and not getattr(self, "want_mid", False)):
            # recompute the blocks in the backward pass instead of keeping
            # their activations: less GPU memory, ~30 % more compute (D87)
            from torch.utils.checkpoint import checkpoint_sequential
            return checkpoint_sequential(self.net, 4, x, use_reentrant=False)
        if not getattr(self, "up", ""):
            if not getattr(self, "want_mid", False):
                return self.net(x)
            self.mid = self.net[:6](x)                   # c3 stage, 16 x W/4 (D103 aux heads)
            return self.net[6:](self.mid)
        n = len(self.net)
        hi = self.net[:6](x)                             # c3, 16 x W/4
        if getattr(self, "want_mid", False):
            self.mid = hi
        last = n - 1 if self.up == "v" else n            # v: RowContext after the upsampling
        f = self.net[6:last](hi)                         # pool + c4 stage, 8 x W/8
        f = F.interpolate(f, size=hi.shape[-2:], mode="nearest") + self.skip(hi)
        return self.net[last:](f)


class CTCModel(nn.Module):
    """Baseline: rows max-pooled away, one score vector per column."""

    kind = "ctc"

    def __init__(self, n_classes, size="tiny"):
        super().__init__()
        self.backbone = Backbone(size)
        self.head = nn.Conv1d(self.backbone.out_ch, n_classes, 3, padding=1)

    def forward(self, x):
        f = self.backbone(x).amax(2)  # [B, C, X]
        return self.head(f).permute(0, 2, 1).log_softmax(-1)  # [B, X, K1]

    def loss(self, x, widths, targets):
        lp = self(x)
        xl = ((widths + 3) // 4).clamp(max=lp.shape[1])
        tl = torch.tensor([len(t) for t in targets])
        tgt = torch.cat(targets)
        return F.ctc_loss(lp.permute(1, 0, 2).float().cpu(), tgt, xl, tl,
                          reduction="sum", zero_infinity=True) / len(targets)


class DMWD(nn.Module):
    kind = "dmwd"

    def __init__(self, n_classes, size="tiny", grid="g9", carry=True,
                 shortcut=0.0, dropout=0.0, mixconv=False, se=False,
                 inception=False, proj_res=False, wide_ctx=False, depth=0,
                 block="ds", stem="conv", gru=0, fast="", aux=0.0, lite=""):
        super().__init__()
        self.backbone = Backbone(size, mixconv, se, inception, proj_res, wide_ctx,
                                 depth, block, stem, fast, lite)
        self.xstride = self.backbone.xstride
        self.drop = nn.Dropout2d(dropout) if dropout else nn.Identity()
        c = self.backbone.out_ch
        self.moves = GRIDS[grid]
        self.grid, self.carry, self.shortcut = grid, carry, shortcut
        self.char_head = (nn.Sequential(nn.Conv2d(c, c, (5, 3), padding=(2, 1), groups=c, bias=False),
                                        nn.BatchNorm2d(c), nn.Conv2d(c, n_classes, 1))
                          if "dwhead" in lite.split(",") else      # D123 lite "dwhead"
                          nn.Conv2d(c, n_classes, (5, 3), padding=(2, 1)))
        self.move_head = nn.Conv2d(c, len(self.moves), 3, padding=1)
        # carried-forward hypothesis: previous dy -> move score offsets
        self.prior = nn.Parameter(torch.zeros(3, len(self.moves)))
        # D103 deep supervision: our path loss on the c3 stage too (weight aux),
        # heads used in training only; no CTC (D16)
        self.aux = aux
        if aux:
            c3 = self.backbone.c3
            self.aux_char = nn.Conv2d(c3, n_classes, (5, 3), padding=(2, 1))
            self.aux_move = nn.Conv2d(c3, len(self.moves), 3, padding=1)
            self.aux_prior = nn.Parameter(torch.zeros(3, len(self.moves)))
        # side experiment (D98): one bidirectional GRU along each row of the
        # feature map, added as a residual; the projection starts at zero so a
        # run initialised from a CNN-only checkpoint starts as that model
        self.gru = None
        if gru:
            self.gru = nn.GRU(c, gru, batch_first=True, bidirectional=True)
            self.gru_out = nn.Linear(2 * gru, c)
            nn.init.zeros_(self.gru_out.weight); nn.init.zeros_(self.gru_out.bias)

    def forward(self, x):
        f = self.backbone(x)
        if self.gru is not None:
            B, C, R, X = f.shape
            s = f.permute(0, 2, 3, 1).reshape(B * R, X, C)       # one sequence per row
            s = self.gru_out(self.gru(s)[0]).reshape(B, R, X, C).permute(0, 3, 1, 2)
            f = f + s
        f = self.drop(f)
        logits = self.char_head(f).float()               # [B, K1, R, X]; float32 under AMP (D92)
        log_c = logits.permute(0, 2, 3, 1).log_softmax(-1)   # [B, R, X, K1]
        mv = self.move_head(f).float().permute(0, 2, 3, 1)   # [B, R, X, nm]
        if self.carry:
            # carried-forward hypothesis: the previous dy shifts the move
            # scores, then ONE normalisation per (previous dy, cell) (D19)
            log_m = (mv[:, None] + self.prior[None, :, None, None, :]
                     ).log_softmax(-1)                   # [B, 3, R, X, nm]
        else:
            log_m = mv.log_softmax(-1)[:, None]          # [B, 1, R, X, nm]
        return log_c, log_m, logits

    def _aux_heads(self, mid):
        log_c = self.aux_char(mid).float().permute(0, 2, 3, 1).log_softmax(-1)
        mv = self.aux_move(mid).float().permute(0, 2, 3, 1)
        if self.carry:
            log_m = (mv[:, None] + self.aux_prior[None, :, None, None, :]).log_softmax(-1)
        else:
            log_m = mv.log_softmax(-1)[:, None]
        return log_c, log_m

    def loss(self, x, widths, targets, kd=None, kd_w=0.0, kd_t=1.0):
        """kd (D111): the teacher ensemble's column frames on the same x, [B, X, K1]
        probabilities at temperature kd_t (what the marginal decoder reads: chars
        averaged over rows with the row occupancy P(r | x)). Adds
        kd_w * kd_t^2 * KL(teacher frames || student frames), summed over each
        line's columns, mean over lines. The rows are a latent choice that differs
        between models, so frames (rows summed out) are compared, never cells. The
        student's occupancy is held fixed (no gradient into the move head here)."""
        aux = getattr(self, "aux", 0.0) and self.training
        if aux:
            self.backbone.want_mid = True
        try:
            log_c, log_m, logits = self(x)
        finally:
            self.backbone.want_mid = False
        mid = self.backbone.__dict__.pop("mid", None) if aux else None
        xl = ((widths + self.xstride - 1) // self.xstride).clamp(max=log_c.shape[2])
        kdl = None
        if kd is not None and kd_w:
            occ = torch.from_numpy(frame_occ(log_m, xl, self.moves, self.carry)).to(logits.device)
            with torch.autocast(logits.device.type, enabled=False):     # fp16 turns 1e-8 into 0
                ps = (logits.float() / kd_t).softmax(1)                  # [B, K1, R, X]
                fs = torch.einsum("brx,bkrx->bxk", occ.float(), ps).clamp_min(1e-8)
                ft = kd.to(fs.device).float()
                if ft.shape[1] != fs.shape[1]:                           # W/4 teachers, W/8 student (D122):
                    r = max(1, round(ft.shape[1] / fs.shape[1]))         # average r teacher columns per student column
                    ft = F.pad(ft, (0, 0, 0, (-ft.shape[1]) % r))
                    ft = ft.view(ft.shape[0], -1, r, ft.shape[2]).mean(2)
                    ft = F.pad(ft, (0, 0, 0, max(0, fs.shape[1] - ft.shape[1])))[:, : fs.shape[1]]
                kdl = (ft * (ft.clamp_min(1e-8).log() - fs.log())).sum((1, 2)).mean() * kd_t ** 2
            self.last_kd = float(kdl)
        # a line with fewer columns than it needs (one per character, plus a
        # blank between repeated ones) has no path: its loss is inf, and under
        # AMP one inf throws the whole step away. Leave such lines out, as
        # CTC's zero_infinity does (D101; only reachable with --fast x8)
        need = torch.tensor([len(t) + int((t[1:] == t[:-1]).sum()) for t in targets])
        keep = (need <= xl.cpu()).nonzero().flatten()
        if len(keep) < len(targets):
            if not len(keep):
                return log_c.sum() * 0
            k = keep.to(log_c.device)
            log_c, log_m, logits = log_c[k], log_m[k], logits[k]
            if mid is not None:
                mid = mid[k]
            targets, xl = [targets[i] for i in keep.tolist()], xl[keep.to(xl.device)]
        loss = path_loss(log_c, log_m, targets, xl, self.moves, self.carry)
        if mid is not None:
            a_c, a_m = self._aux_heads(mid)
            xa = (xl * self.xstride // 4).clamp(max=a_c.shape[2])     # the c3 grid has W/4 columns
            loss = loss + self.aux * path_loss(a_c, a_m, targets, xa, self.moves, self.carry)
        if kdl is not None:
            loss = loss + kd_w * kdl.to(loss.device)
        if self.shortcut:
            sc = logits.amax(2).permute(2, 0, 1).log_softmax(-1)  # [X, B, K1]
            tl = torch.tensor([len(t) for t in targets])
            loss = loss + self.shortcut * F.ctc_loss(
                sc.float().cpu(), torch.cat(targets), xl, tl,
                reduction="sum", zero_infinity=True) / len(targets)
        return loss


def _lse(ts):
    return torch.logsumexp(torch.stack(ts), 0)


def _ext(targets):
    L = max(len(t) for t in targets)
    S = 2 * L + 1
    ext = torch.zeros(len(targets), S, dtype=torch.long)
    for b, t in enumerate(targets):
        ext[b, 1: 2 * len(t): 2] = t
    skip = torch.zeros(len(targets), S, dtype=torch.bool)
    skip[:, 2:] = (ext[:, 2:] != 0) & (ext[:, 2:] != ext[:, :-2])
    return ext, skip


def path_loss_ref(log_c, log_m, targets, xl, moves, carry):
    """-log sum over paths of P(path, labels). Vectorised over (B, D, R, S).
    log_m: normalised move log-probs per previous dy, [B, D, R, X, nm]."""
    B, R, X, K1 = log_c.shape
    dev = log_c.device
    ext, skip = _ext(targets)
    S = ext.shape[1]
    ext, skip = ext.to(dev), skip.to(dev)
    emit = log_c.gather(3, ext[:, None, None, :].expand(B, R, X, S))
    emit = emit.permute(2, 0, 1, 3)[:, :, None]          # [X, B, 1, R, S]
    lm = log_m.permute(3, 0, 1, 2, 4)                    # [X, B, D, R, nm]
    D = log_m.shape[1]
    neg = torch.full((B, D, R, S), NEG, device=dev)
    start = neg.clone()
    start[:, D // 2, :, :2] = -math.log(R)
    neg_row = torch.full((B, 1, S), NEG, device=dev)
    skip_mask = torch.where(skip, 0.0, NEG)[:, None, None]
    alphas = []
    for x in range(X):
        groups = [[] for _ in range(D)]
        for mi, (d, v) in enumerate(moves):
            if x - d < 0:
                continue
            a = alphas[x - d] + lm[x - d][..., mi, None]    # [B, D, R, S]
            a = torch.logsumexp(a, 1)
            if v == 1:
                a = torch.cat([neg_row, a[:, :-1]], 1)
            elif v == -1:
                a = torch.cat([a[:, 1:], neg_row], 1)
            groups[v + 1 if carry else 0].append(a)
        trans = torch.stack([_lse(g) if g else neg[:, 0] for g in groups], 1)
        # CTC label transitions along S, then the start term
        t1 = F.pad(trans[..., :-1], (1, 0), value=NEG)
        t2 = F.pad(trans[..., :-2], (2, 0), value=NEG) + skip_mask
        trans = _lse([trans, t1, t2])
        if x < 3:
            trans = torch.logaddexp(trans, start)
        alphas.append(trans + emit[x])
    ends = []
    for b, t in enumerate(targets):
        s = 2 * len(t)
        xs = range(max(0, int(xl[b]) - 3), int(xl[b]))
        fin = torch.stack([alphas[x][b, :, :, s - 1: s + 1] for x in xs])
        ends.append(torch.logsumexp(fin.flatten(), 0))
    return -torch.stack(ends).mean()


def path_loss(log_c, log_m, targets, xl, moves, carry):
    """Same value as path_loss_ref, computed by the numba forward-backward."""
    from pathdp import PathNLL
    log_c, log_m = log_c.cpu(), log_m.cpu()   # the DP runs on the CPU
    B, R, X, K1 = log_c.shape
    ext, skip = _ext(targets)
    S = ext.shape[1]
    emit = log_c.gather(3, ext[:, None, None, :].expand(B, R, X, S))
    sl = np.array([2 * len(t) + 1 for t in targets], dtype=np.int64)
    xl = np.minimum(np.asarray(xl, dtype=np.int64), X)
    dd = np.array([m[0] for m in moves], dtype=np.int64)
    vv = np.array([m[1] for m in moves], dtype=np.int64)
    nll = PathNLL.apply(emit, log_m, skip.numpy(), xl, sl, dd, vv, carry)
    return nll.mean()


def frame_occ(log_m, xl, moves, carry):
    """Row occupancy P(r | x) per line from the move log-probs [B, D, R, X, nm]
    (decode._occupancy, as the marginal decoder), zero past each line's columns.
    Returns float32 [B, R, X]; no gradient (D111)."""
    import decode as DC
    lm = log_m.detach().float().cpu().double().numpy()
    B, _, R, X, _ = lm.shape
    dd = np.array([mv[0] for mv in moves], dtype=np.int32)
    vv = np.array([mv[1] for mv in moves], dtype=np.int32)
    occ = np.zeros((B, R, X), dtype=np.float32)
    ns = np.array([int(v) for v in xl], dtype=np.int64)
    Gs = DC._occupancy_batch(np.ascontiguousarray(lm), ns, dd, vv, carry, R)   # D201: lines in parallel
    for b in range(B):
        n = int(ns[b])
        G = Gs[b, :n]                                                          # [n, R]
        occ[b, :, :n] = (G / np.maximum(G.sum(1, keepdims=True), 1e-12)).T
    return occ


def frame_occ_ref(log_m, xl, moves, carry):
    """The serial frame_occ before D201, kept for the equality test."""
    import decode as DC
    lm = log_m.detach().float().cpu().double().numpy()
    B, _, R, X, _ = lm.shape
    dd = np.array([mv[0] for mv in moves], dtype=np.int32)
    vv = np.array([mv[1] for mv in moves], dtype=np.int32)
    occ = np.zeros((B, R, X), dtype=np.float32)
    for b in range(B):
        n = int(xl[b])
        G = DC._occupancy(np.ascontiguousarray(lm[b]), dd, vv, carry, n, R)   # [n, R]
        occ[b, :, :n] = (G / np.maximum(G.sum(1, keepdims=True), 1e-12)).T
    return occ


def teacher_frames(teachers, x, widths, t=1.0, amp=False):
    """Column frames [B, X, K1] of a teacher ensemble: each teacher's chars at
    temperature t averaged over rows with its own occupancy, then averaged over
    the teachers (probabilities). Zero past each line's columns (D111)."""
    fr = None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for m in teachers:
            _, log_m, logits = m(x)
            xl = ((widths + m.xstride - 1) // m.xstride).clamp(max=logits.shape[3])
            occ = torch.from_numpy(frame_occ(log_m, xl, m.moves, m.carry)).to(logits.device)
            with torch.autocast(logits.device.type, enabled=False):
                p = (logits.float() / t).softmax(1)                        # [B, K1, R, X]
                f = torch.einsum("brx,bkrx->bxk", occ.float(), p)
            fr = f if fr is None else fr + f
    return fr / len(teachers)


def ncols(m, w):
    """Feature-map columns for an input w px wide (W/4, or W/8 with fast x8)."""
    s = getattr(m, "xstride", 4)
    return (w + s - 1) // s


def build(kind, n_classes, **kw):
    if kind == "ctc":
        return CTCModel(n_classes, kw.get("size", "tiny"))
    return DMWD(n_classes, **kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def fit_to_state(model, sd):
    """2026-12-08 (D137, filter pruning): a pruned checkpoint keeps the standard args; its layer widths are read
    from the weight shapes. Resizes every Conv2d / BatchNorm2d whose shape differs from sd (in place, random
    values: load_state_dict follows) and fixes the MixDW splits. Returns the number of resized layers."""
    n = 0
    for name, mod in model.named_modules():
        w = sd.get(name + ".weight")
        if w is None or not isinstance(mod, (nn.Conv2d, nn.BatchNorm2d)) or w.shape == mod.weight.shape:
            continue
        dev, n = mod.weight.device, n + 1
        if isinstance(mod, nn.Conv2d):
            dw = mod.groups > 1
            assert not dw or mod.groups == mod.in_channels, name
            mod.out_channels = w.shape[0]
            mod.groups = w.shape[0] if dw else 1
            mod.in_channels = w.shape[0] if dw else w.shape[1]
            mod.weight = nn.Parameter(torch.zeros(w.shape, device=dev))
            if mod.bias is not None:
                mod.bias = nn.Parameter(torch.zeros(w.shape[0], device=dev))
        else:
            mod.num_features = w.shape[0]
            mod.weight = nn.Parameter(torch.ones(w.shape[0], device=dev))
            mod.bias = nn.Parameter(torch.zeros(w.shape[0], device=dev))
            mod.running_mean = torch.zeros(w.shape[0], device=dev)
            mod.running_var = torch.ones(w.shape[0], device=dev)
    for mod in model.modules():
        if isinstance(mod, MixDW):
            mod.split = [c.in_channels for c in mod.convs]
    return n
