"""Fast forward-backward for the DMWD path loss (numba, CPU, parallel over batch).

Same model as model.path_loss_ref, in scaled linear space (HMM scaling).
lm holds the NORMALISED move log-probs per previous dy: [B, D, R, X, nm]
(D = 3 with the carried-forward hypothesis, else 1). Returns log Z per line
and the gradients of log Z with respect to the gathered label emissions and lm.
"""

import math

import numba
import numpy as np
import torch
from numba import prange


@numba.njit(parallel=True, cache=True)
def _dp(emit, lm, skip, xl, sl, dd, vv, carry):
    B, R, X, S = emit.shape
    D = lm.shape[1]
    nm = dd.shape[0]
    logz = np.zeros(B)
    g_e = np.zeros(emit.shape, dtype=np.float32)
    g_m = np.zeros(lm.shape, dtype=np.float32)
    for b in prange(B):
        Xb, Sb = xl[b], sl[b]
        E = np.exp(emit[b, :, :Xb, :Sb].astype(np.float64))
        W = np.exp(lm[b, :, :, :Xb, :].astype(np.float64))   # [D, R, Xb, nm]
        A = np.zeros((Xb, D, R, Sb))
        logC = np.zeros(Xb)
        acc = np.zeros((D, R, Sb))
        T = np.zeros((D, R, Sb))
        for x in range(Xb):
            acc[:] = 0.0
            lcp = logC[x - 1] if x > 0 else 0.0
            for m in range(nm):
                d, v = dd[m], vv[m]
                xs = x - d
                if xs < 0:
                    continue
                f = math.exp(logC[xs] - lcp)
                nd = v + 1 if carry else 0
                for pd in range(D):
                    for rs in range(R):
                        for j in range(Sb):
                            t = A[xs, pd, rs, j]
                            if j >= 1:
                                t += A[xs, pd, rs, j - 1]
                            if j >= 2 and skip[b, j]:
                                t += A[xs, pd, rs, j - 2]
                            T[pd, rs, j] = t
                for rs in range(R):
                    r = rs + v
                    if r < 0 or r >= R:
                        continue
                    for pd in range(D):
                        c = f * W[pd, rs, xs, m]
                        for j in range(Sb):
                            acc[nd, r, j] += c * T[pd, rs, j]
            if x < 3:
                st = math.exp(-lcp) / R
                for r in range(R):
                    for j in range(min(2, Sb)):
                        acc[D // 2, r, j] += st
            tot = 0.0
            for d in range(D):
                for r in range(R):
                    for j in range(Sb):
                        val = acc[d, r, j] * E[r, x, j]
                        A[x, d, r, j] = val
                        tot += val
            if tot <= 0.0:
                tot = 1e-300
            A[x] /= tot
            logC[x] = lcp + math.log(tot)
        # log Z over the end states
        best = -1e300
        terms = np.full(3, -1e300)
        k = 0
        for x in range(max(0, Xb - 3), Xb):
            s = 0.0
            for d in range(D):
                for r in range(R):
                    s += A[x, d, r, Sb - 1]
                    if Sb >= 2:
                        s += A[x, d, r, Sb - 2]
            if s > 0:
                terms[k] = logC[x] + math.log(s)
                best = max(best, terms[k])
            k += 1
        tz = 0.0
        for i in range(3):
            if terms[i] > -1e299:
                tz += math.exp(terms[i] - best)
        lz = best + math.log(tz)
        logz[b] = lz
        # backward pass
        Bt = np.zeros((Xb, D, R, Sb))
        Bm = np.zeros(Sb)
        for xs in range(Xb - 1, -1, -1):
            if xs >= Xb - 3:
                e = math.exp(logC[xs] - lz)
                for d in range(D):
                    for r in range(R):
                        Bt[xs, d, r, Sb - 1] += e
                        if Sb >= 2:
                            Bt[xs, d, r, Sb - 2] += e
            for m in range(nm):
                x = xs + dd[m]
                if x >= Xb:
                    continue
                v = vv[m]
                nd = v + 1 if carry else 0
                fac = math.exp(logC[xs] - logC[x])
                for rs in range(R):
                    r = rs + v
                    if r < 0 or r >= R:
                        continue
                    for j in range(Sb):
                        h = E[r, x, j] * Bt[x, nd, r, j]
                        if j + 1 < Sb:
                            h += E[r, x, j + 1] * Bt[x, nd, r, j + 1]
                        if j + 2 < Sb and skip[b, j + 2]:
                            h += E[r, x, j + 2] * Bt[x, nd, r, j + 2]
                        Bm[j] = h
                    for pd in range(D):
                        c = fac * W[pd, rs, xs, m]
                        q = 0.0
                        for j in range(Sb):
                            Bt[xs, pd, rs, j] += c * Bm[j]
                            q += A[xs, pd, rs, j] * Bm[j]
                        g_m[b, pd, rs, xs, m] += c * q
        for x in range(Xb):
            for d in range(D):
                for r in range(R):
                    for j in range(Sb):
                        g_e[b, r, x, j] += A[x, d, r, j] * Bt[x, d, r, j]
    return logz, g_e, g_m


class PathNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, emit, lm, skip, xl, sl, dd, vv, carry):
        lz, ge, gm = _dp(emit.detach().cpu().float().numpy(),
                         lm.detach().cpu().float().numpy(), skip, xl, sl,
                         dd, vv, carry)
        dev = emit.device
        ctx.save_for_backward(torch.from_numpy(ge).to(dev),
                              torch.from_numpy(gm).to(dev))
        return torch.from_numpy(-lz).float().to(dev)

    @staticmethod
    def backward(ctx, g):
        ge, gm = ctx.saved_tensors
        gb = g.to(ge.device)
        return (-ge * gb[:, None, None, None], -gm * gb[:, None, None, None, None],
                None, None, None, None, None, None)
