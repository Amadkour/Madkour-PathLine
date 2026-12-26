"""Path selection for DMWD (spec section 4) and greedy CTC for the baseline.

Viterbi over states (x, r, previous dy). The node score is the best character
log-score of the cell; labels are read along the best path and collapsed
like CTC (repeats merged, blanks dropped). Cost: X * R * 3 * n_moves.
"""

import math

import numba
import numpy as np


@numba.njit(cache=True)
def _viterbi(node, log_m, dd, vv, carry, X):
    R = node.shape[0]
    D = 3 if carry else 1
    nm = dd.shape[0]
    V = np.full((X, D, R), -1e30, dtype=np.float32)
    bx = np.full((X, D, R), -1, dtype=np.int32)
    bd = np.zeros((X, D, R), dtype=np.int32)
    br = np.zeros((X, D, R), dtype=np.int32)
    s0 = -math.log(R)
    for x in range(X):
        if x < 3:
            for r in range(R):
                V[x, D // 2, r] = s0 + node[r, x]
        for m in range(nm):
            d = dd[m]
            v = vv[m]
            xs = x - d
            if xs < 0:
                continue
            nd = v + 1 if carry else 0
            for pd in range(D):
                for rs in range(R):
                    r = rs + v
                    if r < 0 or r >= R:
                        continue
                    sc = V[xs, pd, rs] + log_m[pd, rs, xs, m] + node[r, x]
                    if sc > V[x, nd, r]:
                        V[x, nd, r] = sc
                        bx[x, nd, r] = xs
                        bd[x, nd, r] = pd
                        br[x, nd, r] = rs
    best = -1e30
    cx, cd, cr = 0, 0, 0
    for x in range(max(0, X - 3), X):
        for d in range(D):
            for r in range(R):
                if V[x, d, r] > best:
                    best = V[x, d, r]
                    cx, cd, cr = x, d, r
    path = np.zeros((X, 2), dtype=np.int32)
    n = 0
    while cx >= 0:
        path[n, 0] = cx
        path[n, 1] = cr
        n += 1
        px, pd, pr = bx[cx, cd, cr], bd[cx, cd, cr], br[cx, cd, cr]
        cx, cd, cr = px, pd, pr
    return path[:n][::-1].copy()


def collapse(ids):
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


def viterbi(log_c, log_m, moves, carry, X, ink=0.0):
    """log_c [R, X, K1], log_m [D, R, X, nm] (numpy, one line). Returns ids, path.

    ink: weight of the log(1 - p_blank) bonus on each visited cell. Without it
    the best path can step over letters through confident blank cells and read
    nothing (D20); tune it on the validation split only."""
    pb = np.exp(log_c[..., 0])
    node = (log_c.max(-1) + ink * np.log(np.clip(1 - pb, 1e-6, 1))
            ).astype(np.float32)
    lab = log_c.argmax(-1)
    dd = np.array([m[0] for m in moves], dtype=np.int32)
    vv = np.array([m[1] for m in moves], dtype=np.int32)
    path = _viterbi(np.ascontiguousarray(node[:, :X]),
                    np.ascontiguousarray(log_m.astype(np.float32)),
                    dd, vv, carry, X)
    return collapse(lab[path[:, 1], path[:, 0]]), path


def greedy(log_probs, X):
    """log_probs [X, K1] for one line."""
    return collapse(log_probs[:X].argmax(-1))


# ---- Path-marginal decoder (D40) -------------------------------------------
# Instead of the single best path, sum over all paths like the training loss:
# 1. forward-backward over the move lattice (x, prev dy, r) gives, per cell,
#    the posterior that the reading path visits it;
# 2. each column x becomes one soft frame: with weight w(x) = P(column
#    visited) it emits sum_r P(r | x) p(k | x, r), otherwise it is skipped
#    (transparent: does not separate repeats);
# 3. CTC prefix beam search over these frames.


@numba.njit(cache=True)
def _lse(a, b):
    if a < b:
        a, b = b, a
    if b <= -1e29:
        return a
    return a + math.log1p(math.exp(b - a))


@numba.njit(cache=True)
def _occupancy(log_m, dd, vv, carry, X, R):
    D = 3 if carry else 1
    nm = dd.shape[0]
    A = np.full((X, D, R), -1e30)
    B = np.full((X, D, R), -1e30)
    s0 = -math.log(R)
    for x in range(X):
        if x < 3:
            for r in range(R):
                A[x, D // 2, r] = _lse(A[x, D // 2, r], s0)
        for m in range(nm):
            xs = x - dd[m]
            if xs < 0:
                continue
            nd = vv[m] + 1 if carry else 0
            for pd in range(D):
                for rs in range(R):
                    r = rs + vv[m]
                    if r < 0 or r >= R or A[xs, pd, rs] <= -1e29:
                        continue
                    A[x, nd, r] = _lse(A[x, nd, r], A[xs, pd, rs] + log_m[pd, rs, xs, m])
    for x in range(max(0, X - 3), X):
        for d in range(D):
            for r in range(R):
                B[x, d, r] = 0.0
    for x in range(X - 1, -1, -1):
        for m in range(nm):
            xn = x + dd[m]
            if xn >= X:
                continue
            nd = vv[m] + 1 if carry else 0
            for pd in range(D):
                for rs in range(R):
                    r = rs + vv[m]
                    if r < 0 or r >= R or B[xn, nd, r] <= -1e29:
                        continue
                    B[x, pd, rs] = _lse(B[x, pd, rs], log_m[pd, rs, x, m] + B[xn, nd, r])
    Z = -1e30
    for x in range(max(0, X - 3), X):
        for d in range(D):
            for r in range(R):
                Z = _lse(Z, A[x, d, r])
    G = np.zeros((X, R))
    for x in range(X):
        for d in range(D):
            for r in range(R):
                s = A[x, d, r] + B[x, d, r]
                if s > -1e29:
                    G[x, r] += math.exp(s - Z)
    return G


@numba.njit(parallel=True, cache=True)
def _occupancy_batch(lm, xl, dd, vv, carry, R):
    """D201: _occupancy for every line of a batch, lines in parallel. Each line
    runs the same serial kernel on its own slice, so the result is bit-identical
    to calling _occupancy line by line. Returns G [B, Xmax, R] (zero past xl)."""
    B = lm.shape[0]
    Xm = lm.shape[3]
    out = np.zeros((B, Xm, R))
    for b in numba.prange(B):
        n = xl[b]
        if n > 0:
            out[b, :n, :] = _occupancy(np.ascontiguousarray(lm[b]), dd, vv, carry, n, R)
    return out


@numba.njit(cache=True)
def _occupancy_fast(pm, dd, vv, carry, X, R):
    """_occupancy in probability space with one scale factor per column (D125): the same forward-backward
    sums as multiply-adds instead of log-sum-exps. pm = exp(log_m), float64 [D, R, X, nm]."""
    D = 3 if carry else 1
    nm = dd.shape[0]
    A = np.zeros((X, D, R))
    B = np.zeros((X, D, R))
    SA = np.zeros(X)                 # log of the true/scaled ratio of A[x]
    SB = np.zeros(X)
    p0 = 1.0 / R
    for x in range(X):
        ref = SA[x - 1] if x > 0 else 0.0
        if x < 3:
            for r in range(R):
                A[x, D // 2, r] += p0 * math.exp(-ref)
        for m in range(nm):
            xs = x - dd[m]
            if xs < 0:
                continue
            f = math.exp(SA[xs] - ref)
            nd = vv[m] + 1 if carry else 0
            for pd in range(D):
                for rs in range(R):
                    r = rs + vv[m]
                    if r < 0 or r >= R:
                        continue
                    a = A[xs, pd, rs]
                    if a > 0.0:
                        A[x, nd, r] += a * f * pm[pd, rs, xs, m]
        n = 0.0
        for d in range(D):
            for r in range(R):
                n += A[x, d, r]
        if n > 0.0:
            for d in range(D):
                for r in range(R):
                    A[x, d, r] /= n
            SA[x] = ref + math.log(n)
        else:
            SA[x] = ref
    for x in range(X - 1, -1, -1):
        ref = SB[x + 1] if x < X - 1 else 0.0
        if x >= X - 3:
            for d in range(D):
                for r in range(R):
                    B[x, d, r] += math.exp(-ref)
        for m in range(nm):
            xn = x + dd[m]
            if xn >= X:
                continue
            f = math.exp(SB[xn] - ref)
            nd = vv[m] + 1 if carry else 0
            for pd in range(D):
                for rs in range(R):
                    r = rs + vv[m]
                    if r < 0 or r >= R:
                        continue
                    b = B[xn, nd, r]
                    if b > 0.0:
                        B[x, pd, rs] += pm[pd, rs, x, m] * b * f
        n = 0.0
        for d in range(D):
            for r in range(R):
                n += B[x, d, r]
        if n > 0.0:
            for d in range(D):
                for r in range(R):
                    B[x, d, r] /= n
            SB[x] = ref + math.log(n)
        else:
            SB[x] = ref
    lz = -1e300
    for x in range(max(0, X - 3), X):
        s = 0.0
        for d in range(D):
            for r in range(R):
                s += A[x, d, r]
        if s > 0.0:
            v = SA[x] + math.log(s)
            lz = v if lz < -1e299 else max(lz, v) + math.log1p(math.exp(-abs(lz - v)))
    G = np.zeros((X, R))
    for x in range(X):
        k = SA[x] + SB[x] - lz
        for d in range(D):
            for r in range(R):
                ab = A[x, d, r] * B[x, d, r]
                if ab > 0.0:
                    G[x, r] += ab * math.exp(k)
    return G


def _prefix_beam(frames, w, beam, topk):
    """frames [X, K1] probabilities, w [X] visit weights. Returns ids."""
    beams = {(): (1.0, 0.0)}                     # prefix -> (p_blank, p_nonblank)
    for x in range(frames.shape[0]):
        q, wx = frames[x], w[x]
        if wx < 1e-4:
            continue
        cand = np.argsort(q)[-topk:]
        nb = {}
        for pre, (pb, pnb) in beams.items():
            tot = pb + pnb
            e = nb.setdefault(pre, [0.0, 0.0])
            e[0] += pb * (1 - wx) + tot * wx * q[0]      # skipped, or blank
            e[1] += pnb * (1 - wx)
            last = pre[-1] if pre else -1
            for k in cand:
                if k == 0:
                    continue
                pk = wx * q[k]
                if k == last:
                    e[1] += pnb * pk                      # repeat merges
                    n = nb.setdefault(pre + (k,), [0.0, 0.0])
                    n[1] += pb * pk                       # blank-separated repeat
                else:
                    n = nb.setdefault(pre + (k,), [0.0, 0.0])
                    n[1] += tot * pk
        best = sorted(nb.items(), key=lambda t: -(t[1][0] + t[1][1]))[:beam]
        s = sum(v[0] + v[1] for _, v in best) or 1.0
        beams = {k: (v[0] / s, v[1] / s) for k, v in best}
    return list(max(beams.items(), key=lambda t: t[1][0] + t[1][1])[0])


# D102: the prefix beam in numba, same result as _prefix_beam (checked on 900
# lines of two models, 0 differences), about 6x faster; _prefix_beam stays
# as the readable reference.
@numba.njit(cache=True)
def _prefix_beam_nb(frames, w, beam, topk):
    """numba port of _prefix_beam with the same arithmetic, the same tie order
    (dict insertion order, stable sort) and the same result."""
    X, K1 = frames.shape
    L = X + 1
    NB = beam * (topk + 1) + beam
    # current beams
    btok = np.zeros((beam, L), dtype=np.int64)
    blen = np.zeros(beam, dtype=np.int64)
    bpb = np.zeros(beam)
    bpnb = np.zeros(beam)
    nbeam = 1
    bpb[0] = 1.0
    # candidates of one step, in insertion order
    ctok = np.zeros((NB, L), dtype=np.int64)
    clen = np.zeros(NB, dtype=np.int64)
    cpb = np.zeros(NB)
    cpnb = np.zeros(NB)
    for x in range(X):
        wx = w[x]
        if wx < 1e-4:
            continue
        q = frames[x]
        order = np.argsort(q)
        cand = order[K1 - topk:]
        nc = 0
        for b in range(nbeam):
            pb = bpb[b]
            pnb = bpnb[b]
            tot = pb + pnb
            # e = nb.setdefault(pre)
            e = -1
            for c in range(nc):
                if clen[c] == blen[b]:
                    same = True
                    for i in range(blen[b]):
                        if ctok[c, i] != btok[b, i]:
                            same = False
                            break
                    if same:
                        e = c
                        break
            if e < 0:
                e = nc
                clen[e] = blen[b]
                for i in range(blen[b]):
                    ctok[e, i] = btok[b, i]
                cpb[e] = 0.0
                cpnb[e] = 0.0
                nc += 1
            cpb[e] += pb * (1 - wx) + tot * wx * q[0]
            cpnb[e] += pnb * (1 - wx)
            last = btok[b, blen[b] - 1] if blen[b] > 0 else -1
            for j in range(topk):
                k = cand[j]
                if k == 0:
                    continue
                pk = wx * q[k]
                # n = nb.setdefault(pre + (k,))
                n = -1
                for c in range(nc):
                    if clen[c] == blen[b] + 1 and ctok[c, blen[b]] == k:
                        same = True
                        for i in range(blen[b]):
                            if ctok[c, i] != btok[b, i]:
                                same = False
                                break
                        if same:
                            n = c
                            break
                if n < 0:
                    n = nc
                    clen[n] = blen[b] + 1
                    for i in range(blen[b]):
                        ctok[n, i] = btok[b, i]
                    ctok[n, blen[b]] = k
                    cpb[n] = 0.0
                    cpnb[n] = 0.0
                    nc += 1
                if k == last:
                    cpnb[e] += pnb * pk
                    cpnb[n] += pb * pk
                else:
                    cpnb[n] += tot * pk
        score = np.empty(nc)
        for c in range(nc):
            score[c] = -(cpb[c] + cpnb[c])
        idx = np.argsort(score, kind="mergesort")      # stable, like sorted()
        nbeam = min(beam, nc)
        s = 0.0
        for t in range(nbeam):
            c = idx[t]
            s += cpb[c] + cpnb[c]
        if s == 0.0:
            s = 1.0
        for t in range(nbeam):
            c = idx[t]
            blen[t] = clen[c]
            for i in range(clen[c]):
                btok[t, i] = ctok[c, i]
            bpb[t] = cpb[c] / s
            bpnb[t] = cpnb[c] / s
    best = 0
    for t in range(1, nbeam):
        if bpb[t] + bpnb[t] > bpb[best] + bpnb[best]:
            best = t
    return btok[best, :blen[best]].copy()


def marginal(log_c, log_m, moves, carry, X, beam=8, topk=8):
    """log_c [R, X, K1], log_m [D, R, X, nm] for one line. Returns ids, G."""
    R = log_c.shape[0]
    dd = np.array([m[0] for m in moves], dtype=np.int32)
    vv = np.array([m[1] for m in moves], dtype=np.int32)
    # D125: probability-space occupancy (same G to ~1e-14) and float32 exp: ~4 ms less per line
    G = _occupancy_fast(np.exp(log_m.astype(np.float64)), dd, vv, carry, X, R)   # [X, R]
    w = np.clip(G.sum(1), 0, 1)
    pr = G / np.maximum(G.sum(1, keepdims=True), 1e-12)          # P(r | x)
    c = np.exp(log_c[:, :X].astype(np.float32))                   # [R, X, K1]
    frames = np.einsum("xr,rxk->xk", pr, c.astype(np.float64))
    ids = _prefix_beam_nb(np.ascontiguousarray(frames), np.ascontiguousarray(w), beam, topk)
    return [int(i) for i in ids], G


def marginal_ref(log_c, log_m, moves, carry, X, beam=8, topk=8):
    """marginal() before D125 (log-space occupancy, float64 exp), kept to check the fast path."""
    R = log_c.shape[0]
    dd = np.array([m[0] for m in moves], dtype=np.int32)
    vv = np.array([m[1] for m in moves], dtype=np.int32)
    G = _occupancy(np.ascontiguousarray(log_m.astype(np.float64)), dd, vv,
                   carry, X, R)                                   # [X, R]
    w = np.clip(G.sum(1), 0, 1)
    pr = G / np.maximum(G.sum(1, keepdims=True), 1e-12)          # P(r | x)
    c = np.exp(log_c[:, :X].astype(np.float64))                   # [R, X, K1]
    frames = np.einsum("xr,rxk->xk", pr, c)
    ids = _prefix_beam_nb(np.ascontiguousarray(frames), np.ascontiguousarray(w), beam, topk)
    return [int(i) for i in ids], G


# ---- fable_review R2: n-best list for exact rescoring ------------------------
# The prefix beam is an approximation (one soft frame per column); the exact
# path likelihood of a text is what training maximises (model.path_loss). The
# beam already holds several prefixes at the end: return them all, so the
# caller can pick the one the exact likelihood prefers (one model: evaluate.py
# --decoder marginal_rs; an ensemble: ens_balanced.py --nbest N).


def _prefix_beam_all(frames, w, beam, topk):
    """_prefix_beam, but returns every final prefix, most probable first."""
    beams = {(): (1.0, 0.0)}
    for x in range(frames.shape[0]):
        q, wx = frames[x], w[x]
        if wx < 1e-4:
            continue
        cand = np.argsort(q)[-topk:]
        nb = {}
        for pre, (pb, pnb) in beams.items():
            tot = pb + pnb
            e = nb.setdefault(pre, [0.0, 0.0])
            e[0] += pb * (1 - wx) + tot * wx * q[0]
            e[1] += pnb * (1 - wx)
            last = pre[-1] if pre else -1
            for k in cand:
                if k == 0:
                    continue
                pk = wx * q[k]
                if k == last:
                    e[1] += pnb * pk
                    n = nb.setdefault(pre + (k,), [0.0, 0.0])
                    n[1] += pb * pk
                else:
                    n = nb.setdefault(pre + (k,), [0.0, 0.0])
                    n[1] += tot * pk
        best = sorted(nb.items(), key=lambda t: -(t[1][0] + t[1][1]))[:beam]
        s = sum(v[0] + v[1] for _, v in best) or 1.0
        beams = {k: (v[0] / s, v[1] / s) for k, v in best}
    return [[int(i) for i in k] for k, _ in
            sorted(beams.items(), key=lambda t: -(t[1][0] + t[1][1]))]


def marginal_nbest(log_c, log_m, moves, carry, X, beam=8, topk=8, n=4):
    """Like marginal(), but returns up to n texts (id lists), best first; the
    first one is marginal()'s answer."""
    R = log_c.shape[0]
    dd = np.array([m[0] for m in moves], dtype=np.int32)
    vv = np.array([m[1] for m in moves], dtype=np.int32)
    G = _occupancy(np.ascontiguousarray(log_m.astype(np.float64)), dd, vv,
                   carry, X, R)
    w = np.clip(G.sum(1), 0, 1)
    pr = G / np.maximum(G.sum(1, keepdims=True), 1e-12)
    c = np.exp(log_c[:, :X].astype(np.float64))
    frames = np.einsum("xr,rxk->xk", pr, c)
    return _prefix_beam_all(frames, w, max(beam, n), topk)[:n]
