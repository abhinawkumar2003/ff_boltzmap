"""
Mutual information analysis using the KSG estimator.

Includes permutation-based significance testing and uncertainty
estimation from random half-samples of the reference ensemble.
"""

import copy
from multiprocessing import get_context

import numpy as np
import ksg

KNN = 4
N_NULL = 2000
N_HALF = 40
Z = 1.96
TABLES = ("within", "cross")

_W = {}


def _init(arrays):
    _W.clear()
    _W.update(arrays)


def _prep(task):
    key, c = task
    z, L = ksg.prepare(_W[key][:, c], bool(_W["__circ"][c]))
    return key, c, z, L


def _mi(task):
    """KSG of coordinates i, j of prepared array key; mode 'perm': second variable permuted by idx (null);
    'sub': both restricted to the rows idx (half-split, full-set scale as the published D[...][np.ix_(a, a)])."""
    key, i, j, mode, idx = task
    Zk, Lk = _W[key + "__Z"], _W[key + "__L"]
    zx, zy = Zk[:, i], Zk[:, j]
    if mode == "perm":
        zy = zy[idx]
    elif mode == "sub":
        zx, zy = zx[idx], zy[idx]
    return float(ksg.ksg(zx, Lk[i], zy, Lk[j], KNN))


def make_pool(arrays, procs):
    return get_context("spawn").Pool(procs, initializer=_init, initargs=(arrays,))


def pmap(pool, fn, tasks, procs):
    return pool.map(fn, tasks, chunksize=max(1, len(tasks) // (procs * 16)))


def prepare_all(F, circ, procs):
    arrays = dict(F)
    arrays["__circ"] = circ
    d = len(circ)
    tasks = [(k, c) for k in F for c in range(d)]
    got = {k: [None] * d for k in F}
    with make_pool(arrays, procs) as pool:
        for k, c, z, L in pmap(pool, _prep, tasks, procs):
            got[k][c] = (z, L)
    P = {}
    for k, v in got.items():
        P[k + "__Z"] = np.column_stack([z for z, _ in v])
        P[k + "__L"] = np.array([L for _, L in v])
    return P


def protocol(P, keys, N, d, bidx, procs, sigma_rows=None):
    """mi_withinbead_table.py / mi_crossbead_table.py on prepared arrays P (keys: role -> array key).

    sigma_rows: table -> list of (i, j) whose sigma and tier values are computed; None = the significant pairs (as
    published). The RNG protocol is the published one: default_rng(0), 2000 x (integers(0, d, 2), permutation(N)) for
    the null; then, per table, the same stream continues with 40 permutations per significant pair in decreasing
    reference MI. Pairs of sigma_rows that are not significant continue the stream afterwards, in row order."""
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(N_NULL):
        i, j = rng.integers(0, d, 2)
        p = rng.permutation(N)
        draws.append((int(i), int(j), p.astype(np.int32)))
    state = copy.deepcopy(rng.bit_generator.state)
    ref = keys["reference"]
    pairs_all = [(i, j) for i in range(d) for j in range(i + 1, d)]
    with make_pool(P, procs) as pool:
        null = np.array(pmap(pool, _mi, [(ref, i, j, "perm", p) for i, j, p in draws], procs))
        thr = float(np.percentile(null, 99.9))
        mall = np.array(pmap(pool, _mi, [(ref, i, j, None, None) for i, j in pairs_all], procs))
        M = np.full((d, d), np.nan)
        for (i, j), v in zip(pairs_all, mall):
            M[i, j] = M[j, i] = v
        out = dict(null=null, thr=thr, Mref=M, null_ij=np.array([(i, j) for i, j, _ in draws]))
        for t in TABLES:
            pairs = [(i, j) for (i, j) in pairs_all if (bidx[i] == bidx[j]) == (t == "within")]
            mref = np.array([M[i, j] for i, j in pairs])
            sig = np.where(mref > thr)[0]
            sel = sig[np.argsort(-mref[sig])]
            want = [pairs[s] for s in sel] if sigma_rows is None else [tuple(r) for r in sigma_rows[t]]
            wantset = set(want)
            rng_t = np.random.default_rng(0)
            rng_t.bit_generator.state = copy.deepcopy(state)
            halves = {}
            for s in sel:
                hv = []
                for _ in range(N_HALF):
                    pp = rng_t.permutation(N)
                    hv.append((pp[:N // 2].astype(np.int32), pp[N // 2:].astype(np.int32)))
                if pairs[s] in wantset:
                    halves[pairs[s]] = hv
            extra = [pr for pr in want if pr not in halves]
            for pr in extra:
                hv = []
                for _ in range(N_HALF):
                    pp = rng_t.permutation(N)
                    hv.append((pp[:N // 2].astype(np.int32), pp[N // 2:].astype(np.int32)))
                halves[pr] = hv
            tasks = [(ref, i, j, "sub", h) for (i, j) in want for a, b in halves[(i, j)] for h in (a, b)]
            hvals = np.array(pmap(pool, _mi, tasks, procs)).reshape(len(want), 2 * N_HALF)
            roles = [r for r in keys if r != "reference"]
            tv = np.array(pmap(pool, _mi, [(keys[r], i, j, None, None) for r in roles for i, j in want], procs))
            tv = tv.reshape(len(roles), len(want))
            out[t] = dict(pairs=pairs, mref=mref, sel=sel, rows=want, extra=extra, half=hvals,
                          sd=hvals.std(axis=1) / np.sqrt(2.0), ref=np.array([M[i, j] for i, j in want]),
                          tiers={r: tv[k] for k, r in enumerate(roles)})
    return out


def verdict_full(v, m, sd):
    """The number scripts: ok if m - 1.96 sd <= v <= m + 1.96 sd (full precision)."""
    lo, hi = m - Z * sd, m + Z * sd
    return "ok" if lo <= v <= hi else ("under" if v < lo else "over")


def verdict_printed(v4, m3, sd3):
    """The renderer's classify() on the printed literals (mean, sigma 3 dp; tier value 4 dp)."""
    if v4 < m3 - Z * sd3:
        return "under"
    if v4 > m3 + Z * sd3:
        return "over"
    return "ok"


def pairwise_matrices(F, circular, workers=4):
    """Compute symmetric pairwise KSG matrices in nats."""
    d = len(circular)
    pairs = list(zip(*np.triu_indices(d, 1)))

    prepared = prepare_all(F, circular, workers)
    results = {}

    with make_pool(prepared, workers) as pool:
        for key in F:
            tasks = [
                (key, int(i), int(j), None, None)
                for i, j in pairs
            ]

            values = pmap(pool, _mi, tasks, workers)

            M = np.full((d, d), np.nan)

            for (i, j), value in zip(pairs, values):
                M[i, j] = M[j, i] = value

            results[key] = M

    return results
