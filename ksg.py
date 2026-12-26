"""
Estimate pairwise mutual information using the
Kraskov-Stögbauer-Grassberger estimator (algorithm 1).

The estimator uses four nearest neighbors by default and the
maximum norm in the joint coordinate space. Periodic coordinates
are treated using circular distances.

Each coordinate is normalized using its root-mean-square
pairwise distance divided by sqrt(2). For nonperiodic variables,
this is equivalent to the population standard deviation.

Mutual information is reported in nats. Negative estimates
arising from finite sampling are retained.

Nearest-neighbor searches use scipy.spatial.cKDTree.

Reference
---------
Kraskov, A., Stögbauer, H., and Grassberger, P.
Estimating mutual information.
Physical Review E 69, 066138 (2004).
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

KNN = 4
TWO_PI = 2.0 * np.pi


def rms_pair_scale(v, circular, chunk=2000):
    """sqrt(mean over all n^2 pairs of d^2 / 2), d linear or circular."""
    v = np.asarray(v, float)
    if not circular:
        return max(np.sqrt(np.mean((v - v.mean()) ** 2)), 1e-12)   # = population std
    n, acc = len(v), 0.0
    for a in range(0, n, chunk):
        d = np.abs(v[a:a + chunk, None] - v[None, :])
        d = np.minimum(d, TWO_PI - d)
        acc += (d ** 2).sum()
    return max(np.sqrt(acc / n ** 2 / 2.0), 1e-12)


def prepare(v, circular, scale=None):
    """Scaled 1-D coordinate in [0, L) and its box length L for cKDTree(boxsize=...)."""
    v = np.asarray(v, float)
    s = rms_pair_scale(v, circular) if scale is None else scale
    if circular:
        z = np.mod(v + np.pi, TWO_PI) / s
        L = TWO_PI / s
        z[z >= L] = 0.0                      # mod can return L in floating point
    else:
        z = (v - v.min()) / s
        L = 3.0 * (z.max() + 1.0)            # > 2 x range: the wrap never gives a shorter distance
    return z, L


def ksg(zx, Lx, zy, Ly, k=KNN):
    """I(X;Y) in nats from prepared coordinates (see prepare)."""
    n = len(zx)
    tree = cKDTree(np.column_stack([zx, zy]), boxsize=[Lx, Ly])
    d, _ = tree.query(np.column_stack([zx, zy]), k=k + 1, p=np.inf)
    eps = d[:, k]
    r = np.nextafter(eps, 0.0)               # strict '<'
    nx = cKDTree(zx[:, None], boxsize=[Lx]).query_ball_point(zx[:, None], r, p=np.inf,
                                                              return_length=True)
    ny = cKDTree(zy[:, None], boxsize=[Ly]).query_ball_point(zy[:, None], r, p=np.inf,
                                                              return_length=True)
    return digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))


def mi_matrix(X, circular, k=KNN, perm_rng=None):
    """Pairwise KSG matrix of the columns of X (n, d); diagonal NaN.

    perm_rng: if given, the second variable of every pair is randomly permuted (independence
    null with the same marginals)."""
    n, dd = X.shape
    prep = [prepare(X[:, c], circular[c]) for c in range(dd)]
    M = np.full((dd, dd), np.nan)
    for i in range(dd):
        for j in range(i + 1, dd):
            zy, Ly = prep[j]
            if perm_rng is not None:
                zy = zy[perm_rng.permutation(n)]
            M[i, j] = M[j, i] = ksg(prep[i][0], prep[i][1], zy, Ly, k)
    return M
