"""
Minimal Vietoris-Rips persistent homology (H0, H1) over GF(2), computed with
the standard unified boundary-matrix reduction algorithm (Edelsbrunner-Letscher-
Zomorodian / Zomorodian-Carlsson), including 0-simplices (vertices) so that
H0 and H1 pairings come out of a single, correct reduction pass.

No external TDA library (ripser/gudhi) is available in this sandboxed
environment, so this is implemented directly. Sparsified via a distance
cutoff percentile to keep triangle counts tractable for point clouds of a
few dozen points.
"""
import numpy as np
from itertools import combinations


def pairwise_dist(points):
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def rips_persistence(points, cutoff_pct=100):
    """
    Compute H0 and H1 persistence diagrams for a Vietoris-Rips filtration
    built on `points`, sparsified to edges/triangles below the `cutoff_pct`
    percentile of pairwise distances.

    Returns dict {0: [(birth, death), ...], 1: [(birth, death), ...]}
    Essential (never-killed) classes are capped at the cutoff distance.
    """
    n = points.shape[0]
    D = pairwise_dist(points)
    iu = np.triu_indices(n, k=1)
    all_d = D[iu]
    cutoff = np.percentile(all_d, cutoff_pct)

    edges_full = sorted(zip(all_d, zip(*iu)), key=lambda x: x[0])
    edges = [(i, j, d) for d, (i, j) in edges_full if d <= cutoff]
    edge_set = set((i, j) for i, j, d in edges)
    edge_birth = {(i, j): d for i, j, d in edges}

    triangles = []
    for (i, j, k) in combinations(range(n), 3):
        if (i, j) in edge_set and (i, k) in edge_set and (j, k) in edge_set:
            b = max(edge_birth[(i, j)], edge_birth[(i, k)], edge_birth[(j, k)])
            triangles.append((i, j, k, b))

    simplices = [(0, 0.0, (v,)) for v in range(n)]
    simplices += [(1, d, (i, j)) for (i, j, d) in edges]
    simplices += [(2, b, (i, j, k)) for (i, j, k, b) in triangles]
    simplices.sort(key=lambda s: (s[1], s[0]))

    idx_of = {s[2]: t for t, s in enumerate(simplices)}
    boundary = []
    for dim, birth, simp in simplices:
        if dim == 0:
            boundary.append(set())
        elif dim == 1:
            i, j = simp
            boundary.append({idx_of[(i,)], idx_of[(j,)]})
        else:
            i, j, k = simp
            faces = [(i, j), (i, k), (j, k)]
            boundary.append(set(idx_of[f] for f in faces))

    reduced = [set(b) for b in boundary]

    def get_low(col):
        return max(col) if col else -1

    pivots = {}
    pairs = []
    for c in range(len(reduced)):
        while True:
            l = get_low(reduced[c])
            if l == -1:
                break
            if l in pivots:
                reduced[c] = reduced[c].symmetric_difference(reduced[pivots[l]])
            else:
                pivots[l] = c
                pairs.append((l, c))
                break

    h0, h1 = [], []
    accounted = set()  # every simplex index that participates in a pair (birth OR death side)
    for (b_idx, d_idx) in pairs:
        bdim = simplices[b_idx][0]
        birth = simplices[b_idx][1]
        death = simplices[d_idx][1]
        accounted.add(b_idx)
        accounted.add(d_idx)
        if death > birth:
            if bdim == 0:
                h0.append((birth, death))
            elif bdim == 1:
                h1.append((birth, death))

    for i, (dim, birth, simp) in enumerate(simplices):
        if i in accounted:
            continue
        if dim == 0:
            h0.append((birth, cutoff))
        elif dim == 1:
            h1.append((birth, cutoff))

    return {0: h0, 1: h1}


def persistence_entropy(bars):
    if len(bars) == 0:
        return 0.0
    lengths = np.array([d - b for b, d in bars if d > b])
    if lengths.sum() == 0 or len(lengths) == 0:
        return 0.0
    p = lengths / lengths.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def summarize_bars(bars):
    if len(bars) == 0:
        return dict(count=0, total_pers=0.0, max_pers=0.0, mean_pers=0.0, entropy=0.0)
    lengths = [d - b for b, d in bars]
    return dict(
        count=len(bars),
        total_pers=float(np.sum(lengths)),
        max_pers=float(np.max(lengths)),
        mean_pers=float(np.mean(lengths)),
        entropy=persistence_entropy(bars),
    )
