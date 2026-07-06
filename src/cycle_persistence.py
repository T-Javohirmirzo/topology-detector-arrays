"""
0-dimensional sublevel-set persistent homology of a scalar function
sampled on a cycle graph (i.e. a Morse-theoretic "merge tree" on a circle).

This is a different topological construction from the Vietoris-Rips
persistence used elsewhere in this project: instead of building a
filtration from pairwise distances between points, we build it from the
sub-level sets {i : f(i) <= t} of a function f defined on the nodes of a
cycle graph, as t sweeps upward. This is the natural tool for counting
oscillations (local minima/maxima) of a periodic signal, which is exactly
what "multipole order" of a spatial pattern reduces to.

For a clean f(theta) = cos(m*theta) sampled around a full circle, this
construction produces exactly m-1 finite H0 bars plus one essential
(infinite-persistence) bar, i.e. m components are ever born. We validate
this directly before applying it to noisy simulated data.
"""
import numpy as np


def cycle_sublevel_h0(values):
    """
    values: 1D array of function values sampled at nodes 0..N-1 arranged
    in a cycle (node i adjacent to (i-1)%N and (i+1)%N).

    Returns (finite_bars, n_components_born), where finite_bars is a list
    of (birth, death) pairs and n_components_born is the total number of
    local-minimum components created during the sweep (== finite_bars + 1,
    since exactly one survives as the essential/global component).
    """
    n = len(values)
    order = np.argsort(values, kind="stable")
    parent = list(range(n))
    birth_val = {i: values[i] for i in range(n)}
    active = np.zeros(n, dtype=bool)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    finite_bars = []
    n_components_born = 0

    for idx in order:
        active[idx] = True
        root_here = idx
        n_components_born += 1  # a new local component is born at this node
        for nb in ((idx - 1) % n, (idx + 1) % n):
            if not active[nb]:
                continue
            r_here = find(root_here)
            r_nb = find(nb)
            if r_here == r_nb:
                continue
            # elder rule: the component with the smaller (earlier) birth survives
            if birth_val[r_here] <= birth_val[r_nb]:
                survivor, dying = r_here, r_nb
            else:
                survivor, dying = r_nb, r_here
            death = float(values[idx])
            birth = float(birth_val[dying])
            if death > birth:
                finite_bars.append((birth, death))
            parent[dying] = survivor
            root_here = survivor
    return finite_bars, n_components_born


def estimate_m_from_signal(values, noise_floor=0.0):
    """Estimate multipole order m from a noisy cyclic signal via sublevel-set
    persistence: keep only bars whose persistence clearly exceeds the noise
    floor, then m_hat = (number of surviving finite bars) + 1, with m_hat=0
    if the signal shows no persistent oscillation structure at all (i.e. it
    is statistically flat)."""
    values = np.asarray(values)
    spread = values.max() - values.min()
    if spread < max(noise_floor, 1e-9):
        return 0, [], 0
    finite_bars, n_born = cycle_sublevel_h0(values)
    if noise_floor > 0:
        finite_bars = [(b, d) for (b, d) in finite_bars if (d - b) > noise_floor]
    m_hat = len(finite_bars) + 1
    return m_hat, finite_bars, n_born
