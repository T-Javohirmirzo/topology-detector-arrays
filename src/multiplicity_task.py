"""
Source-multiplicity task: does the number of simultaneous, independent
impact sources (1, 2, or 3) leave a signature that a spatially-blind
representation (FFT) cannot see, but that a spatial point cloud's
connected-component structure (H0 persistence) can?

Physical model: each source is an independent localized impulse (same
physics as the 'impact' class in detector.py), all firing within the same
short window, at randomly placed, minimum-separation-enforced origins.
Total injected energy is held fixed across 1/2/3-source events by scaling
each source's amplitude by 1/sqrt(n_sources), so that a purely
energy-based or spectrum-shape-based cue cannot solve the task on its own.

The detector grid size is configurable so the same pipeline can be re-run
at different sensor densities (the scaling study).
"""
import numpy as np
from detector import _envelope, FS, T_WINDOW, N_SAMPLES

T_AXIS = np.arange(N_SAMPLES) / FS


def sensor_positions(grid, spacing=1.0):
    xs, ys = np.meshgrid(np.arange(grid), np.arange(grid))
    pos = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float) * spacing
    pos -= pos.mean(axis=0)
    return pos


def add_noise(X, thermal_std=1.0, common_std=0.15, readout_std=0.3, rng=None):
    rng = rng or np.random.default_rng()
    n_s, n_t = X.shape
    thermal = rng.normal(0, thermal_std, size=(n_s, n_t))
    readout = rng.normal(0, readout_std, size=(n_s, n_t))
    common = rng.normal(0, common_std, size=(1, n_t))
    return X + thermal + readout + common


def sample_origins(n_sources, extent, min_sep, rng, max_tries=200):
    """Rejection-sample n_sources origins within +-extent, at least
    min_sep apart, so multiplicity is geometrically distinguishable."""
    pts = []
    for _ in range(max_tries * n_sources):
        p = rng.uniform(-extent, extent, 2)
        if all(np.linalg.norm(p - q) >= min_sep for q in pts):
            pts.append(p)
        if len(pts) == n_sources:
            break
    while len(pts) < n_sources:  # fallback: just place on a ring if rejection sampling struggled
        theta = rng.uniform(0, 2 * np.pi)
        pts.append(extent * 0.6 * np.array([np.cos(theta), np.sin(theta)]))
    return np.array(pts)


def multi_impact_event(pos, n_sources, base_amp=30.0, extent=None, min_sep=2.0,
                        speed=10.0, decay_length=0.8, rng=None):
    rng = rng or np.random.default_rng()
    n_sensors = pos.shape[0]
    extent = extent if extent is not None else pos.max()
    min_sep_used = min(min_sep, extent * 0.9)  # degrade gracefully for small arrays
    origins = sample_origins(n_sources, extent, min_sep_used, rng)
    amp_per_source = base_amp / np.sqrt(n_sources)  # fixed total injected energy
    X = np.zeros((n_sensors, N_SAMPLES))
    t0 = 0.05
    for origin in origins:
        dist = np.linalg.norm(pos - origin, axis=1)
        delay = dist / speed
        for i in range(n_sensors):
            e = _envelope(T_AXIS, t0 + delay[i], tau_rise=0.003, tau_decay=0.02)
            fall = amp_per_source * np.exp(-dist[i] / decay_length)
            X[i] += fall * e
    return X, origins


def make_multiplicity_dataset(grid=5, n_per_class=80, seed=0, class_list=(1, 2, 3)):
    rng = np.random.default_rng(seed)
    pos = sensor_positions(grid)
    X_list, y = [], []
    for n_sources in class_list:
        for _ in range(n_per_class):
            X, _ = multi_impact_event(pos, n_sources, rng=rng)
            X = add_noise(X, rng=rng)
            X_list.append(X)
            y.append(n_sources)
    return X_list, np.array(y), pos
