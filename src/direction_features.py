"""
Features for the direction-recovery task.

Two genuinely different ways to use spatial information are compared:

1. `spatial_moment_direction` - a direct, non-topological geometric estimator
   (early-time activated-sensor centroid -> late-time centroid), used as a
   sanity-check baseline: if simple geometry can recover direction, we know
   the task is solvable in principle from this event library.

2. `spacetime_topological_features` - persistent homology of a (x, y, c*t_peak)
   point cloud built from activated sensors. Because Vietoris-Rips persistence
   is a function of the pairwise *distance matrix* of the point cloud alone,
   it is invariant under rigid motions of that point cloud -- including
   rotations. This is a direct extension of the reparameterization-invariance
   argument in the main paper (Proposition 1) to a new invariance (Proposition
   2, orientation invariance), and predicts that no function of the resulting
   persistence diagram can recover an absolute angle. We test that prediction
   directly below.
"""
import numpy as np
from detector import POS, N_SENSORS, T_AXIS, FS
from ph import rips_persistence, summarize_bars

ACTIVATION_THRESHOLD = 5.0  # sensor counted as "activated" if peak |amplitude| exceeds this
TIME_SCALE = 20.0            # rescale time axis to array-position units (~typical speed)


def activated_sensors(X, threshold=ACTIVATION_THRESHOLD):
    peak_amp = np.max(np.abs(X), axis=1)
    peak_time_idx = np.argmax(np.abs(X), axis=1)
    peak_time = T_AXIS[peak_time_idx]
    mask = peak_amp > threshold
    return mask, peak_amp, peak_time


def spatial_moment_direction(X):
    """Deterministic geometric estimator: direction from early-activated
    centroid to late-activated centroid. Returns angle in radians, or None
    if fewer than 2 activated sensors (cannot estimate)."""
    mask, peak_amp, peak_time = activated_sensors(X)
    if mask.sum() < 2:
        return None
    pos = POS[mask]
    t = peak_time[mask]
    w = peak_amp[mask]
    med = np.median(t)
    early = t <= med
    late = t > med
    if early.sum() == 0 or late.sum() == 0:
        # fall back to a median split that guarantees both sides non-empty
        order = np.argsort(t)
        half = len(order) // 2
        early_idx, late_idx = order[:max(half, 1)], order[max(half, 1):]
    else:
        early_idx = np.where(early)[0]
        late_idx = np.where(late)[0]
    c_early = np.average(pos[early_idx], axis=0, weights=w[early_idx])
    c_late = np.average(pos[late_idx], axis=0, weights=w[late_idx])
    d = c_late - c_early
    if np.linalg.norm(d) < 1e-6:
        return None
    return np.arctan2(d[1], d[0])


def spacetime_point_cloud(X, time_scale=TIME_SCALE):
    mask, peak_amp, peak_time = activated_sensors(X)
    if mask.sum() < 4:
        # pad with all sensors (weak signal) so persistence is still defined
        mask = np.ones(N_SENSORS, dtype=bool)
    pos = POS[mask]
    t = peak_time[mask]
    pts = np.concatenate([pos, (t * time_scale)[:, None]], axis=1)
    return pts


def spacetime_topological_features(X):
    pts = spacetime_point_cloud(X)
    res = rips_persistence(pts, cutoff_pct=100)
    h0 = summarize_bars(res[0])
    h1 = summarize_bars(res[1])
    return np.array([
        h0["total_pers"], h0["max_pers"], h0["entropy"], h0["count"],
        h1["total_pers"], h1["max_pers"], h1["entropy"], h1["count"],
    ])
