"""
A version of the 'track' event with an explicit, controllable ground-truth
direction angle, for the direction-recovery task. Physics is identical to
detector.EventSimulator.event_track; only the interface changes (angle and
speed are explicit inputs rather than internally randomized), so results
are directly comparable to the main event library.
"""
import numpy as np
from detector import POS, N_SENSORS, T_AXIS, N_SAMPLES, add_noise, _envelope


def event_track_directed(theta, speed, origin_jitter=0.4, amp=15.0, rng=None):
    """
    theta: ground-truth propagation direction, radians, measured in the
           sensor array's x-y plane (0 = +x axis, increasing counter-clockwise).
    speed: propagation speed (array-units / s), a nuisance parameter.
    """
    rng = rng or np.random.default_rng()
    direction = np.array([np.cos(theta), np.sin(theta)])
    p0 = rng.normal(0, origin_jitter, 2)  # track passes near, not exactly through, center
    proj = (POS - p0) @ direction
    perp = POS - (p0 + np.outer(proj, direction))
    perp_dist = np.linalg.norm(perp, axis=1)
    t_hit = 0.05 + proj / speed
    X = np.zeros((N_SENSORS, N_SAMPLES))
    for i in range(N_SENSORS):
        if perp_dist[i] > 1.1:
            continue
        e = _envelope(T_AXIS, t_hit[i], tau_rise=0.002, tau_decay=0.01)
        fall = amp * np.exp(-perp_dist[i] ** 2 / (2 * 0.4 ** 2))
        X[i] = fall * e
    return X


def make_direction_dataset(n_samples=300, seed=0, speed_range=(15, 35), noise_kwargs=None):
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(0, 2 * np.pi, n_samples)
    speeds = rng.uniform(*speed_range, n_samples)
    X_list = []
    for theta, speed in zip(thetas, speeds):
        X = event_track_directed(theta, speed, rng=rng)
        X = add_noise(X, rng=rng, **(noise_kwargs or {}))
        X_list.append(X)
    return X_list, thetas, speeds
