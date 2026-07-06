"""
Multipole-order task: a coupling that drives every sensor with the *same*
temporal waveform (same frequency, same envelope -- so FFT features are,
by design, statistically identical across classes), but with a spatially
varying sign/amplitude pattern w_i = cos(m*(theta_i - phi0)), where theta_i
is sensor i's angular position around the array center and phi0 is a
random, uninteresting overall orientation (a nuisance parameter, exactly
analogous to the track direction in direction_task.py).

m = 0: every sensor moves in phase (a monopole / scalar-field-like pattern).
m = 1: a dipole pattern, e.g. as expected from a vector field coupling.
m = 2: a quadrupole pattern, e.g. as expected from a quadrupolar strain
       (the same spatial symmetry as a gravitational-wave-like signal).

Total injected energy (sum of w_i^2) is normalized to be constant across m,
so that neither total power nor per-sensor amplitude statistics alone can
solve the task -- exactly as in the multiplicity task's fixed-energy design.
"""
import numpy as np
from detector import POS, N_SENSORS, T_AXIS, N_SAMPLES, FS, add_noise


def make_multipole_dataset(n_per_class=100, seed=0, m_list=(0, 1, 2), freq=10.0,
                            amp=8.0, noise_kwargs=None):
    rng = np.random.default_rng(seed)
    theta_sensor = np.arctan2(POS[:, 1], POS[:, 0])
    X_list, y, phi0_list = [], [], []
    ref_waveform = np.sin(2 * np.pi * freq * T_AXIS)  # known common temporal shape
    for m in m_list:
        for _ in range(n_per_class):
            phi0 = rng.uniform(0, 2 * np.pi)
            if m == 0:
                w = np.ones(N_SENSORS)
            else:
                w = np.cos(m * (theta_sensor - phi0))
            w = w / np.sqrt(np.mean(w ** 2))  # fixed total injected energy across m
            X = amp * np.outer(w, ref_waveform)
            X = add_noise(X, rng=rng, **(noise_kwargs or {}))
            X_list.append(X)
            y.append(m)
            phi0_list.append(phi0)
    return X_list, np.array(y), np.array(phi0_list), ref_waveform


def matched_filter_projection(X, ref_waveform):
    """Per-sensor signed amplitude estimate: projection of each sensor's
    time series onto the known common reference waveform. Averaging over
    all 60 samples suppresses per-sample noise, giving a much better SNR
    per-sensor estimate than a single-sample threshold would."""
    norm = np.dot(ref_waveform, ref_waveform)
    return X @ ref_waveform / norm
