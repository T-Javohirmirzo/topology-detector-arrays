"""
Synthetic levitated-sensor detector array: geometry, noise, and a physically
motivated event library. Deliberately simplified relative to a real experiment
(e.g. a single levitated-optomechanical array a la the Moore group at Stanford)
but built to preserve the qualitative spatiotemporal structure that
distinguishes event classes: which sensors respond, in what order, with what
time lags, and with what degree of global coherence.
"""
import numpy as np

FS = 200.0          # sampling rate (Hz)
T_WINDOW = 0.3       # seconds per event window
N_SAMPLES = int(FS * T_WINDOW)
GRID = 5             # 5x5 square lattice of sensors
SPACING = 1.0        # meters between adjacent sensors


def sensor_positions(grid=GRID, spacing=SPACING):
    xs, ys = np.meshgrid(np.arange(grid), np.arange(grid))
    pos = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float) * spacing
    pos -= pos.mean(axis=0)
    return pos


POS = sensor_positions()
N_SENSORS = POS.shape[0]
T_AXIS = np.arange(N_SAMPLES) / FS


def add_noise(X, thermal_std=1.0, common_std=0.15, readout_std=0.3, rng=None):
    """Independent thermal + readout noise, plus a small common-mode floor."""
    rng = rng or np.random.default_rng()
    n_s, n_t = X.shape
    thermal = rng.normal(0, thermal_std, size=(n_s, n_t))
    readout = rng.normal(0, readout_std, size=(n_s, n_t))
    common = rng.normal(0, common_std, size=(1, n_t))
    return X + thermal + readout + common


def _envelope(t, t0, tau_rise, tau_decay):
    e = np.zeros_like(t)
    rise = t >= t0
    e[rise] = np.exp(-(t[rise] - t0) / tau_decay) * (1 - np.exp(-(t[rise] - t0) / tau_rise))
    return e


class EventSimulator:
    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        self.pos = POS
        self.n = N_SENSORS
        self.t = T_AXIS

    # A: optical table vibration - all sensors move together (broadband, common)
    def event_vibration(self, amp=3.0):
        freq = self.rng.uniform(8, 15)
        phase = self.rng.uniform(0, 2 * np.pi)
        common = amp * np.sin(2 * np.pi * freq * self.t + phase)
        X = np.tile(common, (self.n, 1))
        X += self.rng.normal(0, 0.1, X.shape)  # tiny per-sensor variation
        return X

    # B: laser pointing drift - global slow directional displacement
    def event_drift(self, amp=3.0):
        direction = self.rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        proj = self.pos @ direction  # per-sensor scalar coupling to the drift
        ramp = amp * (1 - np.exp(-self.t / 0.08))
        X = np.outer(proj, ramp) * 0.6 + np.tile(amp * (1 - np.exp(-self.t / 0.08)), (self.n, 1)) * 0.4
        return X

    # C: acoustic wave - traveling plane wave, finite propagation speed
    def event_acoustic(self, amp=3.0, speed=6.0):
        freq = self.rng.uniform(20, 35)
        direction = self.rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        delay = (self.pos @ direction) / speed
        X = np.zeros((self.n, N_SAMPLES))
        for i in range(self.n):
            arg = 2 * np.pi * freq * (self.t - delay[i])
            gate = self.t >= delay[i] + self.pos.min()  # arrival gate
            X[i] = amp * np.sin(arg) * np.exp(-np.clip(self.t - delay[i], 0, None) * 3.0)
        return X

    # D: mechanical impact - local impulse, expanding wavefront from a point
    def event_impact(self, amp=6.0, speed=10.0):
        origin = self.pos[self.rng.integers(self.n)]
        dist = np.linalg.norm(self.pos - origin, axis=1)
        delay = dist / speed
        X = np.zeros((self.n, N_SAMPLES))
        for i in range(self.n):
            e = _envelope(self.t, 0.02 + delay[i], tau_rise=0.003, tau_decay=0.02)
            fall = amp * np.exp(-dist[i] / 2.5)
            X[i] = fall * e
        return X

    # E: electronic glitch - random uncorrelated spikes on a random sensor subset
    def event_glitch(self, amp=5.0):
        X = np.zeros((self.n, N_SAMPLES))
        n_glitch = self.rng.integers(2, 6)
        sensors = self.rng.choice(self.n, n_glitch, replace=False)
        for s in sensors:
            t0 = self.rng.uniform(0.02, T_WINDOW - 0.05)
            e = _envelope(self.t, t0, tau_rise=0.001, tau_decay=self.rng.uniform(0.005, 0.02))
            X[s] += amp * self.rng.choice([-1, 1]) * e
        return X

    # F: coherent scalar-field-like oscillation - narrowband, identical phase everywhere
    def event_coherent(self, amp=2.5):
        freq = self.rng.uniform(4, 6)  # narrowband, distinct from broadband vibration
        phase = self.rng.uniform(0, 2 * np.pi)
        common = amp * np.sin(2 * np.pi * freq * self.t + phase)
        X = np.tile(common, (self.n, 1))
        # near-zero per-sensor variation: maximal spatial coherence is the point
        X += self.rng.normal(0, 0.02, X.shape)
        return X

    # H: particle traversal - sequential localized impulses along a track
    def event_track(self, amp=6.0, speed=25.0):
        p0 = self.pos[self.rng.integers(self.n)] + self.rng.normal(0, 0.3, 2)
        direction = self.rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        # signed progress of each sensor's projection along the track
        proj = (self.pos - p0) @ direction
        perp = self.pos - (p0 + np.outer(proj, direction))
        perp_dist = np.linalg.norm(perp, axis=1)
        t_hit = 0.05 + proj / speed
        X = np.zeros((self.n, N_SAMPLES))
        for i in range(self.n):
            if perp_dist[i] > 1.1:  # only sensors near the track respond
                continue
            e = _envelope(self.t, t_hit[i], tau_rise=0.002, tau_decay=0.01)
            fall = amp * np.exp(-perp_dist[i] ** 2 / (2 * 0.4 ** 2))
            X[i] = fall * e
        return X

    def generate(self, label, noise_kwargs=None):
        fn = {
            "vibration": self.event_vibration,
            "drift": self.event_drift,
            "acoustic": self.event_acoustic,
            "impact": self.event_impact,
            "glitch": self.event_glitch,
            "coherent": self.event_coherent,
            "track": self.event_track,
        }[label]
        X = fn()
        X = add_noise(X, rng=self.rng, **(noise_kwargs or {}))
        return X


LABELS = ["vibration", "drift", "acoustic", "impact", "glitch", "coherent", "track"]


def make_dataset(n_per_class=60, seed=0, noise_kwargs=None):
    rng = np.random.default_rng(seed)
    sim = EventSimulator(rng=rng)
    X_list, y_list = [], []
    for label in LABELS:
        for _ in range(n_per_class):
            X = sim.generate(label, noise_kwargs=noise_kwargs)
            X_list.append(X)
            y_list.append(label)
    return X_list, y_list
