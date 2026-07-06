"""
Four representations of a detector event, compared on equal footing:

  1. Correlation  - cross-correlation / covariance structure between sensors
  2. FFT          - per-sensor power spectra, summarized
  3. PCA          - explained-variance structure of the sensor x time matrix
  4. Topological  - persistent homology (H0, H1) of the trajectory manifold
                    traced out by the instantaneous sensor-amplitude vector
                    over time, embedded via PCA into R^3

Each returns a fixed-length numeric feature vector per event so that the same
downstream classifiers can be run on each representation, and on their
concatenation ("hybrid").
"""
import numpy as np
from numpy.fft import rfft, rfftfreq
from ph import rips_persistence, summarize_bars
from detector import FS

N_TRAJ_POINTS = 30   # subsampled trajectory points fed to the Rips complex
PCA_DIM = 3


def correlation_features(X):
    C = np.corrcoef(X)
    n = C.shape[0]
    iu = np.triu_indices(n, k=1)
    off = C[iu]
    cov = np.cov(X)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = eigvals[::-1]
    return np.array([
        off.mean(), off.std(), off.max(), off.min(),
        np.abs(off).mean(),
        eigvals[0] / (eigvals.sum() + 1e-9),   # dominance of top mode
        np.sum(eigvals > 0.05 * eigvals[0]),   # effective rank
    ])


def fft_features(X):
    n_s, n_t = X.shape
    freqs = rfftfreq(n_t, d=1.0 / FS)
    spec = np.abs(rfft(X, axis=1)) ** 2
    mean_spec = spec.mean(axis=0)
    mean_spec_n = mean_spec / (mean_spec.sum() + 1e-12)
    centroid = np.sum(freqs * mean_spec_n)
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * mean_spec_n))
    peak_freq = freqs[np.argmax(mean_spec)]
    total_power = mean_spec.sum()
    # coherence proxy: how similar each sensor's spectrum is to the mean shape
    sim = np.array([
        np.corrcoef(spec[i], mean_spec)[0, 1] if spec[i].std() > 0 else 0.0
        for i in range(n_s)
    ])
    return np.array([
        centroid, bandwidth, peak_freq, np.log1p(total_power),
        sim.mean(), sim.std(),
    ])


def pca_features(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    cov = np.cov(Xc)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.clip(eigvals, 0, None)
    total = eigvals.sum() + 1e-12
    ratios = eigvals / total
    top3 = ratios[:3] if len(ratios) >= 3 else np.pad(ratios, (0, 3 - len(ratios)))
    entropy = -(ratios[ratios > 0] * np.log(ratios[ratios > 0])).sum()
    return np.array([*top3, entropy, np.sqrt(eigvals[0])])


def _trajectory_point_cloud(X, n_points=N_TRAJ_POINTS, pca_dim=PCA_DIM):
    """Sensor-amplitude trajectory in time, PCA-reduced to a low-dim manifold."""
    n_s, n_t = X.shape
    Xc = (X - X.mean(axis=1, keepdims=True)).T  # (time, sensors)
    # PCA via SVD
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(pca_dim, Vt.shape[0])
    proj = Xc @ Vt[:k].T  # (time, k)
    # subsample points evenly across the window
    idx = np.linspace(0, n_t - 1, min(n_points, n_t)).astype(int)
    pts = proj[idx]
    # normalize scale so distance thresholds are comparable across events
    scale = np.std(pts) + 1e-9
    return pts / scale


def topological_features(X):
    pts = _trajectory_point_cloud(X)
    res = rips_persistence(pts, cutoff_pct=100)
    h0 = summarize_bars(res[0])
    h1 = summarize_bars(res[1])
    return np.array([
        h0["total_pers"], h0["max_pers"], h0["entropy"], h0["count"],
        h1["total_pers"], h1["max_pers"], h1["entropy"], h1["count"],
    ])


FEATURE_FUNCS = {
    "correlation": correlation_features,
    "fft": fft_features,
    "pca": pca_features,
    "topological": topological_features,
}


def build_feature_matrix(X_list, which):
    fn = FEATURE_FUNCS[which]
    return np.array([fn(X) for X in X_list])


def build_hybrid_matrix(X_list, keys=("correlation", "fft", "pca", "topological")):
    mats = [build_feature_matrix(X_list, k) for k in keys]
    return np.concatenate(mats, axis=1)
