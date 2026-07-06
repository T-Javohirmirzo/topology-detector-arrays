import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from numpy.fft import rfft, rfftfreq

from multiplicity_task import make_multiplicity_dataset, FS
from ph import rips_persistence, summarize_bars

SEED = 11
ACTIVATION_THRESHOLD = 5.0


def fft_features_multiplicity(X):
    n_s, n_t = X.shape
    freqs = rfftfreq(n_t, d=1.0 / FS)
    spec = np.abs(rfft(X, axis=1)) ** 2
    mean_spec = spec.mean(axis=0)
    mean_spec_n = mean_spec / (mean_spec.sum() + 1e-12)
    centroid = np.sum(freqs * mean_spec_n)
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * mean_spec_n))
    peak_freq = freqs[np.argmax(mean_spec)]
    total_power = mean_spec.sum()
    return np.array([centroid, bandwidth, peak_freq, np.log1p(total_power)])


def spatial_h0_features(X, pos, threshold=ACTIVATION_THRESHOLD):
    peak_amp = np.max(np.abs(X), axis=1)
    mask = peak_amp > threshold
    if mask.sum() < 2:
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    pts = pos[mask]
    res = rips_persistence(pts, cutoff_pct=100)
    h0 = summarize_bars(res[0])
    h1 = summarize_bars(res[1])
    # a coarse, distance-threshold connected-component count: cluster activated
    # sensors using a fixed linking distance, roughly the sensor spacing
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    n = pts.shape[0]
    link_dist = 1.5
    adj = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pts[i] - pts[j]) <= link_dist:
                adj[i, j] = adj[j, i] = 1
    n_clusters, _ = connected_components(csr_matrix(adj), directed=False)
    return np.array([h0["total_pers"], h0["max_pers"], h0["entropy"], h0["count"],
                      h1["count"], float(n_clusters)])


def evaluate_grid(grid, n_per_class=80, seed=SEED):
    X_list, y, pos = make_multiplicity_dataset(grid=grid, n_per_class=n_per_class, seed=seed)
    fft_feats = np.array([fft_features_multiplicity(X) for X in X_list])
    topo_feats = np.array([spatial_h0_features(X, pos) for X in X_list])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = {}
    for name, Xf in [("fft", fft_feats), ("topological", topo_feats)]:
        Xs = StandardScaler().fit_transform(Xf)
        scores = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=seed),
                                  Xs, y, cv=cv, scoring="accuracy")
        out[name] = dict(mean=float(scores.mean()), std=float(scores.std()))
    # also report the simple linked-component-count "estimator" directly, with
    # no classifier at all: does round(n_clusters) match true multiplicity?
    n_clusters_col = topo_feats[:, 5]
    direct_acc = float(np.mean(np.round(n_clusters_col) == y))
    out["direct_component_count_accuracy"] = direct_acc
    return out, y, topo_feats, fft_feats


def main():
    t0 = time.time()
    results = {}

    print("Primary multiplicity task, 5x5 grid (25 sensors)...")
    res25, y25, topo25, fft25 = evaluate_grid(grid=5, n_per_class=80)
    results["grid_5x5"] = res25
    print(f"  fft: {res25['fft']['mean']:.3f} +/- {res25['fft']['std']:.3f}")
    print(f"  topological: {res25['topological']['mean']:.3f} +/- {res25['topological']['std']:.3f}")
    print(f"  direct component-count accuracy: {res25['direct_component_count_accuracy']:.3f}")

    print(f"\nDetector-size scaling study ({time.time()-t0:.1f}s so far)...")
    grid_sizes = [3, 4, 5, 6, 7]
    scaling = {"n_sensors": [], "fft": [], "topological": [], "direct_component_count": []}
    for grid in grid_sizes:
        res, y, topo, fft_f = evaluate_grid(grid=grid, n_per_class=60, seed=SEED + grid)
        n_sensors = grid * grid
        scaling["n_sensors"].append(n_sensors)
        scaling["fft"].append(res["fft"]["mean"])
        scaling["topological"].append(res["topological"]["mean"])
        scaling["direct_component_count"].append(res["direct_component_count_accuracy"])
        print(f"  grid={grid}x{grid} ({n_sensors} sensors): fft={res['fft']['mean']:.3f}, "
              f"topological={res['topological']['mean']:.3f}, "
              f"direct_count={res['direct_component_count_accuracy']:.3f}")
    results["scaling"] = scaling

    with open("../results/multiplicity_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTotal time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
