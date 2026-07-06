import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from multipole_task import make_multipole_dataset, matched_filter_projection
from detector import POS
from features import fft_features, correlation_features
from cycle_persistence import cycle_sublevel_h0

SEED = 21


def topological_multipole_features(w_hat, theta_order):
    """Order sensors by angle, run sublevel-set persistence on the cyclic
    signed-amplitude signal, and summarize the resulting bar structure --
    the same style of summary (count, total/max persistence, entropy) used
    throughout the rest of this paper, just for a different (Morse-theoretic,
    not Rips) construction."""
    w_ordered = w_hat[theta_order]
    finite_bars, n_born = cycle_sublevel_h0(w_ordered)
    if len(finite_bars) == 0:
        total_pers, max_pers, entropy = 0.0, 0.0, 0.0
    else:
        lengths = np.array([d - b for b, d in finite_bars])
        total_pers = float(lengths.sum())
        max_pers = float(lengths.max())
        p = lengths / lengths.sum()
        entropy = float(-(p * np.log(p + 1e-12)).sum())
    return np.array([len(finite_bars), total_pers, max_pers, entropy, float(n_born)])


def direct_m_estimate(w_hat, theta_order, persistence_threshold):
    w_ordered = w_hat[theta_order]
    spread = w_ordered.max() - w_ordered.min()
    if spread < persistence_threshold:
        return 0
    finite_bars, n_born = cycle_sublevel_h0(w_ordered)
    surviving = [b for b in finite_bars if (b[1] - b[0]) > persistence_threshold]
    return len(surviving) + 1


def main():
    t0 = time.time()
    print("Generating multipole dataset...")
    X_list, y, phi0, ref = make_multipole_dataset(n_per_class=100, seed=SEED)
    print(f"  {len(X_list)} events ({time.time()-t0:.1f}s)")

    theta_sensor = np.arctan2(POS[:, 1], POS[:, 0])
    theta_order = np.argsort(theta_sensor)

    print("Extracting features...")
    fft_feats = np.array([fft_features(X) for X in X_list])
    corr_feats = np.array([correlation_features(X) for X in X_list])
    w_hats = np.array([matched_filter_projection(X, ref) for X in X_list])
    topo_feats = np.array([topological_multipole_features(w, theta_order) for w in w_hats])

    out = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, Xf in [("fft", fft_feats), ("correlation", corr_feats), ("topological", topo_feats)]:
        Xs = StandardScaler().fit_transform(Xf)
        scores = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=SEED),
                                  Xs, y, cv=cv, scoring="accuracy")
        out[name] = dict(mean=float(scores.mean()), std=float(scores.std()))
        print(f"  [{name}] accuracy = {scores.mean():.3f} +/- {scores.std():.3f}")

    # Direct, non-learned estimator: count persistent oscillations, no classifier at all
    persistence_threshold = 4.0  # tuned against the matched-filter SNR of this dataset
    direct_preds = np.array([direct_m_estimate(w, theta_order, persistence_threshold) for w in w_hats])
    direct_acc = float(np.mean(direct_preds == y))
    out["direct_estimate_accuracy"] = direct_acc
    print(f"  [direct sign-oscillation count, no ML] accuracy = {direct_acc:.3f}")

    # Confusion matrix for the direct estimator and for correlation (to check
    # the specific claim: does correlation conflate m=1 with m=2?)
    from sklearn.metrics import confusion_matrix
    cm_direct = confusion_matrix(y, direct_preds, labels=[0, 1, 2, 3, 4]).tolist()
    out["confusion_direct"] = cm_direct

    Xs_corr = StandardScaler().fit_transform(corr_feats)
    corr_preds = np.zeros_like(y)
    for tr, te in cv.split(Xs_corr, y):
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xs_corr[tr], y[tr])
        corr_preds[te] = clf.predict(Xs_corr[te])
    cm_corr = confusion_matrix(y, corr_preds, labels=[0, 1, 2]).tolist()
    out["confusion_correlation"] = cm_corr

    with open("../results/multipole_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nTotal time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
