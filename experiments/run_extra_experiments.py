import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from detector import make_dataset, LABELS
from features import build_feature_matrix, FEATURE_FUNCS

SEED = 42
N_PER_CLASS = 80

REP_KEYS = ["correlation", "fft", "pca", "topological"]
REP_NAMES = {"correlation": "Correlation", "fft": "FFT", "pca": "PCA", "topological": "Topological"}


def main():
    t0 = time.time()
    X_list, y = make_dataset(n_per_class=N_PER_CLASS, seed=SEED)
    y_idx = np.array([LABELS.index(v) for v in y])
    reps = {k: build_feature_matrix(X_list, k) for k in REP_KEYS}
    hybrid_full = np.concatenate([reps[k] for k in REP_KEYS], axis=1)
    dims = {k: reps[k].shape[1] for k in REP_KEYS}

    out = {}

    # ---------------- 1. Per-fold uncertainty (mean +/- std) for baseline reps ----------------
    print("Per-fold accuracy with uncertainty (Random Forest, 5-fold)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    uncertainty = {}
    all_reps_for_uncertainty = dict(reps)
    all_reps_for_uncertainty["hybrid"] = hybrid_full
    for key, Xf in all_reps_for_uncertainty.items():
        Xs = StandardScaler().fit_transform(Xf)
        scores = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=SEED),
                                  Xs, y, cv=cv, scoring="accuracy")
        uncertainty[key] = dict(mean=float(scores.mean()), std=float(scores.std()), folds=scores.tolist())
        print(f"  {key}: {scores.mean():.3f} +/- {scores.std():.3f}")
    out["uncertainty"] = uncertainty

    # ---------------- 2. Ablation: hybrid minus each representation ----------------
    print("\nAblation (leave-one-representation-out from hybrid)...")
    ablation = {}
    Xs_full = StandardScaler().fit_transform(hybrid_full)
    full_scores = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=SEED),
                                   Xs_full, y, cv=cv, scoring="accuracy")
    ablation["full_hybrid"] = dict(mean=float(full_scores.mean()), std=float(full_scores.std()))
    print(f"  full hybrid: {full_scores.mean():.3f} +/- {full_scores.std():.3f}")
    for leave_out in REP_KEYS:
        keep = [k for k in REP_KEYS if k != leave_out]
        Xf = np.concatenate([reps[k] for k in keep], axis=1)
        Xs = StandardScaler().fit_transform(Xf)
        scores = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=SEED),
                                  Xs, y, cv=cv, scoring="accuracy")
        ablation[f"minus_{leave_out}"] = dict(mean=float(scores.mean()), std=float(scores.std()))
        print(f"  hybrid minus {leave_out}: {scores.mean():.3f} +/- {scores.std():.3f} "
              f"(delta={scores.mean()-full_scores.mean():+.3f})")
    out["ablation"] = ablation

    # ---------------- 3. Feature importance (Random Forest, hybrid) ----------------
    print("\nFeature importance (hybrid, Random Forest, full fit)...")
    feat_names = []
    for k in REP_KEYS:
        n = dims[k]
        if k == "correlation":
            names = ["corr_mean", "corr_std", "corr_max", "corr_min", "corr_absmean",
                     "corr_top_eig_frac", "corr_eff_rank"]
        elif k == "fft":
            names = ["fft_centroid", "fft_bandwidth", "fft_peakfreq", "fft_logpower",
                     "fft_coh_mean", "fft_coh_std"]
        elif k == "pca":
            names = ["pca_ratio1", "pca_ratio2", "pca_ratio3", "pca_entropy", "pca_sqrt_eig1"]
        else:
            names = ["topo_h0_totalpers", "topo_h0_maxpers", "topo_h0_entropy", "topo_h0_count",
                      "topo_h1_totalpers", "topo_h1_maxpers", "topo_h1_entropy", "topo_h1_count"]
        feat_names += names
    Xs_full2 = StandardScaler().fit_transform(hybrid_full)
    rf = RandomForestClassifier(n_estimators=500, random_state=SEED)
    rf.fit(Xs_full2, y)
    importances = rf.feature_importances_
    order = np.argsort(importances)[::-1]
    feat_importance = [(feat_names[i], float(importances[i])) for i in order]
    for name, imp in feat_importance[:10]:
        print(f"  {name}: {imp:.4f}")
    out["feature_importance"] = feat_importance
    out["feature_names"] = feat_names

    # ---------------- 4. Classifier-independence check (MLP, Logistic Regression) ----------------
    print("\nClassifier-independence check (hybrid features)...")
    clf_check = {}
    for name, clf in [
        ("logistic_regression", LogisticRegression(max_iter=3000)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=SEED)),
        ("random_forest", RandomForestClassifier(n_estimators=300, random_state=SEED)),
    ]:
        scores = cross_val_score(clf, Xs_full2, y, cv=cv, scoring="accuracy")
        clf_check[name] = dict(mean=float(scores.mean()), std=float(scores.std()))
        print(f"  {name}: {scores.mean():.3f} +/- {scores.std():.3f}")
    out["classifier_check"] = clf_check

    # also run classifier-independence check per single representation (FFT and topological)
    clf_check_by_rep = {}
    for rep_key in ["fft", "topological"]:
        Xs_rep = StandardScaler().fit_transform(reps[rep_key])
        clf_check_by_rep[rep_key] = {}
        for name, clf in [
            ("logistic_regression", LogisticRegression(max_iter=3000)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=SEED)),
            ("random_forest", RandomForestClassifier(n_estimators=300, random_state=SEED)),
        ]:
            scores = cross_val_score(clf, Xs_rep, y, cv=cv, scoring="accuracy")
            clf_check_by_rep[rep_key][name] = dict(mean=float(scores.mean()), std=float(scores.std()))
        print(f"  [{rep_key}] " + ", ".join(f"{k}={v['mean']:.3f}" for k, v in clf_check_by_rep[rep_key].items()))
    out["classifier_check_by_rep"] = clf_check_by_rep

    with open("../results/extra_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
