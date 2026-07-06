import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif

from detector import make_dataset, LABELS
from features import build_feature_matrix, build_hybrid_matrix, FEATURE_FUNCS

RESULTS = {}
N_PER_CLASS = 80
SEED = 42


def evaluate_representation(Xf, y, name):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xf)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for clf_name, clf in [
        ("random_forest", RandomForestClassifier(n_estimators=300, random_state=SEED)),
        ("svm_rbf", SVC(kernel="rbf", C=5.0, gamma="scale")),
    ]:
        preds = cross_val_predict(clf, Xs, y, cv=cv)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro")
        cm = confusion_matrix(y, preds, labels=LABELS)
        results[clf_name] = dict(accuracy=acc, macro_f1=f1, confusion_matrix=cm.tolist())
    # mutual information between each feature dim and label (label-encode y)
    y_idx = np.array([LABELS.index(v) for v in y])
    mi = mutual_info_classif(Xs, y_idx, random_state=SEED)
    results["mean_mutual_info"] = float(mi.mean())
    results["total_mutual_info"] = float(mi.sum())
    results["n_features"] = Xf.shape[1]
    print(f"[{name}] RF acc={results['random_forest']['accuracy']:.3f} "
          f"SVM acc={results['svm_rbf']['accuracy']:.3f} "
          f"mean_MI={results['mean_mutual_info']:.3f} (d={Xf.shape[1]})")
    return results


def main():
    t0 = time.time()
    print("Generating baseline dataset...")
    X_list, y = make_dataset(n_per_class=N_PER_CLASS, seed=SEED)
    print(f"  {len(X_list)} events across {len(LABELS)} classes "
          f"({time.time()-t0:.1f}s)")

    reps = {}
    for key in ["correlation", "fft", "pca", "topological"]:
        t1 = time.time()
        Xf = build_feature_matrix(X_list, key)
        print(f"  extracted {key} features: shape {Xf.shape} ({time.time()-t1:.1f}s)")
        reps[key] = Xf
    reps["hybrid"] = np.concatenate(
        [reps["correlation"], reps["fft"], reps["pca"], reps["topological"]], axis=1
    )
    reps["raw"] = np.array([X.flatten() for X in X_list])  # naive raw-signal baseline

    baseline_results = {}
    for key, Xf in reps.items():
        baseline_results[key] = evaluate_representation(Xf, y, key)
    RESULTS["baseline"] = baseline_results

    # --- Failure analysis: accuracy vs increasing thermal noise ---
    print("\nRunning noise-robustness sweep...")
    noise_levels = [0.5, 1.0, 2.0, 3.5, 5.0, 7.0]
    sweep = {key: [] for key in ["correlation", "fft", "pca", "topological", "hybrid"]}
    for noise_std in noise_levels:
        Xn_list, yn = make_dataset(
            n_per_class=40, seed=SEED + 1,
            noise_kwargs=dict(thermal_std=noise_std, common_std=0.15, readout_std=0.3),
        )
        rep_feats = {}
        for key in ["correlation", "fft", "pca", "topological"]:
            rep_feats[key] = build_feature_matrix(Xn_list, key)
        rep_feats["hybrid"] = np.concatenate(
            [rep_feats["correlation"], rep_feats["fft"], rep_feats["pca"], rep_feats["topological"]],
            axis=1,
        )
        for key, Xf in rep_feats.items():
            scaler = StandardScaler()
            Xs = scaler.fit_transform(Xf)
            cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
            clf = RandomForestClassifier(n_estimators=200, random_state=SEED)
            preds = cross_val_predict(clf, Xs, yn, cv=cv)
            acc = accuracy_score(yn, preds)
            sweep[key].append(acc)
        print(f"  noise_std={noise_std}: " + ", ".join(f"{k}={sweep[k][-1]:.3f}" for k in sweep))
    RESULTS["noise_sweep"] = dict(noise_levels=noise_levels, accuracy=sweep)

    # --- Sensor dropout robustness ---
    print("\nRunning sensor-dropout sweep...")
    dropout_fracs = [0.0, 0.1, 0.2, 0.3, 0.4]
    dropout_sweep = {key: [] for key in ["correlation", "fft", "pca", "topological", "hybrid"]}
    rng = np.random.default_rng(SEED + 2)
    Xd_list, yd = make_dataset(n_per_class=40, seed=SEED + 2)
    for frac in dropout_fracs:
        n_drop = int(frac * Xd_list[0].shape[0])
        X_dropped = []
        for X in Xd_list:
            Xc = X.copy()
            if n_drop > 0:
                dead = rng.choice(X.shape[0], n_drop, replace=False)
                Xc[dead] = 0.0
            X_dropped.append(Xc)
        rep_feats = {}
        for key in ["correlation", "fft", "pca", "topological"]:
            rep_feats[key] = build_feature_matrix(X_dropped, key)
        rep_feats["hybrid"] = np.concatenate(
            [rep_feats["correlation"], rep_feats["fft"], rep_feats["pca"], rep_feats["topological"]],
            axis=1,
        )
        for key, Xf in rep_feats.items():
            Xf = np.nan_to_num(Xf)
            scaler = StandardScaler()
            Xs = scaler.fit_transform(Xf)
            cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
            clf = RandomForestClassifier(n_estimators=200, random_state=SEED)
            preds = cross_val_predict(clf, Xs, yd, cv=cv)
            acc = accuracy_score(yd, preds)
            dropout_sweep[key].append(acc)
        print(f"  dropout={frac}: " + ", ".join(f"{k}={dropout_sweep[k][-1]:.3f}" for k in dropout_sweep))
    RESULTS["dropout_sweep"] = dict(dropout_fracs=dropout_fracs, accuracy=dropout_sweep)

    with open("../results/results.json", "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"\nTotal time: {time.time()-t0:.1f}s. Results saved to results.json")


if __name__ == "__main__":
    main()
