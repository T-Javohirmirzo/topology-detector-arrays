import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from direction_task import make_direction_dataset
from direction_features import spatial_moment_direction, spacetime_topological_features
from features import fft_features, correlation_features

SEED = 7
N_SAMPLES = 300


def circular_error_deg(pred_rad, true_rad):
    diff = np.arctan2(np.sin(pred_rad - true_rad), np.cos(pred_rad - true_rad))
    return np.abs(np.degrees(diff))


def cv_angle_regression(Xf, thetas, seed=SEED, n_splits=5):
    """Random-forest regression of (cos, sin) targets, recombined via atan2,
    evaluated with circular angular error in degrees."""
    y_cos, y_sin = np.cos(thetas), np.sin(thetas)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.zeros_like(thetas)
    Xs = StandardScaler().fit_transform(Xf)
    for train_idx, test_idx in kf.split(Xs):
        rf_c = RandomForestRegressor(n_estimators=300, random_state=seed).fit(Xs[train_idx], y_cos[train_idx])
        rf_s = RandomForestRegressor(n_estimators=300, random_state=seed).fit(Xs[train_idx], y_sin[train_idx])
        pc = rf_c.predict(Xs[test_idx])
        ps = rf_s.predict(Xs[test_idx])
        preds[test_idx] = np.arctan2(ps, pc)
    errs = circular_error_deg(preds, thetas)
    return dict(mean_error_deg=float(errs.mean()), median_error_deg=float(np.median(errs)),
                std_error_deg=float(errs.std()))


def main():
    t0 = time.time()
    print("Generating directed-track dataset...")
    X_list, thetas, speeds = make_direction_dataset(n_samples=N_SAMPLES, seed=SEED)
    print(f"  {len(X_list)} events ({time.time()-t0:.1f}s)")

    out = {}

    # --- 1. Deterministic geometric baseline (no ML, no cross-validation needed) ---
    print("Evaluating geometric (spatial-moment) baseline...")
    geo_errs = []
    n_fail = 0
    for X, theta in zip(X_list, thetas):
        est = spatial_moment_direction(X)
        if est is None:
            n_fail += 1
            continue
        geo_errs.append(circular_error_deg(est, theta))
    out["geometric_baseline"] = dict(
        mean_error_deg=float(np.mean(geo_errs)), median_error_deg=float(np.median(geo_errs)),
        std_error_deg=float(np.std(geo_errs)), n_failed=n_fail, n_total=len(X_list),
    )
    print(f"  geometric baseline: {out['geometric_baseline']['mean_error_deg']:.1f} deg "
          f"mean error ({n_fail} events with <2 activated sensors)")

    # --- 2. Learned regressors on FFT, correlation, spacetime-topological features ---
    print("\nExtracting FFT / correlation / spacetime-topological features...")
    fft_feats = np.array([fft_features(X) for X in X_list])
    corr_feats = np.array([correlation_features(X) for X in X_list])
    topo_feats = np.array([spacetime_topological_features(X) for X in X_list])
    print(f"  done ({time.time()-t0:.1f}s total)")

    for name, Xf in [("fft", fft_feats), ("correlation", corr_feats), ("spacetime_topological", topo_feats)]:
        res = cv_angle_regression(Xf, thetas)
        out[name] = res
        print(f"  [{name}] mean error = {res['mean_error_deg']:.1f} deg "
              f"(median {res['median_error_deg']:.1f}, std {res['std_error_deg']:.1f})")

    # --- 3. Chance-level reference: what does a uniform-random guess look like? ---
    rng = np.random.default_rng(SEED + 100)
    random_guess = rng.uniform(0, 2 * np.pi, len(thetas))
    chance_errs = circular_error_deg(random_guess, thetas)
    out["chance_reference"] = dict(mean_error_deg=float(chance_errs.mean()))
    print(f"  [chance reference, random guess] mean error = {chance_errs.mean():.1f} deg")

    # --- 4. Bonus: can spacetime-topological features recover SPEED (rotation-invariant quantity)? ---
    print("\nSpeed regression (rotation-invariant target) from spacetime-topological features...")
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    Xs = StandardScaler().fit_transform(topo_feats)
    speed_preds = np.zeros_like(speeds)
    for train_idx, test_idx in kf.split(Xs):
        rf = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(Xs[train_idx], speeds[train_idx])
        speed_preds[test_idx] = rf.predict(Xs[test_idx])
    mae = float(np.mean(np.abs(speed_preds - speeds)))
    r2 = float(1 - np.sum((speed_preds - speeds) ** 2) / np.sum((speeds - speeds.mean()) ** 2))
    out["speed_regression_topological"] = dict(mae=mae, r2=r2, speed_range=list(map(float, (speeds.min(), speeds.max()))))
    print(f"  topological features -> speed: MAE={mae:.2f} (range {speeds.min():.1f}-{speeds.max():.1f}), R^2={r2:.3f}")

    # same check with FFT features, for comparison
    Xs_fft = StandardScaler().fit_transform(fft_feats)
    speed_preds_fft = np.zeros_like(speeds)
    for train_idx, test_idx in kf.split(Xs_fft):
        rf = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(Xs_fft[train_idx], speeds[train_idx])
        speed_preds_fft[test_idx] = rf.predict(Xs_fft[test_idx])
    mae_fft = float(np.mean(np.abs(speed_preds_fft - speeds)))
    r2_fft = float(1 - np.sum((speed_preds_fft - speeds) ** 2) / np.sum((speeds - speeds.mean()) ** 2))
    out["speed_regression_fft"] = dict(mae=mae_fft, r2=r2_fft)
    print(f"  FFT features -> speed: MAE={mae_fft:.2f}, R^2={r2_fft:.3f}")

    with open("../results/direction_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nTotal time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
