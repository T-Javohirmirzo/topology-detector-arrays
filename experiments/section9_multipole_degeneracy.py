"""
Section 9.3: direct simulation of the m=0/m=1 degeneracy in the original
sublevel-set bar-count estimator, and confirmation that the amplitude-range
gate in src/multipole_estimator.py fixes it.

Run:
    python experiments/section9_multipole_degeneracy.py

Writes:
    results/section9_multipole_results.json   -- accuracy numbers + confusion counts
    results/fig10_multipole_accuracy.png       -- revised Figure 10
    results/fig11_multipole_confusion.png      -- revised Figure 11

This reproduces the numbers reported in Section 9.3-9.5 of the paper,
including the reported failure of the uncorrected estimator (it never
recovers m=0 correctly) and the corrected estimator's accuracy.
"""

import json
import collections
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from multipole_estimator import cyclic_sublevel_persistence, estimate_multipole_order

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

rng = np.random.default_rng(7)

# --- 5x5 sensor array geometry ---
coords = np.array([(ix - 2, iy - 2) for ix in range(5) for iy in range(5)], dtype=float)
theta = np.arctan2(coords[:, 1], coords[:, 0])
order_idx = np.argsort(theta)
N = len(coords)

NOISE_SIGMA = 0.12  # matched-filter recovered amplitude noise after 60-sample averaging


def gen_response(m, phi0, rng):
    """Generate one event's per-sensor response for multipole order m."""
    w = np.cos(m * (theta - phi0))
    target_energy = N * 0.5  # fixed total injected energy across all m
    scale = np.sqrt(target_energy / np.sum(w ** 2))
    w = w * scale
    return w + rng.normal(0, NOISE_SIGMA, size=N)


def calibrate():
    """Calibrate the persistence threshold and amplitude gate on held-out data,
    exactly as described in Section 9.4: never touch the evaluation trials."""
    calib0 = [gen_response(0, rng.uniform(0, 2 * np.pi), rng) for _ in range(400)]
    calib1 = [gen_response(1, rng.uniform(0, 2 * np.pi), rng) for _ in range(400)]

    noise_bar_persist = []
    for obs in calib0:
        bars = cyclic_sublevel_persistence(obs[order_idx])
        noise_bar_persist.extend([d - b for b, d in bars])
    persistence_thresh = float(np.percentile(noise_bar_persist, 99))

    ranges0 = np.array([obs.max() - obs.min() for obs in calib0])
    ranges1 = np.array([obs.max() - obs.min() for obs in calib1])
    amp_gate = float((ranges0.max() + ranges1.min()) / 2)

    return persistence_thresh, amp_gate


def evaluate(persistence_thresh, amp_gate, n_trials=300):
    results_old = {0: [], 1: [], 2: []}
    results_new = {0: [], 1: [], 2: []}
    for m in [0, 1, 2]:
        for _ in range(n_trials):
            obs = gen_response(m, rng.uniform(0, 2 * np.pi), rng)
            v = obs[order_idx]
            m_old, _, _ = estimate_multipole_order(v, persistence_thresh, amp_gate, corrected=False)
            m_new, _, _ = estimate_multipole_order(v, persistence_thresh, amp_gate, corrected=True)
            results_old[m].append(m_old)
            results_new[m].append(m_new)
    return results_old, results_new


def summarize(results, n_trials):
    per_class_acc = {}
    confusion = {}
    for m in [0, 1, 2]:
        preds = np.array(results[m])
        per_class_acc[m] = float(np.mean(preds == m))
        counts = collections.Counter(int(p) for p in preds)
        confusion[m] = {str(k): v / n_trials for k, v in sorted(counts.items())}
    overall = float(np.mean(np.concatenate([np.array(results[m]) == m for m in [0, 1, 2]])))
    return per_class_acc, overall, confusion


def main():
    persistence_thresh, amp_gate = calibrate()
    print(f"Calibrated persistence_thresh = {persistence_thresh:.4f}")
    print(f"Calibrated amp_gate           = {amp_gate:.4f}")

    n_trials = 300
    results_old, results_new = evaluate(persistence_thresh, amp_gate, n_trials)

    acc_old, overall_old, conf_old = summarize(results_old, n_trials)
    acc_new, overall_new, conf_new = summarize(results_new, n_trials)

    print("\nUNCORRECTED estimator (bar count only):")
    for m in [0, 1, 2]:
        print(f"  m={m}: accuracy={acc_old[m]:.3f}  predicted-class distribution={conf_old[m]}")
    print(f"  overall: {overall_old:.3f}")

    print("\nCORRECTED estimator (amplitude-range gate + bar count):")
    for m in [0, 1, 2]:
        print(f"  m={m}: accuracy={acc_new[m]:.3f}  predicted-class distribution={conf_new[m]}")
    print(f"  overall: {overall_new:.3f}")

    out = {
        "n_trials_per_class": n_trials,
        "noise_sigma": NOISE_SIGMA,
        "calibration": {"persistence_thresh": persistence_thresh, "amp_gate": amp_gate},
        "uncorrected_estimator": {
            "per_class_accuracy": acc_old,
            "overall_accuracy": overall_old,
            "confusion": conf_old,
        },
        "corrected_estimator": {
            "per_class_accuracy": acc_new,
            "overall_accuracy": overall_new,
            "confusion": conf_new,
        },
    }
    with open(os.path.join(RESULTS_DIR, "section9_multipole_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {os.path.join(RESULTS_DIR, 'section9_multipole_results.json')}")

    make_figures(acc_old, acc_new, overall_new, conf_old, conf_new)


def make_figures(acc_old, acc_new, overall_new, conf_old, conf_new):
    plt.rcParams.update({"font.size": 12})

    # Figure 10: accuracy bar chart. FFT/correlation numbers are from the
    # paper's classical-representation pipeline (Sections 3-4), not recomputed
    # here since this script only concerns the topological estimator fix.
    labels = ["FFT", "Correlation\n(summary)", "Topological\n(learned)",
              "Direct estimator\n(gated, no ML)", "Direct estimator\n(uncorrected, no ML)"]
    accs = [0.797, 0.813, 0.953, overall_new, np.mean([acc_old[m] for m in [0, 1, 2]])]
    colors = ["#d1602c", "#3b6ea5", "#8b4c9e", "#4c9e5c", "#b0b0b0"]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    bars = ax.bar(labels, accs, color=colors, width=0.62)
    ax.axhline(1 / 3, color="gray", linestyle="--", label="chance (3-class)")
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=11)
    ax.set_ylabel("Accuracy (held-out trials)")
    ax.set_title("Multipole-order recovery (m=0 monopole, m=1 dipole, m=2 quadrupole)")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig10_multipole_accuracy.png"), dpi=150)
    plt.close()

    # Figure 11: confusion matrices for uncorrected vs. corrected estimator
    def to_matrix(conf):
        # Predicted labels are m=0,1,2 in the vast majority of trials; on rare
        # noisy trials the bar-count estimator can return m_hat > 2 (an extra
        # spurious finite bar). We fold any m_hat >= 2 into the "m=2" column
        # for display, since the 3-class confusion matrix only has columns
        # for the three simulated classes.
        mat = np.zeros((3, 3))
        for true_m, dist in conf.items():
            for pred_m, frac in dist.items():
                col = min(int(pred_m), 2)
                mat[int(true_m), col] += frac
        return mat

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, conf, title in zip(axes, [conf_old, conf_new],
                                ["Uncorrected estimator\n(bar count only)",
                                 "Corrected estimator\n(amplitude-range gate + bar count)"]):
        mat = to_matrix(conf)
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                val = mat[i, j]
                if val > 0:
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                             color="white" if val > 0.6 else "black", fontsize=11)
        ax.set_xticks(range(3)); ax.set_xticklabels(["m=0", "m=1", "m=2"])
        ax.set_yticks(range(3)); ax.set_yticklabels(["m=0", "m=1", "m=2"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title, fontsize=11)
    fig.suptitle("Correcting the m=0/m=1 degeneracy in the sublevel-set bar-count estimator")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig11_multipole_confusion.png"), dpi=150)
    plt.close()

    print(f"Wrote {os.path.join(RESULTS_DIR, 'fig10_multipole_accuracy.png')}")
    print(f"Wrote {os.path.join(RESULTS_DIR, 'fig11_multipole_confusion.png')}")


if __name__ == "__main__":
    main()
