# Predicting What Topology Can and Cannot Recover in Levitated Sensor Arrays

This repo contains the paper, code, and results for a simulation study asking a
narrower question than "does topological data analysis (TDA) detect new physics":
**when should a topological representation of a detector event be able to recover
a given physical quantity, and when is it mathematically guaranteed not to?**

We propose and test a two-part principle:

- **Access condition** — the representation must retain the raw information the
  quantity depends on (e.g. FFT features here never encode sensor position, so
  they cannot recover anything spatial, no matter how the quantity is defined).
- **Invariance condition** — among representations that do have access, the
  quantity must be invariant under every symmetry the representation is
  invariant under (Vietoris–Rips persistence is provably invariant to trajectory
  reparameterization and to rigid motions including rotation).

We test this on four physical quantities — frequency content, propagation
direction, propagation speed, source multiplicity — plus a candidate prediction
about multipole order (scalar/vector/quadrupole coupling patterns), and check
each prediction against a from-scratch, independently-validated persistent
homology implementation (no `ripser`/`gudhi` was available in the environment
this was built in).

**Read the paper:** [`paper/paper.pdf`](paper/paper.pdf)

## What's actually in here

```
paper/          the paper itself (paper.tex, compiled paper.pdf) and all figures
src/            the simulation + feature-extraction + persistent-homology code,
                including src/multipole_estimator.py, the corrected Section 9
                estimator (see "The multipole-order correction" below)
experiments/    the scripts that generate every number and figure in the paper
results/        raw JSON output from each experiment (so a claim can be checked
                without rerunning anything)
```

## Reproducing the results

```bash
pip install -r requirements.txt
cd experiments
python run_experiment.py               # main 7-class event library, Table 2 / Figs 2-5
python run_extra_experiments.py        # ablation, feature importance, classifier check
python run_direction_experiment.py     # direction/speed recovery, Figs 6-7
python run_multiplicity_experiment.py  # source-multiplicity + detector-size scaling, Figs 8-9
python run_multipole_experiment.py     # multipole-order recovery, Figs 10-11 (corrected estimator)
python section9_multipole_degeneracy.py  # standalone repro of the m=0/m=1 bug + fix, Section 9.3
```

Each script writes its output to `results/*.json`. Figures are regenerated
separately from those JSON files (see the paper's figure-generation snippets,
not included as separate scripts here — flag an issue if you want these split
out).

## The multipole-order correction (Section 9.3)

Our first implementation of the multipole-order estimator used a single
identity, m̂ = 1 + (number of finite persistence bars), which is exact for
m ≥ 1 but degenerates at m = 0: a constant signal (monopole) and a
single-period oscillation (dipole) both produce zero finite bars, so the
bar-count alone cannot tell them apart. A reviewer (D. C. Moore) flagged this
after an earlier draft was circulated; see the paper's Acknowledgments and
Section 9.3 for the full account, including a reported 100% accuracy figure
in that earlier draft that did not survive a direct re-check and has since
been corrected.

The fix, an amplitude-range gate applied before the bar count
(`src/multipole_estimator.py`), is small and disclosed in the paper rather
than folded in silently:

- `src/multipole_estimator.py` — the reusable, corrected estimator
  (`cyclic_sublevel_persistence` + `estimate_multipole_order`, with a
  `corrected=False` flag that reproduces the original flawed version for
  direct comparison).
- `experiments/section9_multipole_degeneracy.py` — a self-contained script
  that regenerates the m=0/1/2 events, calibrates the gate on held-out data,
  runs both the uncorrected and corrected estimator on the same held-out
  trials, and writes `results/section9_multipole_results.json` plus the
  revised `fig10`/`fig11`. This is the file to run if you want to check
  Section 9.3's claims directly rather than take them on trust.

Running it reproduces the numbers reported in the paper: the uncorrected
estimator never recovers m=0 (0% accuracy, predicting m=1 in 82% of trials
and m=2 in 16%), while the corrected estimator recovers m=0 exactly and
m=1/m=2 at 92%/93%, for 95.0% overall — consistent with the learned
topological classifier's 95.3% on the same underlying features.

## Honesty notes

- No bundled TDA library was available in the sandboxed environment this was
  built in, so `src/ph.py` implements Vietoris–Rips persistence from scratch.
  It's validated in-code against three closed-form cases (a full 2-skeleton of
  a complete graph, a hollow tetrahedron, a noisy circle) before being trusted
  on any simulated data — worth reading if you're auditing correctness.
- The multiplicity task (`src/multiplicity_task.py`) required retuning after
  an initial version produced non-separable footprints; this is disclosed in
  the paper (Section 8.1) rather than hidden.
- The multipole-order estimator (Section 9) shipped with a real bug in an
  earlier draft — a bar-count-only identity that silently degenerates at
  m=0 — which is now corrected and disclosed above and in Section 9.3,
  rather than quietly patched. The corrected result is still a candidate
  prediction checked only in simulation, not a claim about real detector
  data.
- All citations to the experimental dark-matter/gravitational-wave literature
  were individually verified against primary sources (journal pages, arXiv
  listings) rather than taken from memory.

## License

MIT — see `LICENSE`.
