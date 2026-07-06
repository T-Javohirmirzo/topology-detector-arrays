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
src/            the simulation + feature-extraction + persistent-homology code
experiments/    the scripts that generate every number and figure in the paper
results/        raw JSON output from each experiment (so a claim can be checked
                without rerunning anything)
```

## Reproducing the results

```bash
pip install -r requirements.txt
cd experiments
python run_experiment.py              # main 7-class event library, Table 2 / Figs 2-5
python run_extra_experiments.py       # ablation, feature importance, classifier check
python run_direction_experiment.py    # direction/speed recovery, Figs 6-7
python run_multiplicity_experiment.py # source-multiplicity + detector-size scaling
python run_multipole_experiment.py    # multipole-order recovery, Figs 10-11
```

Each script writes its output to `results/*.json`. Figures are regenerated
separately from those JSON files (see the paper's figure-generation snippets,
not included as separate scripts here — flag an issue if you want these split
out).

## Honesty notes

- No bundled TDA library was available in the sandboxed environment this was
  built in, so `src/ph.py` implements Vietoris–Rips persistence from scratch.
  It's validated in-code against three closed-form cases (a full 2-skeleton of
  a complete graph, a hollow tetrahedron, a noisy circle) before being trusted
  on any simulated data — worth reading if you're auditing correctness.
- The multiplicity task (`src/multiplicity_task.py`) required retuning after
  an initial version produced non-separable footprints; this is disclosed in
  the paper (Section 8.1) rather than hidden.
- The multipole-order result (Section 9) is a candidate prediction checked
  only in simulation — not a claim about real detector data.
- All citations to the experimental dark-matter/gravitational-wave literature
  were individually verified against primary sources (journal pages, arXiv
  listings) rather than taken from memory.

## License

MIT — see `LICENSE`.
