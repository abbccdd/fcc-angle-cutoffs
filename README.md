# Angle-Dependent Stability Bounds and Adaptive Cutoffs for Complex Filon–Clenshaw–Curtis Moment Recurrences

Companion code, high-precision reference routines, unit tests, and benchmark datasets for the manuscript:

> **Ziheng Gong**, *Angle-dependent stability bounds and adaptive cutoffs for complex Filon–Clenshaw–Curtis moment recurrences*, School of Information Science and Engineering, Southeast University, Nanjing 211189, China (`213251567@seu.edu.cn`, ORCID: [0009-0002-4612-5311](https://orcid.org/0009-0002-4612-5311)).

## Overview

This repository provides a reproducible Python implementation of:
- **Commuting Hermitian-metric propagator & nonhomogeneous error bounds** (`src/propagator_bounds.py`): unitary–shear factorization $A_j = \mathcal{U}_j S_j$ in $H_j = I_2 + b_j \sigma_y$, $Q$-basis rotation identities, tightened $(1,1)$ Green's-function bounds, negative-real-axis lower bounds, $O(1)$-per-step nonhomogeneous majorant, first-order complex IEEE-754 running/inductive roundoff budgets, and the closed-form analytic cutoff $n_0^{\mathrm{ana}}(z)$.
- **Angle-adaptive hybrid FCC moment solver** (`src/fcc_weights.py`): faithful implementation of Domínguez's (2026) Algorithms 1–4 paired with $n_0^{\mathrm{ana}}(z)$, online running-error cutoff $n_0^{\mathrm{run}}(z,\tau)$, purely imaginary cutoff inheritance, and a deterministic Phase 2 spectral-resonance fallback hierarchy (heuristic $O(M)$ inverse-iteration probe, weak-decay cone advancement, Cauchy-interlacing shifts, and $O(M)$ partially pivoted banded LU fallback).
- **Independent high-precision references** (`src/reference_highprec.py`): 85–100 digit `mpmath` pivoted tridiagonal BVP solver with recurrence-residual verification, direct oscillatory-safe split-interval `mpmath.quad` integration, and exact closed-form test integrals.

## Repository Layout

- `src/propagator_bounds.py` — Propagator, Green's-function, nonhomogeneous, IEEE-754, and cutoff routines.
- `src/fcc_weights.py` — Baseline Domínguez Algorithm 4 and angle-adaptive hybrid solver (Algorithm 1).
- `src/reference_highprec.py` — Independent high-precision BVP and split-interval quadrature references.
- `src/run_r001_benchmark.py` — Reproduces `results/r001_sharpness.csv`, `results/r001_hybrid_grid.csv`, and `results/r001_quadrature_and_edges.csv`.
- `src/run_r002_figure_data.py` — Reproduces `results/r002_*.csv` (propagator curves, small-$|z|$ sweep, end-to-end FCC convergence).
- `src/run_r003_audit_checks.py` — Reproduces `results/r003_resonance_audit.csv`, `results/r003_ref_independence.csv`, and `results/r003_r10000_ref_convergence.csv`.
- `src/plot_figs_1_2.py`, `src/plot_figs_3_4.py` — Regenerates all four manuscript figures in `paper/figures/`.
- `tests/test_r001_comprehensive.py`, `tests/test_seed.py` — Full unit test suite (17 tests).
- `results/` — Pre-computed raw CSV datasets supporting every table and figure in the manuscript.

## Manuscript Figure & Table Reproducibility Mapping

| Manuscript item | Description | Data file(s) | Data script | Figure / test script |
|---|---|---|---|---|
| **Figure 1** | Stability phase diagram ($n_0^{\mathrm{ana}}$ vs.\ $n_0^{\mathrm{code}}$ and $n_*^{\mathrm{ana}}/R$) | Computed analytically | — | `src/plot_figs_1_2.py` |
| **Figure 2** | Propagator norm tightness & nonhomogeneous amplification ($R=1000$) | `results/r002_propagator_curves.csv`, `results/r001_sharpness.csv` | `src/run_r002_figure_data.py`, `src/run_r001_benchmark.py` | `src/plot_figs_1_2.py` |
| **Table 1** | Homogeneous & nonhomogeneous bound sharpness ($R=1000$, 63-case study) | `results/r001_sharpness.csv` | `src/run_r001_benchmark.py` | — |
| **Table 2** | 84-case hybrid benchmark (accuracy, Phase 2 size, $\kappa_2$, runtime) | `results/r001_hybrid_grid.csv` | `src/run_r001_benchmark.py` | — |
| **Figure 3** | Transition-window speedup, Phase 2 $\kappa_2$, and 84-case max weight error | `results/r001_hybrid_grid.csv` | `src/run_r001_benchmark.py` | `src/plot_figs_3_4.py` |
| **Table 3** | Phase 2 spectral-resonance stress test ($R\approx 893.8644$, $L=3456$) | `results/r003_resonance_audit.csv` | `src/run_r003_audit_checks.py` | `tests/test_r001_comprehensive.py` |
| **Figure 4(a)** | Small-modulus error sweep ($|z|\in[1,2.5]$, $L=24$) | `results/r002_small_z_sweep.csv` | `src/run_r002_figure_data.py` | `src/plot_figs_3_4.py` |
| **Figure 4(b)** | End-to-end FCC quadrature ($f_{\mathrm{osc}}$, $z=-0.1+5000\mathrm{i}$) | `results/r002_quadrature_convergence.csv`, `results/r001_quadrature_and_edges.csv` | `src/run_r002_figure_data.py`, `src/run_r001_benchmark.py` | `src/plot_figs_3_4.py` |
| **Sec. 5 refs** | High-precision reference cross-checks (35 moments & $R=10^4$ convergence) | `results/r003_ref_independence.csv`, `results/r003_r10000_ref_convergence.csv` | `src/run_r003_audit_checks.py` | `tests/test_r001_comprehensive.py` |

## Requirements & Quick Reproduction

Tested with Python 3.11, NumPy, SciPy, mpmath, and Matplotlib:

```bash
pip install -r requirements.txt

# 1. Run full unit test suite (17 tests)
python -m unittest discover -s tests -v

# 2. Reproduce benchmark and audit datasets (optional; pre-computed CSVs are in results/)
python -m src.run_r001_benchmark
python -m src.run_r002_figure_data
python -m src.run_r003_audit_checks

# 3. Regenerate manuscript figures into paper/figures/
python -m src.plot_figs_1_2
python -m src.plot_figs_3_4
```

## License

Released under the [MIT License](LICENSE).
