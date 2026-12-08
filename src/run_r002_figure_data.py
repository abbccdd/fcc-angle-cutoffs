"""Generate reproducible supplementary datasets for Figures 2 and 4."""
from __future__ import annotations
import csv, math
from pathlib import Path
import numpy as np
import mpmath as mp

from src.propagator_bounds import (
    log_matrix_bound, log_lower_bound_real, log_wkb_adiabatic_estimate,
    dominguez_prop41_bound,
)
from src.fcc_weights import (
    compute_weights_dominguez, compute_weights_angle_hybrid, fcc_quadrature,
)
from src.reference_highprec import highprec_moments_bvp, highprec_quadrature_split

RESULTS = Path("results")


def generate_propagator_curves() -> None:
    """Propagator 2-norm trajectories vs n at R=1000 for Figure 2a."""
    R = 1000.0
    ratios = [0.0, 1e-3, 1e-2, 0.1, 1.0]
    rows = []
    for sr in ratios:
        sigma = R * sr
        eta = math.sqrt(max(0.0, (R - sigma) * (R + sigma)))
        z = complex(-sigma, eta)
        ns = sorted(set(
            list(range(2, 60, 4))
            + list(range(60, 260, 15))
            + list(range(260, 960, 35))
            + [950]
        ))
        P = np.eye(2, dtype=complex)
        cur = 1
        for n in ns:
            if abs(n * eta / (R * R)) >= 0.995:
                break
            while cur < n:
                cur += 1
                a = cur * sigma / (R * R)
                b = cur * eta / (R * R)
                P = np.array([[2.0 * (a + 1j * b), 1.0], [1.0, 0.0]], dtype=complex) @ P
            act = float(np.linalg.norm(P, 2))
            log_ub = log_matrix_bound(z, 2, n)
            if log_ub > math.log(1e8):
                break
            ub = math.exp(log_ub)
            lb = math.exp(log_lower_bound_real(z, 2, n)) if sr == 1.0 else math.nan
            wkb = math.exp(log_wkb_adiabatic_estimate(z, 2, n))
            dom = dominguez_prop41_bound(z, n, eps=1.0)
            rows.append(dict(
                R=R, sigma_over_R=sr, n=n, actual=act, upper_bound=ub,
                real_lower=lb, wkb=wkb, dom_prop41=dom,
            ))
    with (RESULTS / "r002_propagator_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} rows to results/r002_propagator_curves.csv")


def generate_small_z_sweep() -> None:
    """Small-|z| sweep illustrating computeWeights.m n0>=8 floor defect (Fig 4a)."""
    L = 24
    Rs = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0, 20.0]
    rows = []
    for sr in [1.0, 0.8]:
        for R in Rs:
            sigma = R * sr
            eta = math.sqrt(max(0.0, (R - sigma) * (R + sigma)))
            z = complex(-sigma, eta)
            ref_w, ref_rho, res = highprec_moments_bvp(L, z, dps=85)
            w_dom, _, info_dom = compute_weights_dominguez(L, z, baseline_variant="code")
            w_hyb, _, info_hyb = compute_weights_angle_hybrid(L, z, cutoff_mode="online_running", tau=1e-12)
            w_ana, _, info_ana = compute_weights_angle_hybrid(L, z, cutoff_mode="analytic")
            rows.append(dict(
                R=R, sigma_over_R=sr, L=L, ref_res=res,
                dom_n0=info_dom["n0_used"], hyb_n0=info_hyb["n0_used"], ana_n0=info_ana["n0_used"],
                err_dom=float(np.max(np.abs(w_dom - ref_w))),
                err_hyb=float(np.max(np.abs(w_hyb - ref_w))),
                err_ana=float(np.max(np.abs(w_ana - ref_w))),
            ))
    with (RESULTS / "r002_small_z_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} rows to results/r002_small_z_sweep.csv")


def generate_quadrature_convergence() -> None:
    """End-to-end FCC convergence for f_osc at z = -0.1 + 5000j (Fig 4b)."""
    z = complex(-0.1, 5000.0)
    f_np = lambda s: np.cos(5.0 * np.pi * s) / (4.0 + np.sin(4.0 * np.pi * s))
    f_mp = lambda s: mp.cos(5 * mp.pi * s) / (4 + mp.sin(4 * mp.pi * s))
    exact = highprec_quadrature_split(f_mp, z, dps=45)
    Ls = [16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024]
    rows = []
    for L in Ls:
        val_dom, info_dom = fcc_quadrature(f_np, z, L=L, method="dominguez")
        val_ana, info_ana = fcc_quadrature(f_np, z, L=L, method="angle_hybrid", cutoff_mode="analytic")
        val_hyb, info_hyb = fcc_quadrature(f_np, z, L=L, method="angle_hybrid", cutoff_mode="online_running", tau=1e-12)
        rows.append(dict(
            L=L,
            dom_n0=info_dom["n0_used"], dom_p2=info_dom["phase2_used"], dom_p2_size=info_dom["phase2_size"],
            ana_n0=info_ana["n0_used"], ana_p2=info_ana["phase2_used"],
            err_dom=abs(val_dom - exact),
            err_ana=abs(val_ana - exact),
            err_hyb=abs(val_hyb - exact),
        ))
    with (RESULTS / "r002_quadrature_convergence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} rows to results/r002_quadrature_convergence.csv")


if __name__ == "__main__":
    generate_propagator_curves()
    generate_small_z_sweep()
    generate_quadrature_convergence()
