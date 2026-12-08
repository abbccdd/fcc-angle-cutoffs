"""Reproducible R001 benchmark suite generating raw CSVs in results/:
1. results/r001_sharpness.csv: homogeneous & nonhomogeneous bound sharpness across angles/scales
2. results/r001_hybrid_grid.csv: Dominguez Alg. 4 vs angle-dependent hybrid across R, sigma/R, L
3. results/r001_quadrature_and_edges.csv: end-to-end FCC quadrature & edge/failure-case audit.
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.propagator_bounds import (
    analytic_cutoff,
    dominguez_prop41_bound,
    log_greens_bound,
    log_lower_bound_real,
    log_matrix_bound,
    log_wkb_adiabatic_estimate,
    nonhomog_incremental_bound,
    ordered_product,
    prop41_comparable_bound,
    step_matrices,
)
from src.fcc_weights import (
    compute_weights_angle_hybrid,
    compute_weights_dominguez,
    dominguez_baseline_cutoff,
    fcc_quadrature,
)
from src.reference_highprec import (
    exact_exponential_integral,
    highprec_moments_bvp,
    highprec_quadrature_split,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_sharpness_audit(out_dir: Path) -> list[dict]:
    rows = []
    for R in [10.0, 100.0, 1000.0]:
        for s_ratio in [0.0, 1e-5, 1e-3, 1e-2, 0.1, 0.5, 1.0]:
            sigma = R * s_ratio
            eta = math.sqrt(max(0.0, (R - sigma) * (R + sigma)))
            z = complex(-sigma, eta)
            n_ana = analytic_cutoff(z, lambda_exp=2.5, c_max=0.95)
            n = min(max(2, n_ana), int(0.95 * R) if eta > 0 else int(3.0 * math.sqrt(R)))
            for m_label, m in [("from_2", 2), ("mid_sub", max(2, (2 + n) // 2)), ("near_n", max(2, n - 5))]:
                if m > n:
                    continue
                P = ordered_product(z, m, n)
                actual_mat = float(np.linalg.norm(P, 2))
                actual_g11 = abs(P[0, 0])
                ub_mat = math.exp(min(700.0, log_matrix_bound(z, m, n)))
                ub_g11 = math.exp(min(700.0, log_greens_bound(z, m, n, sharp_initial=True)))
                wkb_est = math.exp(min(700.0, log_wkb_adiabatic_estimate(z, m, n)))
                lb_real = math.exp(min(700.0, log_lower_bound_real(z, m, n))) if eta == 0.0 else float("nan")

                # Exact adversarial uniform-eps nonhomogeneous supremum at N=n (only once for m=2)
                adv_sup = float("nan")
                inc_ub = float("nan")
                prop41_our = float("nan")
                prop41_dom = float("nan")
                if m_label == "from_2":
                    Q_acc = np.eye(2, dtype=complex)
                    adv_sup = 1.0
                    for k in range(n - 1, 1, -1):
                        Ak1, _, _, _ = step_matrices(z, k + 1)
                        Q_acc = Q_acc @ Ak1
                        adv_sup += abs(Q_acc[0, 0])
                    A2, _, _, _ = step_matrices(z, 2)
                    Q_acc = Q_acc @ A2
                    adv_sup += abs(Q_acc[0, 0]) + abs(Q_acc[0, 1])
                    inc_ub = nonhomog_incremental_bound(z, n, np.ones(n + 1))
                    prop41_our = prop41_comparable_bound(z, n, 1.0)
                    prop41_dom = dominguez_prop41_bound(z, n, 1.0)

                rows.append({
                    "R": R, "sigma_over_R": s_ratio, "m_case": m_label, "m": m, "n": n,
                    "actual_norm2": actual_mat, "bound_norm2": ub_mat, "ratio_norm2": actual_mat / ub_mat,
                    "wkb_est": wkb_est, "real_lower_bound": lb_real,
                    "actual_g11": actual_g11, "bound_g11": ub_g11, "ratio_g11": actual_g11 / ub_g11,
                    "nonhomog_adv_sup": adv_sup, "nonhomog_inc_bound": inc_ub,
                    "nonhomog_prop41_our": prop41_our, "nonhomog_prop41_dom": prop41_dom,
                })
    write_csv(out_dir / "r001_sharpness.csv", rows)
    return rows


def _timed_eval(fn, reps: int = 5):
    times = []
    out = None
    for _ in range(reps):
        w, r, info = fn()
        times.append(float(info["t_total_sec"]))
        out = (w, r, info)
    return out[0], out[1], out[2], statistics.median(times)


def run_hybrid_grid_benchmark(out_dir: Path) -> list[dict]:
    rows = []
    for R in [10.0, 100.0, 1000.0, 10000.0]:
        for s_ratio in [0.0, 1e-5, 1e-3, 1e-2, 0.1, 0.5, 1.0]:
            sigma = R * s_ratio
            eta = math.sqrt(max(0.0, (R - sigma) * (R + sigma)))
            z = complex(-sigma, eta)
            n0_dom = dominguez_baseline_cutoff(z, variant="code")
            n0_ana = analytic_cutoff(z, lambda_exp=2.5, c_max=0.98)

            l_small = max(3, int(1.5 * math.sqrt(R)))
            if n0_ana > n0_dom + 4:
                l_mid = max(n0_dom + 2, min(int(0.85 * n0_ana), int(0.85 * R)))
            else:
                l_mid = max(n0_dom + 4, int(0.5 * R))
            l_large = int(1.25 * R) + 4
            L_list = [("L<=2sqrtR", l_small), ("mid_transition", l_mid), ("L>R", l_large)]

            w_ref_all, r_ref_all, rec_res = highprec_moments_bvp(l_large, z, dps=85, verify_residual=True)
            reps = 3 if R >= 10000.0 else 7

            for regime, L in L_list:
                w_ref = w_ref_all[: L + 1]
                r_ref = r_ref_all[: L + 1]

                w_d, r_d, info_d, med_d = _timed_eval(
                    lambda: compute_weights_dominguez(L, z, baseline_variant="code", compute_cond=False), reps=reps
                )
                _, _, info_dc = compute_weights_dominguez(L, z, baseline_variant="code", compute_cond=True)

                w_h, r_h, info_h, med_h = _timed_eval(
                    lambda: compute_weights_angle_hybrid(L, z, tau=1e-12, cutoff_mode="online_running", compute_cond=False),
                    reps=reps,
                )
                _, _, info_hc = compute_weights_angle_hybrid(L, z, tau=1e-12, cutoff_mode="online_running", compute_cond=True)

                w_a, r_a, info_a, med_a = _timed_eval(
                    lambda: compute_weights_angle_hybrid(L, z, cutoff_mode="analytic", compute_cond=False), reps=reps
                )
                _, _, info_ac = compute_weights_angle_hybrid(L, z, cutoff_mode="analytic", compute_cond=True)

                rows.append({
                    "R": R, "sigma_over_R": s_ratio, "regime": regime, "L": L, "ref_residual": rec_res,
                    "dom_n0": info_d["n0_used"], "dom_p2": info_d["phase2_used"], "dom_p2_size": info_d["phase2_size"],
                    "dom_cond2_M": info_dc["cond2_M"], "dom_err_w": float(np.max(np.abs(w_d - w_ref))),
                    "dom_err_rho": float(np.max(np.abs(r_d - r_ref))), "dom_time_ms": med_d * 1e3,
                    "hyb_n0": info_h["n0_used"], "hyb_p2": info_h["phase2_used"], "hyb_p2_size": info_h["phase2_size"],
                    "hyb_cond2_M": info_hc["cond2_M"], "hyb_cert_p1": info_h["certified_p1_err"],
                    "hyb_err_w": float(np.max(np.abs(w_h - w_ref))), "hyb_err_rho": float(np.max(np.abs(r_h - r_ref))),
                    "hyb_time_ms": med_h * 1e3, "hyb_cutoff_ms": info_h["t_cutoff_sec"] * 1e3,
                    "ana_n0": info_a["n0_used"], "ana_p2": info_a["phase2_used"],
                    "ana_cond2_M": info_ac["cond2_M"], "ana_fallback": info_a["phase2_fallback"],
                    "ana_err_w": float(np.max(np.abs(w_a - w_ref))), "ana_time_ms": med_a * 1e3,
                    "speedup_ana_vs_dom": med_d / max(med_a, 1e-12),
                    "speedup_hyb_vs_dom": med_d / max(med_h, 1e-12),
                })
        print(f"[Grid] Completed R={R}", flush=True)
    write_csv(out_dir / "r001_hybrid_grid.csv", rows)
    return rows


def run_quadrature_and_edges(out_dir: Path) -> list[dict]:
    import mpmath as mp
    rows = []
    f_osc_np = lambda s: np.cos(5.0 * np.pi * s) / (4.0 + np.sin(4.0 * np.pi * s))
    f_osc_mp = lambda s: mp.cos(5 * mp.pi * s) / (4 + mp.sin(4 * mp.pi * s))
    test_cases = [
        ("small_R_classical", -0.2 + 0.4j, 32),
        ("small_R_boundary_1", -1.0 + 0.0j, 24),
        ("small_R_2p5", -2.0 + 1.5j, 24),
        ("neg_eta_weak_decay", -0.05 - 500.0j, 128),
        ("pos_eta_weak_decay", -0.05 + 500.0j, 128),
        ("large_R_weak_decay", -0.1 + 5000.0j, 256),
        ("near_tp_0p98R", -0.01 + 1000.0j, 980),
        ("beyond_tp_1p2R", -0.01 + 1000.0j, 1200),
    ]
    for label, z, L in test_cases:
        ref_exp = exact_exponential_integral(-0.5, z, b=2.0, dps=70)
        ref_osc = highprec_quadrature_split(f_osc_mp, z, b=2.0, dps=45)
        q_exp_dom, idom = fcc_quadrature(lambda s: np.exp(-0.5 * s), z, L=L, b=2.0, method="dominguez")
        q_exp_hyb, ihyb = fcc_quadrature(lambda s: np.exp(-0.5 * s), z, L=L, b=2.0, method="angle_hybrid", cutoff_mode="online_running")
        q_exp_ana, iana = fcc_quadrature(lambda s: np.exp(-0.5 * s), z, L=L, b=2.0, method="angle_hybrid", cutoff_mode="analytic")
        q_osc_dom, _ = fcc_quadrature(f_osc_np, z, L=L, b=2.0, method="dominguez")
        q_osc_hyb, _ = fcc_quadrature(f_osc_np, z, L=L, b=2.0, method="angle_hybrid", cutoff_mode="online_running")
        rows.append({
            "case": label, "z_real": z.real, "z_imag": z.imag, "L": L,
            "dom_n0": idom["n0_used"], "dom_p2": idom["phase2_used"],
            "hyb_n0": ihyb["n0_used"], "hyb_p2": ihyb["phase2_used"],
            "ana_n0": iana["n0_used"], "ana_p2": iana["phase2_used"],
            "err_exp_dom": abs(q_exp_dom - ref_exp), "err_exp_hyb": abs(q_exp_hyb - ref_exp),
            "err_exp_ana": abs(q_exp_ana - ref_exp),
            "err_osc_dom": abs(q_osc_dom - ref_osc), "err_osc_hyb": abs(q_osc_hyb - ref_osc),
        })
    write_csv(out_dir / "r001_quadrature_and_edges.csv", rows)
    return rows


def main() -> None:
    out_dir = Path("results")
    print("Running sharpness audit...", flush=True)
    s_rows = run_sharpness_audit(out_dir)
    print(f"Saved {len(s_rows)} rows to results/r001_sharpness.csv", flush=True)
    print("Running full parameter-grid hybrid benchmark...", flush=True)
    g_rows = run_hybrid_grid_benchmark(out_dir)
    print(f"Saved {len(g_rows)} rows to results/r001_hybrid_grid.csv", flush=True)
    print("Running end-to-end quadrature & edge-case audit...", flush=True)
    q_rows = run_quadrature_and_edges(out_dir)
    print(f"Saved {len(q_rows)} rows to results/r001_quadrature_and_edges.csv", flush=True)


if __name__ == "__main__":
    main()
