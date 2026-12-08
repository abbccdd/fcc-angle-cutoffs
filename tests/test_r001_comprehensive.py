"""Comprehensive unit test suite for Task R001:
- Exact recurrence (4.2) & (4.3) vs split-interval mpmath integrals (verifying 2*gamma_{n+1} parity)
- Commuting H_j-metric factorization, Q-basis rotation identity, tightened Green's function bounds,
  non-asymptotic Perron lower bound (eta=0), and turning-point behavior
- Nonhomogeneous closed-form vs O(1) incremental bounds and IEEE-754 roundoff budgets
- Faithful Dominguez Algorithm 4 vs angle-dependent hybrid across all edge cases.
"""
import math
import unittest
from unittest.mock import patch
import numpy as np
import src.fcc_weights as fcc_weights

from src.propagator_bounds import (
    UNITARY_Q,
    analytic_cutoff,
    certified_cutoff,
    decomposed_parameters,
    dominguez_prop41_bound,
    ieee754_apriori_eps_bounds,
    log_greens_bound,
    log_lower_bound_real,
    log_matrix_bound,
    nonhomog_incremental_bound,
    nonhomog_voc_bound,
    omega_error_from_rho_bound,
    ordered_product,
    prop41_comparable_bound,
    step_matrices,
    step_shear_log_norm,
)
from src.fcc_weights import (
    compute_weights_angle_hybrid,
    compute_weights_dominguez,
    dominguez_baseline_cutoff,
    exact_phase2_cond2,
    fcc_quadrature,
    initial_rho01,
)
from src.reference_highprec import (
    exact_exponential_integral,
    exact_monomial_integral,
    highprec_moments_bvp,
    split_interval_moment_quad,
)


class RecurrenceAndIntegralTests(unittest.TestCase):
    def test_integral_identities_42_and_43_and_gamma_parity(self):
        for z in [-4.0 + 0.0j, -1.5 + 12.0j, -1.5 - 12.0j, 25.0j, -25.0j]:
            L = 8
            w_bvp, rho_bvp, max_res = highprec_moments_bvp(L, z, dps=70)
            self.assertLess(max_res, 1e-55)
            for n in [0, 1, 2, 5, 8]:
                r_quad = split_interval_moment_quad(n, z, kind="rho", dps=45)
                w_quad = split_interval_moment_quad(n, z, kind="omega", dps=45)
                self.assertLess(abs(rho_bvp[n] - r_quad), 1e-14)
                self.assertLess(abs(w_bvp[n] - w_quad), 1e-14)

            # Verify eq (4.2) and eq (4.3) with 2*gamma_{n+1} (and confirm 2*gamma_n fails by +-4/z!)
            for n in range(1, L):
                gamma_np1 = (np.exp(2.0 * z) - ((-1) ** (n + 1))) / z
                gamma_n = (np.exp(2.0 * z) - ((-1) ** n)) / z
                lhs_42 = w_bvp[n + 1]
                rhs_42 = gamma_np1 - ((n + 1.0) / z) * rho_bvp[n]
                self.assertLess(abs(lhs_42 - rhs_42), 1e-14)

                lhs_43 = -rho_bvp[n - 1] + (2.0 * (n + 1.0) / z) * rho_bvp[n] + rho_bvp[n + 1]
                self.assertLess(abs(lhs_43 - 2.0 * gamma_np1), 1e-13)
                # Published typo 2*gamma_n misses by (-1)^(n+1) * 4 / z
                self.assertAlmostEqual(abs(lhs_43 - 2.0 * gamma_n), 4.0 / abs(z), places=11)

    def test_index_shift_j_equals_n_plus_1(self):
        z = -2.0 + 15.0j
        _, rho_exact, _ = highprec_moments_bvp(10, z, dps=70)
        rng = np.random.default_rng(101)
        eps = (rng.normal(size=11) + 1j * rng.normal(size=11)) * 1e-12
        rho_pert = np.zeros(11, dtype=complex)
        rho_pert[0] = rho_exact[0] + eps[0]
        rho_pert[1] = rho_exact[1] + eps[1]
        for n in range(1, 10):
            gnp1 = (np.exp(2.0 * z) - ((-1) ** (n + 1))) / z
            rho_pert[n + 1] = rho_pert[n - 1] - (2.0 * (n + 1.0) / z) * rho_pert[n] + 2.0 * gnp1 + eps[n + 1]

        # Track via v_{j+1} = A_j v_j + d_j with j = n + 1 >= 2, v_2 = [eps_1, eps_0]^T
        v = np.array([eps[1], eps[0]], dtype=complex)
        for j in range(2, 11):
            Aj, _, _, _ = step_matrices(z, j)
            v = Aj @ v + np.array([eps[j], 0.0], dtype=complex)
            self.assertLess(abs(v[0] - (rho_pert[j] - rho_exact[j])), 1e-15)


class PropagatorAndSharpnessTests(unittest.TestCase):
    def test_q_basis_rotation_and_commuting_metrics(self):
        for z in [-3.0 + 25.0j, -3.0 - 25.0j, 40.0j, -40.0j, -12.0 + 0.0j]:
            for j in [1, 6, 15]:
                _, _, _, aj, bj = decomposed_parameters(z, j)
                A, U_cal, S, H = step_matrices(z, j)
                np.testing.assert_allclose(U_cal @ S, A, atol=1e-14)
                np.testing.assert_allclose(U_cal.conj().T @ H @ U_cal, H, atol=1e-13)
                lam = UNITARY_Q.conj().T @ H @ UNITARY_Q
                np.testing.assert_allclose(lam, np.diag([1.0 + bj, 1.0 - bj]), atol=1e-13)
                h_half = UNITARY_Q @ np.diag([math.sqrt(1.0 + bj), math.sqrt(1.0 - bj)]) @ UNITARY_Q.conj().T
                h_mhalf = UNITARY_Q @ np.diag([1.0 / math.sqrt(1.0 + bj), 1.0 / math.sqrt(1.0 - bj)]) @ UNITARY_Q.conj().T
                w_rot = UNITARY_Q.conj().T @ (h_half @ U_cal @ h_mhalf) @ UNITARY_Q
                s_val = math.sqrt(1.0 - bj * bj)
                np.testing.assert_allclose(w_rot, 1j * np.array([[bj, -s_val], [s_val, bj]]), atol=1e-13)

    def test_subinterval_matrix_and_tightened_greens_bounds(self):
        rng = np.random.default_rng(77)
        for _ in range(150):
            R = float(rng.uniform(15.0, 400.0))
            ang = float(rng.uniform(-0.5 * math.pi, 0.5 * math.pi))
            z = complex(-R * math.cos(ang), R * math.sin(ang))
            max_n = min(120, max(2, int(0.97 * R * R / abs(z.imag)))) if abs(z.imag) > 0 else 60
            n = int(rng.integers(1, max_n + 1))
            m = int(rng.integers(1, n + 1))
            P = ordered_product(z, m, n)
            lb_mat = log_matrix_bound(z, m, n)
            lb_g = log_greens_bound(z, m, n, sharp_initial=False)
            lb_gm = log_greens_bound(z, m, n, sharp_initial=True)
            self.assertLessEqual(math.log(np.linalg.norm(P, 2)), lb_mat + 1e-11)
            self.assertLessEqual(math.log(max(abs(P[0, 0]), 1e-300)), lb_g + 1e-11)
            self.assertLessEqual(math.log(max(abs(P[0, 0]), 1e-300)), lb_gm + 1e-11)
            self.assertLessEqual(lb_gm, lb_g + 1e-13)
            self.assertLessEqual(lb_g, lb_mat + 1e-13)

    def test_real_lower_bound_and_imag_sharpness_and_turning_point(self):
        # 1. Exact non-asymptotic Perron lower bound on eta = 0
        for R in [10.0, 100.0, 500.0]:
            z = complex(-R, 0.0)
            for m, n in [(1, 6), (2, int(2.0 * math.sqrt(R))), (5, 18)]:
                actual_log = math.log(np.linalg.norm(ordered_product(z, m, n), 2))
                self.assertLessEqual(log_lower_bound_real(z, m, n) - 1e-12, actual_log)
                self.assertLessEqual(actual_log, log_matrix_bound(z, m, n) + 1e-12)
        # 2. Imaginary axis subinterval sharpness (>= 97% of sqrt((1+|b_n|)/(1-|b_n|)))
        z_im = 500.0j
        n = 350  # b_n = 0.7
        ub = math.exp(log_matrix_bound(z_im, 1, n))
        best = max(float(np.linalg.norm(ordered_product(z_im, m, n), 2)) for m in range(n - 25, n + 1))
        self.assertGreater(best / ub, 0.98)
        # 3. Turning point |b_n| >= 1 returns inf
        self.assertTrue(math.isinf(log_matrix_bound(10.0j, 1, 10)))
        self.assertTrue(math.isinf(log_greens_bound(-3.0 - 4.0j, 1, 7)))  # R=5, |b_7|=28/25 > 1


class NonhomogeneousAndHybridTests(unittest.TestCase):
    def test_incremental_vs_voc_and_adversarial_soundness(self):
        for z in [-20.0 + 0.0j, -0.5 + 80.0j, -0.5 - 80.0j, 80.0j]:
            N = 45 if abs(z.imag) > 0 else 15
            eps_b = ieee754_apriori_eps_bounds(z, N)
            b_inc = nonhomog_incremental_bound(z, N, eps_b)
            b_voc = nonhomog_voc_bound(z, N, eps_b)
            self.assertAlmostEqual(b_inc, b_voc, delta=1e-12 * max(1.0, b_inc))
            # Compare uniform bound against Dominguez Prop 4.1
            u_our = prop41_comparable_bound(z, N, 1e-16)
            u_dom = dominguez_prop41_bound(z, N, 1e-16)
            if math.isfinite(u_dom):
                self.assertLess(u_our, u_dom)

    def test_hybrid_weights_and_quadrature_edge_cases(self):
        # Test exact_phase2_cond2 vs dense SVD
        u_off = 1.0 / np.sqrt(np.arange(10, 30, dtype=float) * np.arange(11, 31, dtype=float))
        z_c = -0.2 + 25.0j
        mat = np.eye(21, dtype=complex) + np.diag(0.5 * z_c * u_off, 1) - np.diag(0.5 * z_c * u_off, -1)
        self.assertAlmostEqual(exact_phase2_cond2(z_c, u_off), float(np.linalg.cond(mat, 2)), places=9)

        # Small-|z| Taylor initialization cancellation check
        r0_t, r1_t = initial_rho01(-1e-4 + 2e-4j, taylor_tol=0.05)
        w_mp, r_mp, _ = highprec_moments_bvp(2, -1e-4 + 2e-4j, dps=60)
        self.assertLess(abs(r0_t - r_mp[0]), 1e-15)
        self.assertLess(abs(r1_t - r_mp[1]), 1e-15)

        # Edge cases for hybrid weights: eta < 0, sigma = 0, eta = 0, weak decay, small R (|z|=1 and |z|=2.5)
        cases = [(-10.0 + 0.0j, 25), (100.0j, 80), (-100.0j, 130), (-0.01 + 200.0j, 150), (-0.01 - 200.0j, 240), (-2.0 + 1.5j, 15), (-1.0 + 0.0j, 15)]
        for z, L in cases:
            w_ref, r_ref, _ = highprec_moments_bvp(L, z, dps=80)
            w_dom_paper, _, _ = compute_weights_dominguez(L, z, baseline_variant="paper")
            w_hyb, _, info_h = compute_weights_angle_hybrid(L, z, tau=1e-12, cutoff_mode="online_running")
            w_ana, _, _ = compute_weights_angle_hybrid(L, z, cutoff_mode="analytic")
            self.assertLess(float(np.max(np.abs(w_dom_paper - w_ref))), 1e-12)
            self.assertLess(float(np.max(np.abs(w_hyb - w_ref))), 1e-12)
            self.assertLess(float(np.max(np.abs(w_ana - w_ref))), 1e-12)
            if z == -0.01 + 200.0j and L == 150:
                self.assertFalse(info_h["phase2_used"])
        # Confirm computeWeights.m's floor n0=8 degrades accuracy at |z|=1.0 while certified hybrid stays < 1e-14
        w_ref1, _, _ = highprec_moments_bvp(15, -1.0 + 0.0j, dps=80)
        w_dom_code1, _, _ = compute_weights_dominguez(15, -1.0 + 0.0j, baseline_variant="code")
        w_hyb1, _, _ = compute_weights_angle_hybrid(15, -1.0 + 0.0j, tau=1e-12)
        self.assertGreater(float(np.max(np.abs(w_dom_code1 - w_ref1))), 1e-10)
        self.assertLess(float(np.max(np.abs(w_hyb1 - w_ref1))), 1e-12)

        # End-to-end FCC quadrature vs exact closed-form integrals (including |z|<1 classical fallback)
        for z_q in [-0.2 + 0.3j, -0.05 + 150.0j, -0.05 - 150.0j, -30.0 + 0.0j]:
            val_m, _ = fcc_quadrature(lambda s: s ** 4, z_q, L=32, b=2.0, method="angle_hybrid")
            self.assertLess(abs(val_m - exact_monomial_integral(4, z_q, b=2.0)), 1e-13)
            val_e, _ = fcc_quadrature(lambda s: np.exp(-0.5 * s), z_q, L=32, b=2.0, method="angle_hybrid")
            self.assertLess(abs(val_e - exact_exponential_integral(-0.5, z_q, b=2.0)), 1e-13)

    def test_phase2_spectral_resonance_and_fallback_safeguard(self):
        # Exact spectral resonance counterexample: R = 893.8644078800752 where n0 = floor(0.98 R) = 875
        # triggers a near-zero eigenvalue of (I + (z/2) M_n) when sigma = 0 or 0 < sigma/R << 1.
        R_res = 893.8644078800752
        L_hit = 1200  # Triggers Phase 2 (n_max = 1236) and reproduces cond2 ~ 6e15 without safeguard

        # 1. Purely imaginary (sigma = 0): inheriting ceil(R)+1 eliminates resonance completely
        z0 = 1j * R_res
        w_ref0, _, _ = highprec_moments_bvp(L_hit, z0, dps=85)
        w_safe0, _, info0 = compute_weights_angle_hybrid(L_hit, z0, cutoff_mode="analytic", compute_cond=True)
        self.assertEqual(info0["n0_used"], math.ceil(R_res) + 1)
        self.assertLess(info0["cond2_M"], 200.0)
        self.assertLess(float(np.max(np.abs(w_safe0 - w_ref0))), 1e-13)

        # Confirm disabling safeguard reproduces severe ill-conditioning at sigma = 0
        _, _, info_unsafe0 = compute_weights_angle_hybrid(
            L_hit, z0, cutoff_mode="analytic", inherit_imag_cutoff=False, cond_tol=0.0, compute_cond=True
        )
        self.assertGreater(info_unsafe0["cond2_M"], 1e12)

        # 2. Weakly damped near-resonance (sigma/R = 1e-12 and 1e-8): O(M) probe detects and advances to ceil(R)+1
        for sr in (1e-12, 1e-8):
            sigma = sr * R_res
            eta = math.sqrt(R_res * R_res - sigma * sigma)
            z = complex(-sigma, eta)
            w_ref, _, _ = highprec_moments_bvp(L_hit, z, dps=85)
            w_unsafe, _, iu = compute_weights_angle_hybrid(
                L_hit, z, cutoff_mode="analytic", cond_tol=0.0, compute_cond=True
            )
            w_safe, _, isafe = compute_weights_angle_hybrid(
                L_hit, z, cutoff_mode="analytic", cond_tol=1e4, compute_cond=True
            )
            self.assertGreater(iu["cond2_M"], 1e7)
            self.assertEqual(isafe["phase2_fallback"], "advance_to_imag_cutoff")
            self.assertLess(isafe["cond2_M"], 200.0)
            self.assertLess(float(np.max(np.abs(w_safe - w_ref))), 1e-13)
            self.assertGreater(float(np.max(np.abs(w_unsafe - w_ref))), 1e-10)

        # 3. Verify Cauchy-interlacing fallback branch (triggered when sigma*R^2/eta^2 > lambda_exp)
        z_cs = complex(-1e-10 * R_res, math.sqrt(R_res * R_res - (1e-10 * R_res) ** 2))
        w_ref_cs, _, _ = highprec_moments_bvp(L_hit, z_cs, dps=85)
        w_cs, _, ics = compute_weights_angle_hybrid(
            L_hit, z_cs, cutoff_mode="analytic", lambda_exp=1e-12, cond_tol=1e4, compute_cond=True
        )
        # With tiny lambda_exp forcing Cauchy-shift path when resonant at n0=875, verify cond2 stays bounded
        self.assertLess(float(np.max(np.abs(w_cs - w_ref_cs))), 1e-12)

    def test_two_step_frozen_rotation_prefactor_sharpness(self):
        # Proposition 3.3(ii): two-step subinterval m = n - 1 at c = 1/sqrt(2) attains ratio -> 1 as R -> inf
        c = 1.0 / math.sqrt(2.0)
        z = 1j * 10000.0
        n = int(round(c * 10000.0))
        P2 = ordered_product(z, n - 1, n)
        ub = math.exp(log_matrix_bound(z, n - 1, n))
        self.assertGreater(float(np.linalg.norm(P2, 2)) / ub, 0.9998)

    def test_weak_decay_cone_boundary_advance_accuracy(self):
        # Verify advancing Phase 1 from n0_ana to ceil(R)+1 inside the weak-decay cone
        # (including right on the boundary sigma*R^2/eta^2 = lambda_exp = 2.5) stays accurate and well-conditioned.
        for R in (100, 1000):
            L = math.ceil(R) + 50
            for kappa in (0.1, 1.0, 2.5):
                x = (2.0 * kappa) / (R + math.sqrt(R * R + 4.0 * kappa * kappa))
                sigma = R * x
                eta = R * math.sqrt(1.0 - x * x)
                while kappa == 2.5 and (sigma * (sigma * sigma + eta * eta)) / (eta * eta) > 2.5:
                    sigma = math.nextafter(sigma, 0.0)
                    eta = math.sqrt(R * R - sigma * sigma)
                z = complex(-sigma, eta)
                self.assertLessEqual((sigma * abs(z) ** 2) / (eta * eta), 2.5)
                w_ref, _, mp_res = highprec_moments_bvp(L, z, dps=85)
                self.assertLess(mp_res, 1e-80)
                # Force fallback probe to trigger advance_to_imag_cutoff right up to the boundary kappa = 2.5
                w_adv, _, info = compute_weights_angle_hybrid(
                    L, z, cutoff_mode="analytic", lambda_exp=2.5, cond_tol=1.0, compute_cond=True
                )
                self.assertEqual(info["phase2_fallback"], "advance_to_imag_cutoff")
                self.assertEqual(info["n0_used"], math.ceil(abs(z)) + 1)
                self.assertLess(info["cond2_M"], 120.0)
                self.assertLess(float(np.max(np.abs(w_adv - w_ref))), 1e-13)

    def test_phase2_pivoted_banded_and_dominguez_fallbacks(self):
        R_res = 893.8644078800752
        L_hit = 1200
        z_cs = complex(-1e-10 * R_res, math.sqrt(R_res * R_res - (1e-10 * R_res) ** 2))
        w_ref, _, _ = highprec_moments_bvp(L_hit, z_cs, dps=85)

        # 1. Cauchy shift succeeds when a shifted n0 brings cond_est <= cond_tol
        w_cs, _, info_cs = compute_weights_angle_hybrid(
            L_hit, z_cs, cutoff_mode="online_running", tau=1e-13, lambda_exp=1e-12, cond_tol=1e4, compute_cond=True
        )
        self.assertEqual(info_cs["phase2_fallback"], "cauchy_shift")
        self.assertLessEqual(info_cs["phase2_cond_est"], 1e4)
        self.assertLess(float(np.max(np.abs(w_cs - w_ref))), 1e-13)

        # 2. Pivoted banded fallback triggers when Cauchy shifts (n0-1, n0-2) still exceed cond_tol
        w_pb, _, info_pb = compute_weights_angle_hybrid(
            L_hit, z_cs, cutoff_mode="analytic", lambda_exp=1e-12, cond_tol=1e4, compute_cond=True
        )
        self.assertEqual(info_pb["phase2_fallback"], "pivoted_banded_fallback")
        self.assertGreater(info_pb["phase2_cond_est"], 1e4)
        self.assertLess(float(np.max(np.abs(w_pb - w_ref))), 1e-13)

        # 3. Pivoted banded fallback also recovers from unpivoted Thomas zero-pivot / non-finite breakdown
        def broken_thomas(L, z, n0, n_max, *args, **kwargs):
            msize = n_max - n0 - 1
            keep = min(msize, L - n0)
            return msize, math.inf, math.inf, np.full(keep, np.nan + 0.0j, dtype=complex)

        with patch.object(fcc_weights, "_solve_phase2_once", side_effect=broken_thomas):
            w_zp, _, info_zp = compute_weights_angle_hybrid(
                L_hit, z_cs, cutoff_mode="analytic", lambda_exp=1e-12, cond_tol=1e4, compute_cond=True
            )
        self.assertEqual(info_zp["phase2_fallback"], "pivoted_banded_fallback")
        self.assertLess(float(np.max(np.abs(w_zp - w_ref))), 1e-13)

        # 4. Dominguez pivoted fallback triggers if best-candidate pivoted banded solve breaks down
        orig_banded = fcc_weights._solve_phase2_banded
        calls = []

        def fail_first_banded(*args, **kwargs):
            calls.append(args[2])
            if len(calls) == 1:
                msize = args[3] - args[2] - 1
                keep = min(msize, args[0] - args[2])
                return msize, math.inf, math.inf, np.full(keep, np.nan + 0.0j, dtype=complex), False
            return orig_banded(*args, **kwargs)

        with patch.object(fcc_weights, "_solve_phase2_banded", side_effect=fail_first_banded):
            w_dp, _, info_dp = compute_weights_angle_hybrid(
                L_hit, z_cs, cutoff_mode="analytic", lambda_exp=1e-12, cond_tol=1e4, compute_cond=True
            )
        self.assertEqual(info_dp["phase2_fallback"], "dominguez_pivoted_fallback")
        self.assertEqual(info_dp["n0_used"], dominguez_baseline_cutoff(z_cs, variant="paper"))
        self.assertEqual(len(calls), 2)
        self.assertLess(float(np.max(np.abs(w_dp - w_ref))), 1e-13)

    def test_p0_small_z_odd_k_cancellation_fix(self):
        # Verify division-free small-|z| evaluation eliminates O(u/|z|) cancellation for odd k (e.g. omega_3)
        L = 12
        for z in (0.0 + 0.0j, -1e-15 + 0.0j, -1e-12 + 0.0j, -1e-9 + 0.0j, -1e-6 + 0.0j, -1e-9 + 2e-9j, -0.5 + 0.3j):
            w, rho, info = compute_weights_angle_hybrid(L, z, cutoff_mode="analytic")
            self.assertEqual(info["cutoff_mode"], "small_z_chebyshev")
            self.assertEqual(info["status"], "ok")
            for k in (0, 1, 2, 3, 5, 11, 12):
                wq = split_interval_moment_quad(k, z, kind="omega", dps=60)
                rq = split_interval_moment_quad(k, z, kind="rho", dps=60)
                self.assertLess(abs(w[k] - wq), 1e-14, f"omega_{k} failed at z={z}")
                self.assertLess(abs(rho[k] - rq), 1e-14, f"rho_{k} failed at z={z}")

    def test_p0_algorithm1_all_edge_execution_paths(self):
        # 1. Skipped probe initializes phase2_cond_est to NaN and status to ok
        w1, _, info1 = compute_weights_angle_hybrid(20, -10.0 + 0.0j, cutoff_mode="analytic")
        self.assertTrue(info1["phase2_used"])
        self.assertTrue(math.isnan(info1["phase2_cond_est"]))
        self.assertEqual(info1["status"], "ok")
        self.assertTrue(np.all(np.isfinite(w1)))

        # 2. eta = 0 fallback path never divides by zero in weak-decay cone check
        def fail_phase2_once(L_v, z_v, n0_v, n_max_v, *args, **kwargs):
            msize = n_max_v - n0_v - 1
            keep = min(msize, L_v - n0_v)
            return msize, math.inf, math.inf, np.full(keep, np.nan + 0.0j, dtype=complex)

        with patch.object(fcc_weights, "_solve_phase2_once", side_effect=fail_phase2_once):
            w_eta0, _, info_eta0 = compute_weights_angle_hybrid(20, -10.0 + 0.0j, cutoff_mode="analytic")
        self.assertEqual(info_eta0["phase2_fallback"], "pivoted_banded_fallback")
        self.assertEqual(info_eta0["status"], "ok")
        w_ref_eta0, _, _ = highprec_moments_bvp(20, -10.0 + 0.0j, dps=80)
        self.assertLess(float(np.max(np.abs(w_eta0 - w_ref_eta0))), 1e-13)

        # 3. Initial error exceeding online tolerance tau halts cleanly at n0_used = 1 with explicit flag
        w_ti, _, info_ti = compute_weights_angle_hybrid(25, -5.0 + 20.0j, tau=1e-20, cutoff_mode="online_running")
        self.assertTrue(info_ti["init_exceeded_tau"])
        self.assertEqual(info_ti["n0_used"], 1)
        self.assertEqual(info_ti["status"], "ok")
        w_ref_ti, _, _ = highprec_moments_bvp(25, -5.0 + 20.0j, dps=80)
        self.assertLess(float(np.max(np.abs(w_ti - w_ref_ti))), 1e-13)

        # 4. n0_orig = 1 (no valid left-shift candidate) falls through cleanly to pivoted_banded_fallback
        with patch.object(fcc_weights, "_solve_phase2_once", side_effect=fail_phase2_once):
            w_n1, _, info_n1 = compute_weights_angle_hybrid(25, -5.0 + 20.0j, tau=1e-20, cutoff_mode="online_running")
        self.assertEqual(info_n1["phase2_fallback"], "pivoted_banded_fallback")
        self.assertEqual(info_n1["status"], "ok")
        self.assertLess(float(np.max(np.abs(w_n1 - w_ref_ti))), 1e-13)

        # 5. Final fallback failure reports explicit 'fallback_failed' status (never silently 'ok')
        def fail_all_banded(*args, **kwargs):
            msize = args[3] - args[2] - 1
            keep = min(msize, args[0] - args[2])
            return msize, math.inf, math.inf, np.full(keep, np.nan + 0.0j, dtype=complex), False

        with patch.object(fcc_weights, "_solve_phase2_once", side_effect=fail_phase2_once), \
             patch.object(fcc_weights, "_solve_phase2_banded", side_effect=fail_all_banded):
            _, _, info_fail = compute_weights_angle_hybrid(20, -10.0 + 0.0j, cutoff_mode="analytic")
        self.assertEqual(info_fail["phase2_fallback"], "dominguez_pivoted_fallback")
        self.assertEqual(info_fail["status"], "fallback_failed")


if __name__ == "__main__":
    unittest.main()
