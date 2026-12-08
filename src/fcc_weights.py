"""Faithful reproduction of Dominguez (2026) Algorithms 1-4 (computeWeights.m / CleCurExpRule.m)
and the angle-dependent cutoff hybrid algorithm (Task R001).
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, Optional, Tuple, Union
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal, solve_banded

from src.propagator_bounds import (
    IEEE754_UNIT_ROUNDOFF,
    analytic_cutoff,
    certified_cutoff,
    decomposed_parameters,
    init_fp_bounds,
    local_fp_step_bound,
    omega_error_from_rho_bound,
)


def thomas_solve(sub: np.ndarray, diag: np.ndarray, sup: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve tridiagonal system A x = rhs without pivoting (faithful to thomas_algorithm.m)."""
    x, _ = thomas_solve_with_cond_probe(sub, diag, sup, rhs, probe_cond=False)
    return x


def thomas_solve_with_cond_probe(
    sub: np.ndarray,
    diag: np.ndarray,
    sup: np.ndarray,
    rhs: np.ndarray,
    probe_cond: bool = False,
    n_iter: int = 3,
) -> Tuple[np.ndarray, float]:
    """Solve tridiagonal system A x = rhs via Thomas elimination, optionally returning an O(M)
    heuristic inverse-iteration estimate of ||A^{-1}||_2 reusing the computed LU factors (starting from e_1).
    """
    n = len(rhs)
    b_mod = np.array(diag, dtype=complex, copy=True)
    d_mod = np.array(rhs, dtype=complex, copy=True)
    m_fac = np.empty(max(0, n - 1), dtype=complex) if probe_cond else None
    try:
        for i in range(1, n):
            if b_mod[i - 1] == 0.0 or not np.isfinite(b_mod[i - 1]):
                return np.full(n, np.nan + 0.0j, dtype=complex), math.inf
            m = sub[i - 1] / b_mod[i - 1]
            if probe_cond:
                m_fac[i - 1] = m
            b_mod[i] -= m * sup[i - 1]
            d_mod[i] -= m * d_mod[i - 1]
        if b_mod[n - 1] == 0.0 or not np.isfinite(b_mod[n - 1]):
            return np.full(n, np.nan + 0.0j, dtype=complex), math.inf
        x = np.empty(n, dtype=complex)
        x[n - 1] = d_mod[n - 1] / b_mod[n - 1]
        for i in range(n - 2, -1, -1):
            x[i] = (d_mod[i] - sup[i] * x[i + 1]) / b_mod[i]
    except (ZeroDivisionError, FloatingPointError, OverflowError):
        return np.full(n, np.nan + 0.0j, dtype=complex), math.inf

    if not np.all(np.isfinite(x)):
        return x, math.inf

    if not probe_cond:
        return x, float("nan")

    # O(M) heuristic inverse-iteration probe starting from e_1
    v = np.zeros(n, dtype=complex)
    v[0] = 1.0
    inv_norm_est = 1.0
    w = np.empty(n, dtype=complex)
    try:
        for _ in range(n_iter):
            y = v.copy()
            for i in range(1, n):
                y[i] -= m_fac[i - 1] * y[i - 1]
            w[n - 1] = y[n - 1] / b_mod[n - 1]
            for i in range(n - 2, -1, -1):
                w[i] = (y[i] - sup[i] * w[i + 1]) / b_mod[i]
            nrm = float(np.linalg.norm(w))
            if not math.isfinite(nrm):
                return x, math.inf
            inv_norm_est = nrm
            if nrm == 0.0:
                break
            v = w / nrm
    except (ZeroDivisionError, FloatingPointError, OverflowError):
        return x, math.inf
    return x, float(inv_norm_est)


def exact_phase2_cond2(z: complex, nsinv_off: np.ndarray) -> float:
    """Exact 2-norm condition number of (I + (z/2) M_n) in O(M^2)/O(M log M) tridiagonal time.

    Since M_n is real skew-symmetric tridiagonal with superdiagonal u = nsinv_off, I + (z/2) M_n
    is normal and unitarily similar to diag(1 + (i*z/2) * mu_k), where mu_k are the real
    eigenvalues of the symmetric tridiagonal matrix with zero diagonal and off-diagonal u.
    """
    m = len(nsinv_off) + 1
    if m <= 1:
        return 1.0
    mu = eigvalsh_tridiagonal(np.zeros(m, dtype=float), np.asarray(nsinv_off, dtype=float))
    sigma = -complex(z).real
    eta = complex(z).imag
    # |1 + (z/2)*(i*mu)| = |(1 - eta*mu/2) - i*(sigma*mu/2)|
    sv = np.hypot(1.0 - 0.5 * eta * mu, 0.5 * sigma * mu)
    sv_min = float(np.min(sv))
    if sv_min == 0.0:
        return math.inf
    return float(np.max(sv)) / sv_min


def initial_rho01(z: complex, taylor_tol: float = 0.05) -> Tuple[complex, complex]:
    """Compute (rho_0(z), rho_1(z)); uses Taylor series when |z| < taylor_tol to avoid 0/0 cancellation."""
    z = complex(z)
    if abs(z) < taylor_tol:
        # rho_0(z) = sum_{k>=0} (2z)^k / (k+1)! * 2
        # rho_1(z) = int_0^2 2(s-1) e^{zs} ds = 2 * sum_{k>=1} z^k * int_0^2 (s-1) s^k / k! ds
        r0 = 0.0j
        r1 = 0.0j
        zp = 1.0 + 0.0j
        fact = 1.0
        for k in range(30):
            if k > 0:
                zp *= z
                fact *= k
            # int_0^2 s^k ds = 2^{k+1}/(k+1); int_0^2 (s-1) s^k ds = 2^{k+1} * k / ((k+1)*(k+2))
            p2 = 2.0 ** (k + 1)
            r0 += (zp / fact) * (p2 / (k + 1.0))
            r1 += 2.0 * (zp / fact) * (p2 * k / ((k + 1.0) * (k + 2.0)))
        return r0, r1
    ez2 = np.exp(2.0 * z)
    r0 = (ez2 - 1.0) / z
    r1 = (2.0 * (1.0 + z + ez2 * (z - 1.0))) / (z * z)
    return complex(r0), complex(r1)


def compute_rho_max(z: complex, m0: int, r_param: float = 1.8, eps_tol: float = 1e-16) -> Tuple[complex, int, int]:
    """Algorithm 3 / computeRhoMax.m (parity-consistent even m1 from master branch).
    Returns (rho_M, mc, Msize), where rho_M approximates rho_{mc-1}(z) (1-based rho(mc)).
    """
    z = complex(z)
    m = 2 * math.ceil(math.log(5.0 / (eps_tol * max(abs(z), 1e-15) * r_param)) / math.log(1.0 + r_param)) + 2
    m1 = int(math.ceil(max(1.2 * abs(z) + 2.0, 16.0, m0 + 4.0) / 2.0)) * 2
    m2 = m1 + m
    ms = np.sqrt(np.arange(m1, m2 + 1, dtype=float))
    msinv = (1.0 / ms)[1:] * (1.0 / ms)[:-1]
    msize = len(ms) - 1
    gamma = np.exp(2.0 * z) / z
    gamma2 = 1.0 / z
    rhs = np.zeros(msize, dtype=complex)
    rhs[0::2] = 2.0 * gamma + 2.0 * gamma2
    rhs[1::2] = 2.0 * gamma - 2.0 * gamma2
    rhs = rhs / ms[1:]
    sub = -0.5 * z * msinv[1:]
    sup = 0.5 * z * msinv[1:]
    y0 = thomas_solve(sub, np.ones(msize, dtype=complex), sup, rhs)
    mc = (m1 + m2) // 2
    rho_m = 0.5 * z * (1.0 / math.sqrt(mc)) * y0[(m2 - m1) // 2 - 1]
    return complex(rho_m), int(mc), int(msize)


def dominguez_baseline_cutoff(z: complex, variant: str = "code") -> int:
    """Dominguez (2026) baseline cutoff n_0(z): 'code' matches computeWeights.m; 'paper' matches eq. (4.9)."""
    z = complex(z)
    r = abs(z)
    if z.real == 0.0:
        return max(math.ceil(r) + 1, 4) if variant == "code" else (math.ceil(r) + 1)
    if variant == "code":
        return 2 * max(math.ceil(math.sqrt(r)) + 1, 4)
    if variant == "paper":
        return math.ceil(2.0 * math.sqrt(r)) + 1
    raise ValueError(f"Unknown baseline variant: {variant}")


def _build_phase2_system(
    z: complex,
    n0: int,
    n_max: int,
    rho_max: complex,
    rho: np.ndarray,
    gamma: complex,
    gamma2: complex,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble Phase 2 tridiagonal system (I + (z/2) M_n) y = rhs for indices n0+1 .. n_max-1."""
    ns = np.sqrt(np.arange(n0 + 1, n_max + 1, dtype=float))
    nsinv = (1.0 / ns)[1:] * (1.0 / ns)[:-1]
    msize = len(ns) - 1
    rhs = np.zeros(msize, dtype=complex)
    rhs[0::2] = 2.0 * gamma + ((-1) ** (n0 + 1)) * 2.0 * gamma2
    rhs[1::2] = 2.0 * gamma - ((-1) ** (n0 + 1)) * 2.0 * gamma2
    rhs[0] += rho[n0]
    rhs[-1] -= rho_max
    rhs = rhs / ns[1:]
    sub = -0.5 * z * nsinv[1:]
    sup = 0.5 * z * nsinv[1:]
    return ns, nsinv, sub, sup, rhs


def _solve_phase2_once(
    L: int,
    z: complex,
    n0: int,
    n_max: int,
    rho_max: complex,
    rho: np.ndarray,
    gamma: complex,
    gamma2: complex,
    compute_cond: bool,
    probe_cond: bool = False,
) -> Tuple[int, float, float, np.ndarray]:
    """Solve Phase 2 tridiagonal system for indices n0+1 .. n_max-1 without mutating `rho`."""
    ns, nsinv, sub, sup, rhs = _build_phase2_system(z, n0, n_max, rho_max, rho, gamma, gamma2)
    msize = len(rhs)
    cond2 = exact_phase2_cond2(z, nsinv[1:]) if compute_cond else float("nan")
    aux, inv_norm_est = thomas_solve_with_cond_probe(sub, np.ones(msize, dtype=complex), sup, rhs, probe_cond=probe_cond)
    keep = min(msize, L - n0)
    tail_rho = (0.5 * z * (aux / ns[1:]))[:keep]
    return int(msize), float(cond2), float(inv_norm_est), tail_rho


def _solve_phase2_banded(
    L: int,
    z: complex,
    n0: int,
    n_max: int,
    rho_max: complex,
    rho: np.ndarray,
    gamma: complex,
    gamma2: complex,
    compute_cond: bool,
    res_tol: float = 1e-8,
) -> Tuple[int, float, float, np.ndarray, bool]:
    """Solve Phase 2 tridiagonal system via scipy.linalg.solve_banded((1, 1), ...) with partial pivoting.

    O(M) cost and immune to unpivoted Thomas zero-pivot breakdown. Returns
    (msize, cond2, rel_res, tail_rho, ok), where `ok` verifies finiteness, backward
    residual <= res_tol, and physical moment bound max|tail_rho| <= 10*pi.
    """
    ns, nsinv, sub, sup, rhs = _build_phase2_system(z, n0, n_max, rho_max, rho, gamma, gamma2)
    msize = len(rhs)
    keep = min(msize, L - n0)
    cond2 = exact_phase2_cond2(z, nsinv[1:]) if compute_cond else float("nan")
    ab = np.zeros((3, msize), dtype=complex)
    if msize > 1:
        ab[0, 1:] = sup
        ab[2, :-1] = sub
    ab[1, :] = 1.0
    if not (np.all(np.isfinite(ab)) and np.all(np.isfinite(rhs))):
        return int(msize), float(cond2), math.inf, np.full(keep, np.nan + 0.0j, dtype=complex), False
    try:
        aux = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=False, check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return int(msize), float(cond2), math.inf, np.full(keep, np.nan + 0.0j, dtype=complex), False

    if not np.all(np.isfinite(aux)):
        return int(msize), float(cond2), math.inf, np.full(keep, np.nan + 0.0j, dtype=complex), False

    ax = aux.copy()
    if msize > 1:
        ax[:-1] += sup * aux[1:]
        ax[1:] += sub * aux[:-1]
    res_inf = float(np.max(np.abs(ax - rhs)))
    a_inf = 1.0 + (2.0 * float(np.max(np.abs(sup))) if msize > 1 else 0.0)
    x_inf = float(np.max(np.abs(aux)))
    b_inf = float(np.max(np.abs(rhs)))
    denom = a_inf * x_inf + b_inf
    rel_res = res_inf / denom if denom > 0.0 else res_inf

    tail_rho = (0.5 * z * (aux / ns[1:]))[:keep]
    rho_finite = bool(np.all(np.isfinite(tail_rho)))
    rho_bounded = bool(rho_finite and (keep == 0 or float(np.max(np.abs(tail_rho))) <= 10.0 * math.pi))
    ok = bool(rho_bounded and math.isfinite(rel_res) and rel_res <= res_tol)
    return int(msize), float(cond2), float(rel_res), tail_rho, ok


def _solve_phase23_tail(
    L: int, z: complex, n0: int, rho: np.ndarray, gamma: complex, gamma2: complex, compute_cond: bool
) -> Tuple[int, int, float]:
    """Execute Phase 3 (Algorithm 3) and Phase 2 (Algorithm 2) for indices n0+1 .. L in-place on `rho`."""
    rho_max, n_max, p3_size = compute_rho_max(z, L)
    msize, cond2, _, tail_rho = _solve_phase2_once(
        L, z, n0, n_max, rho_max, rho, gamma, gamma2, compute_cond=compute_cond, probe_cond=False
    )
    rho[n0 + 1 : n0 + 1 + len(tail_rho)] = tail_rho
    return int(msize), int(p3_size), float(cond2)


def _omega_from_rho(L: int, z: complex, rho: np.ndarray, gamma: complex, gamma2: complex) -> np.ndarray:
    """Convert rho_0..rho_L to Chebyshev weights omega_0..omega_L via eq. (4.2)."""
    w = np.zeros(L + 1, dtype=complex)
    w[0] = rho[0]
    if L >= 1:
        w[1] = 0.5 * rho[1]
    if L >= 2:
        k_even = np.arange(2, L + 1, 2, dtype=float)
        w[2::2] = -(k_even / z) * rho[1:L:2] + (gamma - gamma2)
    if L >= 3:
        k_odd = np.arange(3, L + 1, 2, dtype=float)
        w[3::2] = -(k_odd / z) * rho[2:L:2] + (gamma + gamma2)
    return w


def compute_weights_dominguez(
    L: int,
    z: complex,
    n0: Optional[int] = None,
    baseline_variant: str = "code",
    compute_cond: bool = False,
    taylor_tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Union[int, float, bool]]]:
    """Faithful implementation of Dominguez (2026) Algorithm 4 / computeWeights.m."""
    z = complex(z)
    t0 = time.perf_counter()
    n0_val = dominguez_baseline_cutoff(z, variant=baseline_variant) if n0 is None else int(n0)
    t_cut = time.perf_counter() - t0

    t1 = time.perf_counter()
    rho = np.zeros(max(L + 2, 3), dtype=complex)
    rho[0], rho[1] = initial_rho01(z, taylor_tol=taylor_tol)
    gamma = np.exp(2.0 * z) / z
    gamma2 = 1.0 / z
    j_end = min(n0_val, L)
    for j in range(2, j_end + 1):
        rho[j] = rho[j - 2] - (2.0 * j / z) * rho[j - 1] + 2.0 * gamma + ((-1) ** (j + 1)) * 2.0 * gamma2
    t_p1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    p2_used = L > n0_val
    p2_size, p3_size, cond2 = (0, 0, 1.0)
    if p2_used:
        p2_size, p3_size, cond2 = _solve_phase23_tail(L, z, n0_val, rho, gamma, gamma2, compute_cond)
    rho_out = rho[: L + 1].copy()
    w_out = _omega_from_rho(L, z, rho_out, gamma, gamma2)
    t_p23 = time.perf_counter() - t2

    info: Dict[str, Union[int, float, bool]] = {
        "n0_used": int(n0_val),
        "phase1_steps": int(max(0, j_end - 1)),
        "phase2_used": bool(p2_used),
        "phase2_size": int(p2_size),
        "phase3_size": int(p3_size),
        "cond2_M": float(cond2),
        "t_cutoff_sec": float(t_cut),
        "t_phase1_sec": float(t_p1),
        "t_phase23_sec": float(t_p23),
        "t_total_sec": float(time.perf_counter() - t0),
    }
    return w_out, rho_out, info


def _compute_small_z_moments(L: int, z: complex, m_exp: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Division-free Chebyshev expansion of exp(z*s) for |z| < 1, avoiding O(u/|z|) cancellation
    in omega_k = gamma_k - (k/z)*rho_{k-1} for odd k as z -> 0.
    """
    z = complex(z)
    # Chebyshev coefficients a_0..a_{m_exp} of exp(z*(1 + cos(theta))) on [-1, 1]
    theta = np.arange(m_exp + 1, dtype=float) * (math.pi / m_exp)
    vals = np.exp(z * (1.0 + np.cos(theta)))
    a = idct_type1(vals)
    a[0] *= 0.5
    a[-1] *= 0.5
    # Classical Clenshaw-Curtis moments w0[j] = int_0^2 T_j(s-1) ds = 2/(1-j^2) (j even), 0 (j odd)
    j_max = L + m_exp
    w0 = np.zeros(j_max + 1, dtype=float)
    evens = np.arange(0, j_max + 1, 2, dtype=float)
    w0[0::2] = 2.0 / (1.0 - evens * evens)
    # T_k T_m = 0.5 * (T_{k+m} + T_{|k-m|})
    ks = np.arange(L + 1, dtype=int)[:, None]
    ms = np.arange(m_exp + 1, dtype=int)[None, :]
    w_out = 0.5 * ((w0[ks + ms] + w0[np.abs(ks - ms)]) @ a)
    # Exact identity U_n(x) - U_{n-2}(x) = 2 T_n(x) -> rho_n = rho_{n-2} + 2*omega_n (no division by z)
    rho_out = np.zeros(L + 1, dtype=complex)
    rho_out[0] = w_out[0]
    if L >= 1:
        rho_out[1] = 2.0 * w_out[1]
    for n in range(2, L + 1):
        rho_out[n] = rho_out[n - 2] + 2.0 * w_out[n]
    return w_out, rho_out


def compute_weights_angle_hybrid(
    L: int,
    z: complex,
    tau: float = 1e-12,
    cutoff_mode: str = "online_running",
    strict_tau: bool = True,
    gamma_cap: float = 10.0,
    lambda_exp: float = 2.5,
    c_max: float = 0.98,
    inherit_imag_cutoff: bool = True,
    cond_tol: float = 1e4,
    small_z_tol: float = 1.0,
    compute_cond: bool = False,
    taylor_tol: float = 0.05,
    u: float = IEEE754_UNIT_ROUNDOFF,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Union[int, float, bool, str]]]:
    """Angle-dependent hybrid FCC moment solver (Algorithm 1) for |z| >= 1, with division-free
    Chebyshev evaluation for |z| < small_z_tol (default 1.0) and deterministic Phase 2 fallback.
    """
    z = complex(z)
    if z.real > 0:
        raise ValueError(f"Requires Re(z) <= 0; got z={z}")
    t0 = time.perf_counter()
    r = abs(z)
    if r == 0.0 or r < small_z_tol:
        w_out, rho_out = _compute_small_z_moments(L, z)
        dt = time.perf_counter() - t0
        return w_out, rho_out, {
            "cutoff_mode": "small_z_chebyshev",
            "status": "ok",
            "init_exceeded_tau": False,
            "n0_used": 0,
            "phase1_steps": 0,
            "phase2_used": False,
            "phase2_size": 0,
            "phase3_size": 0,
            "cond2_M": 1.0,
            "phase2_cond_est": float("nan"),
            "phase2_fallback": "none",
            "certified_p1_err": 0.0,
            "t_cutoff_sec": 0.0,
            "t_phase1_sec": float(dt),
            "t_phase23_sec": 0.0,
            "t_total_sec": float(dt),
        }

    sigma = -z.real
    abs_eta = abs(z.imag)

    rho = np.zeros(max(L + 2, 3), dtype=complex)
    rho[0], rho[1] = initial_rho01(z, taylor_tol=taylor_tol)
    gamma = np.exp(2.0 * z) / z
    gamma2 = 1.0 / z

    cert_err = 0.0
    init_exceeded_tau = False
    if sigma == 0.0 and inherit_imag_cutoff:
        n0_val = math.ceil(r) + 1
        t_cut = time.perf_counter() - t0
        t1 = time.perf_counter()
        n0_used = min(n0_val, L)
        for j in range(2, n0_used + 1):
            rho[j] = rho[j - 2] - (2.0 * j / z) * rho[j - 1] + 2.0 * gamma + ((-1) ** (j + 1)) * 2.0 * gamma2
        t_p1 = time.perf_counter() - t1
    elif cutoff_mode == "online_running":
        t_cut = 0.0
        t1 = time.perf_counter()
        eps0, eps1 = init_fp_bounds(z, abs(rho[0]), abs(rho[1]), taylor_tol=taylor_tol, u=u)
        beta_hat = math.hypot(eps1, eps0)
        last_er = eps1
        cert_err = max(eps0, eps1)
        n0_used = 1
        if cert_err > tau:
            init_exceeded_tau = True
        else:
            for j in range(2, L + 1):
                t_c0 = time.perf_counter()
                _, _, _, aj, bj = decomposed_parameters(z, j)
                if abs(bj) >= 1.0:
                    t_cut += time.perf_counter() - t_c0
                    break
                psi_j = math.asinh(aj / math.sqrt((1.0 - bj) * (1.0 + bj)))
                ep = math.exp(psi_j)
                cand = rho[j - 2] - (2.0 * j / z) * rho[j - 1] + 2.0 * gamma + ((-1) ** (j + 1)) * 2.0 * gamma2
                eps_j = local_fp_step_bound(z, j, abs(rho[j - 2]), abs(rho[j - 1]), u=u)
                er_j = (ep / math.sqrt(1.0 - abs(bj))) * beta_hat + eps_j
                ew_j = omega_error_from_rho_bound(z, j, last_er, abs(rho[j - 1]), u=u)
                step_bound = max(er_j, ew_j)
                thresh = tau if strict_tau else max(tau, gamma_cap * (j + 1.0) * eps_j)
                t_cut += time.perf_counter() - t_c0
                if step_bound > thresh:
                    break
                rho[j] = cand
                n0_used = j
                last_er = er_j
                cert_err = max(cert_err, step_bound)
                _, _, _, _, bjp1 = decomposed_parameters(z, j + 1)
                if abs(bjp1) >= 1.0 and j < L:
                    break
                if j < L:
                    beta_hat = ep * beta_hat + eps_j / math.sqrt(1.0 + abs(bjp1))
        t_p1 = (time.perf_counter() - t1) - t_cut
    else:
        if cutoff_mode == "analytic":
            n0_val = analytic_cutoff(z, lambda_exp=lambda_exp, c_max=c_max)
        elif cutoff_mode == "certified_apriori":
            res = certified_cutoff(z, tau=tau, mode="apriori_fp", limit=L, u=u)
            n0_val, cert_err = int(res["n0"]), max(res["err_rho_bound"], res["err_omega_bound"])
        elif cutoff_mode == "certified_hybrid":
            res = certified_cutoff(z, tau=tau, gamma_cap=gamma_cap, mode="hybrid_budget", limit=L, u=u)
            n0_val, cert_err = int(res["n0"]), max(res["err_rho_bound"], res["err_omega_bound"])
        else:
            raise ValueError(f"Unknown cutoff_mode: {cutoff_mode}")
        t_cut = time.perf_counter() - t0
        t1 = time.perf_counter()
        n0_used = min(n0_val, L)
        for j in range(2, n0_used + 1):
            rho[j] = rho[j - 2] - (2.0 * j / z) * rho[j - 1] + 2.0 * gamma + ((-1) ** (j + 1)) * 2.0 * gamma2
        t_p1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    p2_used = L > n0_used
    p2_size, p3_size, cond2 = (0, 0, 1.0)
    cond_est = float("nan")
    fallback_mode = "none"
    status = "ok"

    if p2_used:
        rho_max, n_max, p3_size = compute_rho_max(z, L)
        probe_triggered = (
            cond_tol > 0.0
            and sigma > 0.0
            and n0_used < math.ceil(abs_eta) + 1
            and (1.0 + r / (n0_used + 2.0)) * (r / sigma) > cond_tol
        )
        p2_size, cond2, inv_est, tail_rho = _solve_phase2_once(
            L, z, n0_used, n_max, rho_max, rho, gamma, gamma2, compute_cond=compute_cond, probe_cond=probe_triggered
        )
        cond_est = (1.0 + r / (n0_used + 2.0)) * inv_est if probe_triggered else float("nan")
        solve_finite = bool(np.all(np.isfinite(tail_rho)))
        trigger_fallback = (
            (probe_triggered and (not math.isfinite(cond_est) or cond_est > cond_tol))
            or (not solve_finite)
        )

        if trigger_fallback:
            n0_orig = n0_used
            resolved = False
            in_weak_cone = (abs_eta > 0.0) and (sigma * r * r <= lambda_exp * abs_eta * abs_eta)

            # Fallback (a): inside weak-decay cone, advance to strictly diagonally dominant ceil(R)+1
            if in_weak_cone:
                n0_new = min(L, math.ceil(r) + 1)
                for j in range(n0_orig + 1, n0_new + 1):
                    rho[j] = rho[j - 2] - (2.0 * j / z) * rho[j - 1] + 2.0 * gamma + ((-1) ** (j + 1)) * 2.0 * gamma2
                if np.all(np.isfinite(rho[n0_orig + 1 : n0_new + 1])):
                    n0_used = n0_new
                    if L > n0_used:
                        ms_a, c2_a, inv_a, tail_a = _solve_phase2_once(
                            L, z, n0_used, n_max, rho_max, rho, gamma, gamma2, compute_cond=compute_cond, probe_cond=True
                        )
                        ce_a = (1.0 + r / (n0_used + 2.0)) * inv_a
                        adv_ok = bool(
                            np.all(np.isfinite(tail_a))
                            and math.isfinite(ce_a)
                            and (len(tail_a) == 0 or float(np.max(np.abs(tail_a))) <= 10.0 * math.pi)
                        )
                        if adv_ok:
                            p2_size, cond2, cond_est, tail_rho = ms_a, c2_a, ce_a, tail_a
                            fallback_mode = "advance_to_imag_cutoff"
                            rho[n0_used + 1 : n0_used + 1 + len(tail_rho)] = tail_rho
                            resolved = True
                    else:
                        p2_used = False
                        p2_size, cond2, cond_est = (0, 1.0, float("nan"))
                        fallback_mode = "advance_to_imag_cutoff"
                        resolved = True
                if not resolved:
                    n0_used = n0_orig

            # Fallback (b): heuristic shift candidates in {n0-1, n0-2} intersect [1, L-1]
            if not resolved and not in_weak_cone:
                best = (cond_est, n0_orig, p2_size, cond2, tail_rho)
                for dn in (1, 2):
                    n0_cand = n0_orig - dn
                    if not (1 <= n0_cand < L):
                        continue
                    ms_c, c2_c, inv_c, tail_c = _solve_phase2_once(
                        L, z, n0_cand, n_max, rho_max, rho, gamma, gamma2, compute_cond=compute_cond, probe_cond=True
                    )
                    ce_c = (1.0 + r / (n0_cand + 2.0)) * inv_c
                    if np.all(np.isfinite(tail_c)) and math.isfinite(ce_c) and (not math.isfinite(best[0]) or ce_c < best[0]):
                        best = (ce_c, n0_cand, ms_c, c2_c, tail_c)
                    if np.all(np.isfinite(tail_c)) and math.isfinite(ce_c) and (cond_tol <= 0.0 or ce_c <= cond_tol):
                        break
                cond_est, n0_used, p2_size, cond2, tail_rho = best
                if np.all(np.isfinite(tail_rho)) and math.isfinite(cond_est) and (cond_tol <= 0.0 or cond_est <= cond_tol):
                    fallback_mode = "cauchy_shift"
                    rho[n0_used + 1 : n0_used + 1 + len(tail_rho)] = tail_rho
                    resolved = True

            # Fallback (c1): deterministic O(M) partially pivoted banded solve of best candidate
            if not resolved:
                p2_size, cond2, _, tail_b, ok_b = _solve_phase2_banded(
                    L, z, n0_used, n_max, rho_max, rho, gamma, gamma2, compute_cond=compute_cond
                )
                if ok_b:
                    tail_rho = tail_b
                    fallback_mode = "pivoted_banded_fallback"
                    rho[n0_used + 1 : n0_used + 1 + len(tail_rho)] = tail_rho
                    resolved = True

            # Fallback (c2): Dominguez baseline cutoff ('paper') with partially pivoted banded solve
            if not resolved:
                n0_dom = min(L, dominguez_baseline_cutoff(z, variant="paper"))
                if n0_dom > n0_orig:
                    for j in range(n0_orig + 1, n0_dom + 1):
                        rho[j] = (
                            rho[j - 2]
                            - (2.0 * j / z) * rho[j - 1]
                            + 2.0 * gamma
                            + ((-1) ** (j + 1)) * 2.0 * gamma2
                        )
                n0_used = n0_dom
                fallback_mode = "dominguez_pivoted_fallback"
                if L > n0_used:
                    p2_size, cond2, _, tail_rho, ok_dom = _solve_phase2_banded(
                        L, z, n0_used, n_max, rho_max, rho, gamma, gamma2, compute_cond=compute_cond
                    )
                    rho[n0_used + 1 : n0_used + 1 + len(tail_rho)] = tail_rho
                    if not ok_dom:
                        status = "degraded" if np.all(np.isfinite(tail_rho)) else "fallback_failed"
                else:
                    p2_used = False
                    p2_size, cond2, cond_est = (0, 1.0, float("nan"))
                    if not np.all(np.isfinite(rho[: L + 1])):
                        status = "fallback_failed"
        else:
            rho[n0_used + 1 : n0_used + 1 + len(tail_rho)] = tail_rho

    rho_out = rho[: L + 1].copy()
    w_out = _omega_from_rho(L, z, rho_out, gamma, gamma2)
    if status == "ok" and not (np.all(np.isfinite(rho_out)) and np.all(np.isfinite(w_out))):
        status = "fallback_failed"
    t_p23 = time.perf_counter() - t2

    return w_out, rho_out, {
        "cutoff_mode": cutoff_mode,
        "status": status,
        "init_exceeded_tau": bool(init_exceeded_tau),
        "n0_used": int(n0_used),
        "phase1_steps": int(max(0, min(n0_used, L) - 1)),
        "phase2_used": bool(p2_used),
        "phase2_size": int(p2_size),
        "phase3_size": int(p3_size),
        "cond2_M": float(cond2),
        "phase2_cond_est": float(cond_est),
        "phase2_fallback": fallback_mode,
        "certified_p1_err": float(cert_err),
        "t_cutoff_sec": float(t_cut),
        "t_phase1_sec": float(t_p1),
        "t_phase23_sec": float(t_p23),
        "t_total_sec": float(time.perf_counter() - t0),
    }


def idct_type1(y: np.ndarray) -> np.ndarray:
    """Fast Type-I inverse discrete cosine transform matching Dominguez idctI.m."""
    y_arr = np.asarray(y)
    m = y_arr.shape[0]
    if m < 2:
        raise ValueError("Requires at least 2 nodes")
    ext = np.concatenate([y_arr, y_arr[-2:0:-1]], axis=0)
    z_fft = np.fft.fft(ext, axis=0) / (m - 1.0)
    if np.isrealobj(y_arr):
        z_fft = np.real(z_fft)
    return z_fft[:m]


def fcc_quadrature(
    f_or_vals: Union[Callable[[np.ndarray], np.ndarray], np.ndarray],
    z: complex,
    L: int = 64,
    b: float = 2.0,
    method: str = "dominguez",
    **weight_kwargs,
) -> Tuple[complex, Dict[str, Union[int, float, bool, str]]]:
    """Full Filon-Clenshaw-Curtis rule on [0, b] faithful to CleCurExpRule.m."""
    if callable(f_or_vals):
        nodes = 0.5 * b * (1.0 + np.cos(np.arange(L + 1, dtype=float) * math.pi / L))
        fval = np.asarray(f_or_vals(nodes), dtype=complex)
    else:
        fval = np.asarray(f_or_vals, dtype=complex).reshape(-1)
        L = len(fval) - 1
    z_scaled = complex(z) * (0.5 * b)
    if abs(z_scaled) < 1.0:
        t0 = time.perf_counter()
        w = np.zeros(L + 1, dtype=complex)
        w[0] = 2.0
        evens = np.arange(2, L + 1, 2, dtype=float)
        w[2::2] = 2.0 / (1.0 - evens * evens)
        xi = np.cos(np.arange(L + 1, dtype=float) * math.pi / L)
        nodal_w = idct_type1(w)
        nodal_w[0] *= 0.5
        nodal_w[-1] *= 0.5
        val = complex(np.dot(nodal_w, fval * np.exp(z_scaled * (xi + 1.0))) * (0.5 * b))
        return val, {"method": "classical_cc", "n0_used": 0, "phase2_used": False, "t_total_sec": time.perf_counter() - t0}

    if method == "dominguez":
        w, _, info = compute_weights_dominguez(L, z_scaled, **weight_kwargs)
    elif method == "angle_hybrid":
        w, _, info = compute_weights_angle_hybrid(L, z_scaled, **weight_kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")
    nodal_w = idct_type1(w)
    nodal_w[0] *= 0.5
    nodal_w[-1] *= 0.5
    return complex(np.dot(nodal_w, fval) * (0.5 * b)), info
