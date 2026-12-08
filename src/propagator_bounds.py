"""Rigorous commuting H_j-metric propagator bounds, sharpness lower bounds,
nonhomogeneous variation-of-constants error budgets, and tolerance-driven cutoffs
for the complex Filon-Clenshaw-Curtis moment recurrence (Task R001).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

IEEE754_UNIT_ROUNDOFF: float = 2.0 ** -53  # ~1.1102230246251565e-16

# Fixed unitary diagonalizer Q of all H_j = I_2 + b_j * sigma_y:
# Q^* H_j Q = diag(1 + b_j, 1 - b_j)
UNITARY_Q: np.ndarray = (1.0 / math.sqrt(2.0)) * np.array(
    [[1.0, 1.0], [1.0j, -1.0j]], dtype=complex
)


def decomposed_parameters(z: complex, j: int) -> Tuple[float, float, float, float, float]:
    """Return (R, sigma, eta, a_j, b_j) for z = -sigma + i*eta with Re(z) <= 0, z != 0, j >= 1."""
    z = complex(z)
    if z == 0 or z.real > 0 or j < 1:
        raise ValueError(f"Requires Re(z) <= 0, z != 0, j >= 1; got z={z}, j={j}")
    r = abs(z)
    sigma = -z.real
    eta = z.imag
    aj = (sigma / r) * (j / r)
    bj = (eta / r) * (j / r)
    return r, sigma, eta, aj, bj


def step_matrices(z: complex, j: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (A_j, U_cal_j, S_j, H_j) at shifted index j = n + 1 >= 1."""
    _, _, _, aj, bj = decomposed_parameters(z, j)
    A = np.array([[2.0 * (aj + 1.0j * bj), 1.0], [1.0, 0.0]], dtype=complex)
    U_cal = np.array([[2.0j * bj, 1.0], [1.0, 0.0]], dtype=complex)
    S = np.array([[1.0, 0.0], [2.0 * aj, 1.0]], dtype=complex)
    H = np.array([[1.0, -1.0j * bj], [1.0j * bj, 1.0]], dtype=complex)
    return A, U_cal, S, H


def step_shear_log_norm(z: complex, j: int) -> float:
    """Exact log(||A_j||_{H_j}) = log(||S_j||_{H_j}) = asinh(a_j / sqrt(1 - b_j^2)) for |b_j| < 1."""
    _, _, _, aj, bj = decomposed_parameters(z, j)
    if abs(bj) >= 1.0:
        return math.inf
    return math.asinh(aj / math.sqrt((1.0 - bj) * (1.0 + bj)))


def ordered_product(z: complex, m: int, n: int) -> np.ndarray:
    """Compute P_{n,m} = A_n A_{n-1} ... A_m for m <= n, or I_2 when m > n."""
    if m < 1:
        raise ValueError(f"Requires m >= 1; got m={m}")
    P = np.eye(2, dtype=complex)
    for j in range(m, n + 1):
        A, _, _, _ = step_matrices(z, j)
        P = A @ P
    return P


def log_matrix_bound(z: complex, m: int, n: int) -> float:
    """Rigorous upper bound on log(||A_n ... A_m||_2) for 1 <= m <= n (0.0 for empty product m > n)."""
    if m < 1:
        raise ValueError(f"Requires m >= 1; got m={m}")
    if m > n:
        return 0.0
    _, _, _, _, bn = decomposed_parameters(z, n)
    if abs(bn) >= 1.0:
        return math.inf
    total = 0.0
    for j in range(m, n + 1):
        total += step_shear_log_norm(z, j)
    return math.atanh(abs(bn)) + total


def log_greens_bound(z: complex, m: int, n: int, sharp_initial: bool = False) -> float:
    """Tightened upper bound on log(|(A_n ... A_m)_{1,1}|) for 1 <= m <= n, |b_n| < 1.

    Uses ||e_1||_{H_m} = 1 and ||H_n^{-1/2} e_1||_2 = (1 - b_n^2)^{-1/2}, yielding prefactor
    ((1 - |b_n|)(1 + |b_m|))^{-1/2} strictly smaller than sqrt((1 + |b_n|)/(1 - |b_n|)) for b != 0.
    If sharp_initial=True, also uses exact ||A_m e_1||_{H_m} = sqrt(1 + 4 a_m^2) <= exp(psi_m).
    """
    if m < 1:
        raise ValueError(f"Requires m >= 1; got m={m}")
    if m > n:
        return 0.0
    _, _, _, am, bm = decomposed_parameters(z, m)
    _, _, _, _, bn = decomposed_parameters(z, n)
    if abs(bn) >= 1.0:
        return math.inf
    pref = -0.5 * math.log((1.0 - abs(bn)) * (1.0 + abs(bm)))
    if sharp_initial:
        init = 0.5 * math.log1p(4.0 * am * am)
        rest = sum(step_shear_log_norm(z, j) for j in range(m + 1, n + 1))
        return pref + init + rest
    return pref + sum(step_shear_log_norm(z, j) for j in range(m, n + 1))


def log_lower_bound_real(z: complex, m: int, n: int) -> float:
    """Exact non-asymptotic Perron cone-trapping lower bound on log(||A_n ... A_m||_2) when Im(z) == 0."""
    z = complex(z)
    if z.imag != 0.0:
        raise ValueError("log_lower_bound_real applies only to real z < 0 (eta = 0).")
    if m < 1:
        raise ValueError(f"Requires m >= 1; got m={m}")
    if m > n:
        return 0.0
    psi_m = step_shear_log_norm(z, m)
    psi_n = step_shear_log_norm(z, n)
    s_sum = sum(step_shear_log_norm(z, j) for j in range(m, n + 1))
    pref = 0.5 * math.log((1.0 + math.exp(-2.0 * psi_n)) / (1.0 + math.exp(-2.0 * psi_m)))
    return pref + s_sum


def log_wkb_adiabatic_estimate(z: complex, m: int, n: int) -> float:
    """Asymptotic WKB / spectral-radius estimate of log(||A_n ... A_m||_2) for |b_n| < 1:
    sum_{j=m}^n Re(asinh(a_j + i b_j)) + (1/4) log(((1+|b_n|)(1+|b_m|))/((1-|b_n|)(1-|b_m|))).
    """
    if m > n:
        return 0.0
    _, _, _, _, bm = decomposed_parameters(z, m)
    _, _, _, _, bn = decomposed_parameters(z, n)
    if abs(bn) >= 1.0:
        return math.inf
    exp_sum = 0.0
    for j in range(m, n + 1):
        _, _, _, aj, bj = decomposed_parameters(z, j)
        w = aj + 1.0j * bj
        # Principal branch asinh(w) = log(w + sqrt(1 + w^2))
        lam_plus = w + np.sqrt(1.0 + w * w)
        exp_sum += math.log(abs(lam_plus))
    adiabatic = 0.5 * (math.atanh(abs(bn)) + math.atanh(abs(bm)))
    return adiabatic + exp_sum


def nonhomog_incremental_bound(z: complex, N: int, eps_bounds: Sequence[float]) -> float:
    """Exact O(1)-per-step incremental upper bound E_N^(rho) >= |tilde_rho_N(z) - rho_N(z)|
    for nonhomogeneous perturbations |eps_k| <= eps_bounds[k] (0 <= k <= N), assuming |b_N| < 1.
    """
    if N < 0:
        raise ValueError("Requires N >= 0")
    if len(eps_bounds) < N + 1:
        raise ValueError(f"eps_bounds length {len(eps_bounds)} < N+1 ({N+1})")
    if N == 0:
        return float(eps_bounds[0])
    if N == 1:
        return float(eps_bounds[1])
    _, _, _, _, bN = decomposed_parameters(z, N)
    if abs(bN) >= 1.0:
        return math.inf

    beta_hat = math.hypot(float(eps_bounds[1]), float(eps_bounds[0]))
    for j in range(2, N):
        psi_j = step_shear_log_norm(z, j)
        _, _, _, _, bjp1 = decomposed_parameters(z, j + 1)
        beta_hat = math.exp(psi_j) * beta_hat + float(eps_bounds[j]) / math.sqrt(1.0 + abs(bjp1))

    psi_N = step_shear_log_norm(z, N)
    return (math.exp(psi_N) / math.sqrt(1.0 - abs(bN))) * beta_hat + float(eps_bounds[N])


def nonhomog_voc_bound(z: complex, N: int, eps_bounds: Sequence[float]) -> float:
    """Closed-form variation-of-constants sum (algebraically identical to nonhomog_incremental_bound)."""
    if N < 0:
        raise ValueError("Requires N >= 0")
    if N <= 1:
        return float(eps_bounds[N])
    _, _, _, _, bN = decomposed_parameters(z, N)
    if abs(bN) >= 1.0:
        return math.inf

    psis = [0.0] * (N + 1)
    bs = [0.0] * (N + 1)
    for j in range(2, N + 1):
        _, _, _, _, bj = decomposed_parameters(z, j)
        bs[j] = bj
        psis[j] = step_shear_log_norm(z, j)

    suffix_psi = [0.0] * (N + 2)
    for j in range(N, 1, -1):
        suffix_psi[j] = suffix_psi[j + 1] + psis[j]

    acc = math.hypot(float(eps_bounds[1]), float(eps_bounds[0])) * math.exp(suffix_psi[2])
    for k in range(2, N):
        acc += (float(eps_bounds[k]) / math.sqrt(1.0 + abs(bs[k + 1]))) * math.exp(suffix_psi[k + 1])
    return acc / math.sqrt(1.0 - abs(bN)) + float(eps_bounds[N])


def prop41_comparable_bound(z: complex, N: int, eps: float = 1.0) -> float:
    """Closed-form integral upper bound on |tilde_rho_N(z) - rho_N(z)| under |eps_k| <= eps,
    directly comparable to Dominguez (2026) Proposition 4.1.
    """
    if N <= 1:
        return float(eps)
    r, sigma, _, aN, bN = decomposed_parameters(z, N)
    if abs(bN) >= 1.0:
        return math.inf
    integral_part = (sigma * (N * N)) / (r * r * (1.0 + math.sqrt((1.0 - bN) * (1.0 + bN))))
    last_term = math.asinh(aN / math.sqrt((1.0 - bN) * (1.0 + bN)))
    exponent = integral_part + last_term
    if exponent > 700.0:
        return math.inf
    pref = (N + math.sqrt(2.0) - 1.0) / math.sqrt(1.0 - abs(bN))
    return pref * math.exp(exponent) * float(eps)


def dominguez_prop41_bound(z: complex, N: int, eps: float = 1.0) -> float:
    """Dominguez (2026) Proposition 4.1 angle-blind bound: exp((N+1)^2 / |z|) * (ceil(N/2) + 1) * eps."""
    r = abs(complex(z))
    if N + 1 >= r:
        return math.inf
    exponent = ((N + 1) ** 2) / r
    if exponent > 700.0:
        return math.inf
    return math.exp(exponent) * (math.ceil(N / 2.0) + 1.0) * float(eps)


# Standard complex IEEE-754 binary64 arithmetic model constants (Higham 2002, Sec. 3.6):
# |fl(x +- y) - (x +- y)| <= u |x +- y|,  |fl(xy) - xy| <= C_MUL * u |xy|,
# |fl(x / y) - x / y| <= C_DIV * u |x / y|, |fl(exp(2z)) - exp(2z)| <= C_EXP * u |exp(2z)|.
IEEE754_C_MUL = 3.0
IEEE754_C_DIV = 7.0
IEEE754_C_EXP = 3.0


def moment_uniform_upper_bound(z: complex) -> float:
    """Rigorous uniform bound |rho_n(z)| <= min(2, pi^(3/2)/(2*sqrt(2*sigma))) for all n >= 0, Re(z) <= 0.

    Proof via s = 1 + cos(theta): int_0^pi |sin((n+1)theta)| dtheta = 2, and
    1 + cos(theta) = 2 sin^2((pi - theta)/2) >= (2/pi^2)(pi - theta)^2 gives the Gaussian integral bound.
    """
    sigma = -complex(z).real
    if sigma <= 0.0:
        return 2.0
    return min(2.0, (math.pi ** 1.5) / (2.0 * math.sqrt(2.0 * sigma)))


def local_fp_step_bound(
    z: complex, j: int, rho_jm2_mag: float, rho_jm1_mag: float, u: float = IEEE754_UNIT_ROUNDOFF
) -> float:
    """First-order complex IEEE-754 local rounding bound bar_eps_j at recurrence step j >= 2."""
    r = abs(complex(z))
    sigma = -complex(z).real
    e2s = math.exp(-2.0 * sigma) if sigma < 350.0 else 0.0
    c_mul_step = IEEE754_C_DIV + IEEE754_C_MUL + 2.0       # 12.0
    c_gam_step = 2.0 * (IEEE754_C_EXP + IEEE754_C_DIV + 2.0)  # 24.0
    return u * (2.0 * rho_jm2_mag + c_mul_step * (2.0 * j / r) * rho_jm1_mag + c_gam_step * (1.0 + e2s) / r)


def init_fp_bounds(
    z: complex,
    rho0_mag: Optional[float] = None,
    rho1_mag: Optional[float] = None,
    taylor_tol: float = 0.05,
    u: float = IEEE754_UNIT_ROUNDOFF,
) -> Tuple[float, float]:
    """First-order complex IEEE-754 initialization error bounds (bar_eps_0, bar_eps_1)."""
    z = complex(z)
    r = abs(z)
    sigma = -z.real
    e2s = math.exp(-2.0 * sigma) if sigma < 350.0 else 0.0
    m0 = moment_uniform_upper_bound(z) if rho0_mag is None else float(rho0_mag)
    m1 = moment_uniform_upper_bound(z) if rho1_mag is None else float(rho1_mag)
    if r < taylor_tol:
        return u * (4.0 * m0 + 4.0), u * (4.0 * m1 + 4.0)
    eps0 = u * (IEEE754_C_DIV * m0 + (IEEE754_C_EXP + 1.0) * (1.0 + e2s) / r)
    eps1 = u * (
        (IEEE754_C_MUL + IEEE754_C_DIV) * m1
        + 2.0 * (IEEE754_C_EXP + IEEE754_C_MUL + 3.0) * (1.0 + r) * (1.0 + e2s) / (r * r)
    )
    return eps0, eps1


def ieee754_apriori_eps_bounds(z: complex, N: int, u: float = IEEE754_UNIT_ROUNDOFF) -> np.ndarray:
    """Inductive a priori IEEE-754 binary64 local rounding bounds |eps_j| <= bar_eps_j for j=0..N.

    Account for accumulated error via |tilde_rho_k| <= M_rho(z) + E_k^(rho) rather than substituting M_rho directly.
    """
    m_rho = moment_uniform_upper_bound(z)
    eps0, eps1 = init_fp_bounds(z, rho0_mag=m_rho, rho1_mag=m_rho, u=u)
    eps = np.zeros(N + 1, dtype=float)
    eps[0] = eps0
    if N >= 1:
        eps[1] = eps1
    if N < 2:
        return eps

    er_prev2 = eps0
    er_prev1 = eps1
    beta_hat = math.hypot(eps1, eps0)
    for j in range(2, N + 1):
        _, _, _, aj, bj = decomposed_parameters(z, j)
        eps[j] = local_fp_step_bound(z, j, m_rho + er_prev2, m_rho + er_prev1, u=u)
        if abs(bj) >= 1.0:
            er_j = math.inf
        else:
            psi_j = math.asinh(aj / math.sqrt((1.0 - bj) * (1.0 + bj)))
            ep = math.exp(psi_j)
            er_j = (ep / math.sqrt(1.0 - abs(bj))) * beta_hat + eps[j]
            if j < N:
                _, _, _, _, bjp1 = decomposed_parameters(z, j + 1)
                if abs(bjp1) < 1.0:
                    beta_hat = ep * beta_hat + eps[j] / math.sqrt(1.0 + abs(bjp1))
                else:
                    beta_hat = math.inf
        er_prev2, er_prev1 = er_prev1, er_j
    return eps


def omega_error_from_rho_bound(
    z: complex, k: int, rho_km1_err_bound: float, rho_km1_mag: Optional[float] = None, u: float = IEEE754_UNIT_ROUNDOFF
) -> float:
    """Convert error bound on tilde_rho_{k-1} into error bound on tilde_omega_k (k >= 2) via eq. (4.2).

    If rho_km1_mag is None (a priori mode), bounds |tilde_rho_{k-1}| <= M_rho(z) + rho_km1_err_bound.
    """
    if k < 2:
        raise ValueError("Requires k >= 2")
    r = abs(complex(z))
    sigma = -complex(z).real
    e2s = math.exp(-2.0 * sigma) if sigma < 350.0 else 0.0
    m_mag = (moment_uniform_upper_bound(z) + float(rho_km1_err_bound)) if rho_km1_mag is None else float(rho_km1_mag)
    c_w_mul = IEEE754_C_DIV + IEEE754_C_MUL + 1.0          # 11.0
    c_w_gam = IEEE754_C_EXP + IEEE754_C_DIV + 2.0          # 12.0
    local_w_err = u * (c_w_gam * (1.0 + e2s) / r + c_w_mul * (k / r) * m_mag)
    return (k / r) * float(rho_km1_err_bound) + local_w_err


def analytic_cutoff_continuous(z: complex, lambda_exp: float = 2.5, c_max: float = 0.98) -> float:
    """Continuous real-valued analytic threshold n_*^ana(z; lambda_exp, c_max) solving
    int_0^n (t*sigma/R^2) / sqrt(1 - (t*eta/R^2)^2) dt = lambda_exp subject to |b_n| <= c_max.
    """
    z = complex(z)
    if z == 0 or z.real > 0:
        raise ValueError(f"Requires Re(z) <= 0, z != 0; got z={z}")
    if not (0.0 < c_max < 1.0) or lambda_exp <= 0.0:
        raise ValueError("Requires lambda_exp > 0 and 0 < c_max < 1")

    r = abs(z)
    sigma = -z.real
    abs_eta = abs(z.imag)

    tp_cap = c_max * (r * r) / abs_eta if abs_eta > 0.0 else math.inf
    if sigma == 0.0:
        return tp_cap
    if abs_eta == 0.0:
        return math.sqrt(2.0 * lambda_exp * r)

    mu = (lambda_exp * abs_eta * abs_eta) / (sigma * r * r)
    if mu >= 1.0:
        return tp_cap
    n_exp = r * math.sqrt((2.0 * lambda_exp / sigma) * (1.0 - 0.5 * mu))
    return min(n_exp, tp_cap)


def analytic_cutoff(z: complex, lambda_exp: float = 2.5, c_max: float = 0.98) -> int:
    """Integer Phase 1 cutoff n_0^ana(z) = max(1, floor(n_*^ana(z; lambda_exp, c_max)))."""
    n_cont = analytic_cutoff_continuous(z, lambda_exp=lambda_exp, c_max=c_max)
    return max(1, int(math.floor(n_cont)))


def certified_cutoff(
    z: complex,
    tau: float = 1e-12,
    gamma_cap: float = 10.0,
    mode: str = "hybrid_budget",
    limit: Optional[int] = None,
    u: float = IEEE754_UNIT_ROUNDOFF,
) -> Dict[str, float]:
    """O(1)-per-step certified forward-recurrence cutoff n_0(z, tau).

    Modes:
    - 'apriori_fp': stops right before max(E_j^(rho), E_j^(omega)) > tau under a priori IEEE-754 local bounds.
    - 'amplification': stops right before mean nonhomogeneous amplification Phi_j(z)/(j+1) > gamma_cap.
    - 'hybrid_budget' (default): stops right before max(E_j^(rho), E_j^(omega)) > max(tau, gamma_cap*(j+1)*bar_eps_j),
      guaranteeing certified absolute error <= tau for moderate j while preventing pure O(j*u) unamplified linear
      drift from triggering premature Phase 2 when R is very large and sigma -> 0+.
    """
    z = complex(z)
    if z == 0 or z.real > 0:
        raise ValueError(f"Requires Re(z) <= 0, z != 0; got z={z}")
    r = abs(z)
    sigma = -z.real
    abs_eta = abs(z.imag)

    max_tp = int(math.floor(0.999999 * (r * r) / abs_eta)) if abs_eta > 0.0 else int(max(50, 20 * math.sqrt(r) + 20))
    if limit is not None:
        max_j = min(limit, max_tp)
    else:
        max_j = max_tp

    if max_j < 2:
        return {"n0": 1, "err_rho_bound": 0.0, "err_omega_bound": 0.0, "amp_ratio": 1.0}

    m_rho = moment_uniform_upper_bound(z)
    eps0, eps1 = init_fp_bounds(z, rho0_mag=m_rho, rho1_mag=m_rho, u=u)

    beta_fp = math.hypot(eps1, eps0)
    phi_hat = math.sqrt(2.0)

    last_j = 1
    er_prev2 = eps0
    last_er = eps1
    last_ew = 0.5 * eps1
    last_amp = 1.0

    for j in range(2, max_j + 1):
        _, _, _, aj, bj = decomposed_parameters(z, j)
        if abs(bj) >= 1.0:
            break
        psi_j = math.asinh(aj / math.sqrt((1.0 - bj) * (1.0 + bj)))
        ep = math.exp(psi_j)
        # Inductive a priori bound: |tilde_rho_k| <= M_rho(z) + E_k^(rho)
        eps_j = local_fp_step_bound(z, j, m_rho + er_prev2, m_rho + last_er, u=u)

        er_j = (ep / math.sqrt(1.0 - abs(bj))) * beta_fp + eps_j
        ew_j = omega_error_from_rho_bound(z, j, last_er, rho_km1_mag=None, u=u)
        phi_j = (ep / math.sqrt(1.0 - abs(bj))) * phi_hat + 1.0
        amp_j = phi_j / (j + 1.0)

        if mode == "apriori_fp":
            ok = max(er_j, ew_j) <= tau
        elif mode == "amplification":
            ok = amp_j <= gamma_cap
        elif mode == "hybrid_budget":
            eff_tau = max(tau, gamma_cap * (j + 1.0) * eps_j)
            ok = (max(er_j, ew_j) <= eff_tau) and (amp_j <= max(gamma_cap * 5.0, tau / max(eps_j, 1e-300)))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if not ok:
            break

        last_j = j
        er_prev2 = last_er
        last_er = er_j
        last_ew = ew_j
        last_amp = amp_j

        # Prepare j -> j+1
        _, _, _, _, bjp1 = decomposed_parameters(z, j + 1)
        if abs(bjp1) >= 1.0:
            break
        inv_sqrt = 1.0 / math.sqrt(1.0 + abs(bjp1))
        beta_fp = ep * beta_fp + eps_j * inv_sqrt
        phi_hat = ep * phi_hat + inv_sqrt

    return {
        "n0": int(last_j),
        "err_rho_bound": float(last_er),
        "err_omega_bound": float(last_ew),
        "amp_ratio": float(last_amp),
    }
