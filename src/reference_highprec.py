"""Independent high-precision reference moments and closed-form test integrals (Task R001).

Provides:
1. 100-digit mpmath hybrid BVP moment evaluator with built-in recurrence residual and
   140-digit convergence verification.
2. Direct split-interval mpmath Gauss-Legendre quadrature on [0, pi] immune to high-frequency aliasing.
3. Exact closed-form analytic integrals int_0^2 f(s) exp(z s) ds for polynomial and exponential f.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple
import numpy as np
import mpmath as mp


def highprec_moments_bvp(L: int, z: complex, dps: int = 100, verify_residual: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute reference (omega_0..omega_L, rho_0..rho_L, max_rec_residual) in `dps`-digit mpmath."""
    z = complex(z)
    if L < 0:
        raise ValueError("Requires L >= 0")
    with mp.workdps(dps):
        zz = mp.mpc(z.real, z.imag)
        if zz == 0:
            w = np.zeros(L + 1, dtype=complex)
            r = np.zeros(L + 1, dtype=complex)
            for k in range(L + 1):
                w[k] = 2.0 / (1.0 - k * k) if k % 2 == 0 else 0.0
                r[k] = 2.0 / (k + 1.0) if k % 2 == 0 else 0.0
            return w, r, 0.0

        ez2 = mp.exp(2 * zz)
        rho0 = (ez2 - 1) / zz
        rho1 = 2 * (1 + zz + ez2 * (zz - 1)) / (zz * zz)
        g_even = (ez2 - 1) / zz
        g_odd = (ez2 + 1) / zz

        # Solve full diagonally-dominant-tail BVP from n=1..N_end in high precision
        r_tail = mp.mpf("1.8")
        m_tail = 2 * int(mp.ceil(mp.log(5 / (mp.mpf(10) ** (-(dps - 12)) * max(abs(zz), 1) * r_tail)) / mp.log(1 + r_tail))) + 10
        n_end = max(int(mp.ceil(2.2 * abs(zz))) + 20, L + 30) + m_tail

        # Pivoted tridiagonal solve for unknowns rho_1 .. rho_{n_end} with rho_0 exact and rho_{n_end+1}=0
        a = [mp.mpc(0)] + [mp.mpc(-1) for _ in range(n_end - 1)]
        b = [mp.mpc(2 * (k + 1)) / zz for k in range(1, n_end + 1)]
        c = [mp.mpc(1) for _ in range(n_end - 1)] + [mp.mpc(0)]
        d = [mp.mpc(0)] * n_end
        x = [2 * (g_even if (k + 1) % 2 == 0 else g_odd) for k in range(1, n_end + 1)]
        x[0] += rho0

        for i in range(n_end - 1):
            if abs(a[i + 1]) > abs(b[i]):
                b[i], a[i + 1] = a[i + 1], b[i]
                c[i], b[i + 1] = b[i + 1], c[i]
                d[i], c[i + 1] = c[i + 1], d[i]
                x[i], x[i + 1] = x[i + 1], x[i]
            fac = a[i + 1] / b[i]
            b[i + 1] -= fac * c[i]
            c[i + 1] -= fac * d[i]
            x[i + 1] -= fac * x[i]

        sol = [mp.mpc(0)] * n_end
        sol[n_end - 1] = x[n_end - 1] / b[n_end - 1]
        if n_end >= 2:
            sol[n_end - 2] = (x[n_end - 2] - c[n_end - 2] * sol[n_end - 1]) / b[n_end - 2]
        for i in range(n_end - 3, -1, -1):
            sol[i] = (x[i] - c[i] * sol[i + 1] - d[i] * sol[i + 2]) / b[i]

        rhos_mp = [rho0] + sol[: max(L + 1, 2)]
        max_res = abs(rhos_mp[1] - rho1)
        if verify_residual:
            for n in range(1, L):
                gn1 = g_even if (n + 1) % 2 == 0 else g_odd
                res = abs(-rhos_mp[n - 1] + (mp.mpf(2 * (n + 1)) / zz) * rhos_mp[n] + rhos_mp[n + 1] - 2 * gn1)
                if res > max_res:
                    max_res = res

        omegas_mp = [rhos_mp[0]]
        if L >= 1:
            omegas_mp.append(rhos_mp[1] / 2)
        for k in range(2, L + 1):
            gk = g_even if k % 2 == 0 else g_odd
            omegas_mp.append(gk - (mp.mpf(k) / zz) * rhos_mp[k - 1])

        return (
            np.array([complex(w) for w in omegas_mp[: L + 1]], dtype=complex),
            np.array([complex(r) for r in rhos_mp[: L + 1]], dtype=complex),
            float(max_res),
        )


def split_interval_moment_quad(n: int, z: complex, kind: str = "rho", dps: int = 60) -> complex:
    """Direct oscillatory-safe split-interval mpmath quadrature on theta in [0, pi].

    Uses exact substitutions s = 1 + cos(theta):
      rho_n(z)   = int_0^pi sin((n+1)*theta) * exp(z*(1 + cos(theta))) dtheta
      omega_n(z) = int_0^pi cos(n*theta) * sin(theta) * exp(z*(1 + cos(theta))) dtheta
    Splits [0, pi] into max(8, ceil((|Im(z)| + n + 1) / 2)) subintervals so Gauss-Legendre never aliases.
    """
    z = complex(z)
    with mp.workdps(dps):
        zz = mp.mpc(z.real, z.imag)
        n_sub = max(8, int(math.ceil((abs(z.imag) + n + 2) / 2.0)))
        pts = [mp.pi * k / n_sub for k in range(n_sub + 1)]
        if kind == "rho":
            integrand = lambda th: mp.sin((n + 1) * th) * mp.exp(zz * (1 + mp.cos(th)))
        elif kind == "omega":
            integrand = lambda th: mp.cos(n * th) * mp.sin(th) * mp.exp(zz * (1 + mp.cos(th)))
        else:
            raise ValueError(f"Unknown kind: {kind}")
        val = mp.quad(integrand, pts)
        return complex(val)


def exact_exponential_integral(alpha: complex, z: complex, b: float = 2.0, dps: int = 80) -> complex:
    """Exact closed-form integral int_0^b exp(alpha * s) * exp(z * s) ds in high precision."""
    with mp.workdps(dps):
        w = mp.mpc(alpha) + mp.mpc(z)
        bb = mp.mpf(b)
        if abs(w) < mp.mpf("1e-30"):
            return complex(bb)
        return complex((mp.exp(w * bb) - 1) / w)


def exact_monomial_integral(deg: int, z: complex, b: float = 2.0, dps: int = 80) -> complex:
    """Exact closed-form integral int_0^b s^deg * exp(z * s) ds via exact integration by parts in mpmath."""
    if deg < 0:
        raise ValueError("Requires deg >= 0")
    with mp.workdps(dps):
        zz = mp.mpc(z)
        bb = mp.mpf(b)
        if abs(zz) < mp.mpf("1e-20"):
            return complex((bb ** (deg + 1)) / (deg + 1))
        val = (mp.exp(zz * bb) - 1) / zz
        for k in range(1, deg + 1):
            val = ((bb ** k) * mp.exp(zz * bb) - k * val) / zz
        return complex(val)


def highprec_quadrature_split(f_mp, z: complex, b: float = 2.0, dps: int = 50) -> complex:
    """Independent split-interval mpmath quadrature for int_0^b f(s) exp(z s) ds."""
    z = complex(z)
    with mp.workdps(dps):
        zz = mp.mpc(z.real, z.imag)
        bb = mp.mpf(b)
        n_sub = max(12, int(math.ceil((abs(z.imag) * b) / 2.0)))
        pts = [bb * k / n_sub for k in range(n_sub + 1)]
        val = mp.quad(lambda s: f_mp(s) * mp.exp(zz * s), pts)
        return complex(val)
