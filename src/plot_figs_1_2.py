"""Generate publication-quality Figures 1 and 2 (vector PDF + 300 DPI PNG)."""
from __future__ import annotations
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from src.propagator_bounds import analytic_cutoff, certified_cutoff
from src.fcc_weights import dominguez_baseline_cutoff

FIGDIR = Path("paper/figures")
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#555555"


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Cutoff n0(z) vs sigma/R for R=10^2, 10^3, 10^4
    ratios = np.concatenate(([0.0], np.logspace(-6, 0, 120)))
    x_plot = np.where(ratios == 0.0, 3e-7, ratios)
    colors = {100.0: C_SKY, 1000.0: C_BLUE, 10000.0: C_ORANGE}
    for R in (100.0, 1000.0, 10000.0):
        ana_vals, dom_vals = [], []
        for sr in ratios:
            s = R * sr
            eta = math.sqrt(max(0.0, (R - s) * (R + s)))
            z = complex(-s, eta)
            ana_vals.append(analytic_cutoff(z, lambda_exp=2.5, c_max=0.98))
            dom_vals.append(dominguez_baseline_cutoff(z, variant="code"))
        ana_arr = np.array(ana_vals, dtype=float)
        dom_arr = np.array(dom_vals, dtype=float)
        col = colors[R]
        ax1.plot(x_plot[1:], ana_arr[1:], color=col, lw=2.0, label=rf"$n_0^{{\mathrm{{ana}}}}$ ($R=10^{int(math.log10(R))}$)")
        ax1.plot(x_plot[1:], dom_arr[1:], color=col, lw=1.2, ls="--", alpha=0.85)
        ax1.scatter([x_plot[0]], [ana_arr[0]], color=col, s=26, zorder=5)
        ax1.scatter([x_plot[0]], [dom_arr[0]], color=col, marker="s", facecolors="none", s=34, lw=1.2, zorder=5)
        if R == 10000.0:
            ax1.fill_between(x_plot[1:], dom_arr[1:], ana_arr[1:], where=(ana_arr[1:] > dom_arr[1:]),
                             color=col, alpha=0.14, label=r"Phase 2/3 avoided ($R=10^4$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(2e-7, 1.3)
    ax1.set_ylim(10, 1.6e4)
    ax1.set_xticks([3e-7, 1e-5, 1e-3, 1e-1, 1.0])
    ax1.set_xticklabels([r"$0$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$", r"$1$"])
    ax1.axvline(6.5e-7, color="#bbbbbb", ls=":", lw=0.9)
    ax1.set_xlabel(r"Decay-to-magnitude ratio $\sigma / R$")
    ax1.set_ylabel(r"Forward recurrence cutoff $n_0(z)$")
    ax1.set_title(r"(a) Continuous transition vs. $n_0^{\mathrm{code}}$", pad=7)
    ax1.grid(True, which="major", ls=":", alpha=0.35)
    ax1.annotate(r"Dashed: $n_0^{\mathrm{code}} = 2\lceil\sqrt{R}\rceil+2$" + "\n" + r"(jumps to $R+1$ only at $\sigma=0$)",
                 xy=(3e-4, 210), xytext=(8e-4, 15.5),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8),
                 fontsize=7.3, color="#333333")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, ncol=1, fontsize=7.3)

    # Panel (b): Smooth normalized forward reach n0_ana(z)/R vs angle theta and R
    thetas = np.linspace(0.0, 0.5 * math.pi, 200)
    logRs = np.linspace(1.0, 5.0, 160)
    TH, LR = np.meshgrid(thetas, logRs)
    frac = np.zeros_like(TH)
    lam, c_max = 2.5, 0.98
    for i in range(LR.shape[0]):
        R = 10.0 ** LR[i, 0]
        for j in range(TH.shape[1]):
            th = TH[0, j]
            c, s = math.cos(th), math.sin(th)
            tp = c_max / s if s > 1e-12 else 1e9
            if c <= 1e-12 or (lam * s * s) / (R * c) >= 1.0:
                val = tp
            else:
                val = min(tp, math.sqrt((2.0 * lam / (R * c)) * (1.0 - (lam * s * s) / (2.0 * R * c))))
            frac[i, j] = min(1.0, val)
    pcm = ax2.pcolormesh(np.degrees(TH), LR, frac, shading="auto", cmap="viridis", norm=Normalize(0.0, 1.0))
    cs = ax2.contour(np.degrees(TH), LR, frac, levels=[0.05, 0.2, 0.5, 0.8], colors="white", linewidths=0.9, alpha=0.92)
    ax2.clabel(cs, fmt="%.2f", fontsize=7.6, inline=True, inline_spacing=4, manual=[(25, 3.32), (25, 2.12), (25, 1.32), (66, 1.15)])
    ax2.set_xlabel(r"Parameter angle $\theta = \arctan(|\eta|/\sigma)$ (deg)")
    ax2.set_ylabel(r"$\log_{10} R$")
    ax2.set_title(r"(b) Normalized forward reach $n_*^{\mathrm{ana}}(z)/R$", pad=7)
    cbar = fig.colorbar(pcm, ax=ax2, pad=0.03)
    cbar.set_label(r"$n_*^{\mathrm{ana}}(z)/R$", fontsize=8.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGDIR / "fig1_stability_phase_diagram.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / "fig1_stability_phase_diagram.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Figure 1")


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Panel (a): Propagator 2-norm vs n at R=1000
    rows = list(csv.DictReader(Path("results/r002_propagator_curves.csv").open(encoding="utf-8")))
    palette = {0.0: C_BLUE, 1e-3: C_SKY, 1e-2: C_GREEN, 0.1: C_PURPLE, 1.0: C_ORANGE}
    labels = {0.0: r"$\sigma/R=0$", 1e-3: r"$10^{-3}$", 1e-2: r"$10^{-2}$", 0.1: r"$0.1$", 1.0: r"$1$"}
    for sr in (0.0, 1e-3, 1e-2, 0.1, 1.0):
        sub = [r for r in rows if abs(float(r["sigma_over_R"]) - sr) < 1e-12]
        ns = np.array([int(r["n"]) for r in sub])
        act = np.array([float(r["actual"]) for r in sub])
        ub = np.array([float(r["upper_bound"]) for r in sub])
        col = palette[sr]
        ax1.semilogy(ns, act, color=col, lw=1.8, label=labels[sr])
        ax1.semilogy(ns, ub, color=col, lw=1.1, ls="--", alpha=0.85)
        if sr == 1.0:
            lb = np.array([float(r["real_lower"]) for r in sub])
            ax1.semilogy(ns, lb, color="black", lw=1.0, ls=":", label=r"Prop. 3.3 lower ($\sigma/R=1$)")
        if sr == 0.0:
            wkb = np.array([float(r["wkb"]) for r in sub])
            ax1.semilogy(ns, wkb, color="#222222", lw=0.95, ls="-.", label=r"Empirical $1/4$-law ($\sigma=0$)")

    # Overlay Dominguez Prop 4.1 factor exp((n+1)^2/R)
    n_dom = np.linspace(2, 140, 80)
    ax1.semilogy(n_dom, np.exp((n_dom + 1.0) ** 2 / 1000.0), color="#999999", lw=1.2, ls=":",
                 label=r"Domínguez $e^{(n+1)^2/R}$")
    ax1.set_xlim(0, 965)
    ax1.set_ylim(0.8, 1e5)
    ax1.set_xlabel(r"Recurrence index $n$ ($R=1000$, $m=2$)")
    ax1.set_ylabel(r"Propagator norm $\|A_n \cdots A_2\|_2$")
    ax1.set_title(r"(a) Exact norm (solid) vs. Thm. 3.1 bound (dashed)", pad=7)
    ax1.grid(True, which="major", ls=":", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0, ncol=2)

    # Panel (b): Nonhomogeneous worst-case perturbation vs bounds at R=1000
    srows = [r for r in csv.DictReader(Path("results/r001_sharpness.csv").open(encoding="utf-8"))
             if float(r["R"]) == 1000.0 and r["m_case"] == "from_2"]
    srs = np.array([float(r["sigma_over_R"]) for r in srows])
    xpos = np.arange(len(srs))
    adv = np.array([float(r["nonhomog_adv_sup"]) for r in srows])
    inc = np.array([float(r["nonhomog_inc_bound"]) for r in srows])
    cor = np.array([float(r["nonhomog_prop41_our"]) for r in srows])
    dom = np.array([min(float(r["nonhomog_prop41_dom"]), 1e200) for r in srows])

    ax2.semilogy(xpos, adv, "o-", color=C_BLUE, lw=2.0, ms=5.2, label=r"Exact adversarial $\sup_{|\varepsilon_k|\leq 1}|\delta_N|$")
    ax2.semilogy(xpos, inc, "s--", color=C_GREEN, lw=1.6, ms=4.8, label=r"Thm. 4.1 $O(1)$ bound")
    ax2.semilogy(xpos, cor, "^:", color=C_ORANGE, lw=1.6, ms=4.8, label=r"Cor. 4.2 closed-form bound")
    ax2.semilogy([6], [float(srows[6]["nonhomog_prop41_dom"])], "x", color=C_GRAY, ms=7.0, mew=1.8, label=r"Domínguez Prop. 4.1 (off-scale for $\sigma/R<1$)")
    ax2.text(
        0.03, 0.96,
        "Domínguez Prop. 4.1 off-scale above:\n"
        r"$\sigma/R=0.5$: $1.1\times 10^6$  |  $0.1$: $4.4\times 10^{23}$" + "\n"
        r"$10^{-2}$: $7.0\times 10^{192}$  |  $\leq 10^{-3}$: $>10^{308}$",
        transform=ax2.transAxes, va="top", ha="left", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc", alpha=0.95),
    )
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([r"$0$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-2}$", r"$0.1$", r"$0.5$", r"$1$"])
    ax2.set_ylim(1.5e2, 2.2e5)
    ax2.set_xlabel(r"Decay-to-magnitude ratio $\sigma / R$ (at test index $N$)")
    ax2.set_ylabel(r"Error amplification factor ($|\varepsilon_k|\leq 1$)")
    ax2.set_title(r"(b) Nonhomogeneous bounds at $R=1000$", pad=7)
    ax2.grid(True, which="major", ls=":", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.0)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGDIR / "fig2_sharpness_and_bounds.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / "fig2_sharpness_and_bounds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Figure 2")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
