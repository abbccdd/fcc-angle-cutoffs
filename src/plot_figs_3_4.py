"""Generate publication-quality Figures 3 and 4 (vector PDF + 300 DPI PNG)."""
from __future__ import annotations
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = Path("paper/figures")
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#666666"


def make_fig3() -> None:
    rows = list(csv.DictReader(Path("results/r001_hybrid_grid.csv").open(encoding="utf-8")))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.8, 3.35))

    # Panel (a): Wall-clock speedup in mid_transition for R=1000 and R=10000 (sigma > 0)
    srs = [1e-5, 1e-3, 1e-2, 0.1, 0.5, 1.0]
    x = np.arange(len(srs))
    w = 0.34
    s1000, s10000 = [], []
    for sr in srs:
        r3 = next(r for r in rows if float(r["R"]) == 1000.0 and abs(float(r["sigma_over_R"]) - sr) < 1e-12 and r["regime"] == "mid_transition")
        r4 = next(r for r in rows if float(r["R"]) == 10000.0 and abs(float(r["sigma_over_R"]) - sr) < 1e-12 and r["regime"] == "mid_transition")
        s1000.append(float(r3["speedup_ana_vs_dom"]))
        s10000.append(float(r4["speedup_ana_vs_dom"]))

    b1 = ax1.bar(x - w / 2, s1000, width=w, color=C_BLUE, label=r"$R=10^3$")
    b2 = ax1.bar(x + w / 2, s10000, width=w, color=C_ORANGE, label=r"$R=10^4$")
    ax1.set_yscale("log")
    ax1.axhline(1.0, color=C_GRAY, ls="--", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r"$10^{-5}$", r"$10^{-3}$", r"$10^{-2}$", r"$0.1$", r"$0.5$", r"$1$"])
    ax1.set_ylim(0.7, 260)
    ax1.set_xlabel(r"Decay ratio $\sigma / R$")
    ax1.set_ylabel(r"Wall-clock speedup ($n_0^{\mathrm{ana}}$ / Dom.)")
    ax1.set_title(r"(a) Transition window speedup", pad=7)
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}x", ha="center", va="bottom", fontsize=6.7, color="#8a3b00")
    ax1.grid(True, axis="y", ls=":", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Phase 2 condition number kappa_2 at R=10000, L=12504 (L > R)
    srs_all = [1e-5, 1e-3, 1e-2, 0.1, 0.5, 1.0]
    c_dom, c_hyb, c_ana = [], [], []
    for sr in srs_all:
        r = next(r for r in rows if float(r["R"]) == 10000.0 and abs(float(r["sigma_over_R"]) - sr) < 1e-12 and r["regime"] == "L>R")
        c_dom.append(float(r["dom_cond2_M"]))
        c_hyb.append(float(r["hyb_cond2_M"]))
        c_ana.append(float(r["ana_cond2_M"]))
    ax2.semilogy(x, c_dom, "s--", color=C_GRAY, lw=1.6, ms=5, label=r"Domínguez (reference code)")
    ax2.semilogy(x, c_ana, "^-", color=C_ORANGE, lw=1.7, ms=5, label=r"Analytic $n_0^{\mathrm{ana}}$")
    ax2.semilogy(x, c_hyb, "o:", color=C_GREEN, lw=1.5, ms=4.5, label=r"Online running $n_0^{\mathrm{run}}$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r"$10^{-5}$", r"$10^{-3}$", r"$10^{-2}$", r"$0.1$", r"$0.5$", r"$1$"])
    ax2.set_xlabel(r"Decay ratio $\sigma / R$ ($R=10^4, L=12504$)")
    ax2.set_ylabel(r"Phase 2 $\kappa_2(\mathrm{I} + \frac{z}{2}\mathrm{M}_{\mathbf{n}})$")
    ax2.set_title(r"(b) Phase 2 conditioning ($L > R$)", pad=7)
    ax2.annotate("9×–76× lower " + r"$\kappa_2$", xy=(0, c_ana[0]), xytext=(1.35, 3.0e4),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8), fontsize=7.6, color="#8a3b00")
    ax2.grid(True, which="major", ls=":", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (c): Matched weight accuracy across all 84 grid cases
    e_dom = np.array([max(float(r["dom_err_w"]), 1e-20) for r in rows])
    e_hyb = np.array([max(float(r["hyb_err_w"]), 1e-20) for r in rows])
    e_ana = np.array([max(float(r["ana_err_w"]), 1e-20) for r in rows])
    idx = np.arange(1, len(rows) + 1)
    ax3.semilogy(idx, e_dom, "x", color=C_GRAY, ms=4.0, alpha=0.85, label=r"Domínguez Alg. 4")
    ax3.semilogy(idx, e_hyb, "o", color=C_BLUE, ms=3.2, alpha=0.75, label=r"Online running ($\tau=10^{-12}$)")
    ax3.semilogy(idx, e_ana, "^", color=C_ORANGE, ms=3.2, alpha=0.8, label=r"Analytic $n_0^{\mathrm{ana}}$")
    ax3.axhline(1e-12, color="#cc0000", ls=":", lw=1.0, label=r"Target $\tau=10^{-12}$")
    ax3.set_xlim(0, len(rows) + 1)
    ax3.set_ylim(1e-20, 1e-11)
    ax3.set_xlabel(r"Benchmark case index (84 cases)")
    ax3.set_ylabel(r"$\max_{0\leq k\leq L}|\widetilde{\omega}_k - \omega_k|$")
    ax3.set_title(r"(c) Weight error vs. 85-digit ref.", pad=7)
    ax3.grid(True, which="major", ls=":", alpha=0.35)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGDIR / "fig3_hybrid_performance.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / "fig3_hybrid_performance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Figure 3")


def make_fig4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # Panel (a): Small-|z| baseline floor defect fix
    srows = list(csv.DictReader(Path("results/r002_small_z_sweep.csv").open(encoding="utf-8")))
    for sr, ls, tag in [(1.0, "-", r"\sigma/R=1"), (0.8, "--", r"\sigma/R=0.8")]:
        sub = [r for r in srows if abs(float(r["sigma_over_R"]) - sr) < 1e-12]
        Rs = np.array([float(r["R"]) for r in sub])
        ed = np.array([max(float(r["err_dom"]), 1e-18) for r in sub])
        eh = np.array([max(float(r["err_hyb"]), 1e-18) for r in sub])
        ea = np.array([max(float(r["err_ana"]), 1e-18) for r in sub])
        ax1.loglog(Rs, ed, marker="s", ls=ls, color=C_GRAY, lw=1.6, ms=4.5, label=rf"Domínguez $n_0\geq 8$ (${tag}$)")
        if sr == 1.0:
            ax1.loglog(Rs, eh, marker="o", ls="-", color=C_BLUE, lw=1.6, ms=4.2, label=rf"Running $n_0^{{\mathrm{{run}}}}$ (${tag}$)")
            ax1.loglog(Rs, ea, marker="^", ls="-", color=C_ORANGE, lw=1.5, ms=4.2, label=rf"Analytic $n_0^{{\mathrm{{ana}}}}$ (${tag}$)")
        else:
            ax1.loglog(Rs, ea, marker="^", ls="--", color=C_ORANGE, lw=1.2, ms=3.8, alpha=0.8)

    ax1.axvspan(1.0, 2.5, color="#ffe0cc", alpha=0.35, label=r"Defect zone $|z|\in[1,2.5]$")
    ax1.set_xlim(0.95, 22)
    ax1.set_ylim(1e-17, 5e-8)
    ax1.set_xlabel(r"Parameter modulus $R = |z|$ ($L=24$)")
    ax1.set_ylabel(r"$\max_{0\leq k\leq L}|\widetilde{\omega}_k - \omega_k|$")
    ax1.set_title(r"(a) Small-$|z|$ baseline floor defect", pad=7)
    ax1.grid(True, which="both", ls=":", alpha=0.32)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (b): End-to-end FCC quadrature convergence at z = -0.1 + 5000i
    qrows = list(csv.DictReader(Path("results/r002_quadrature_convergence.csv").open(encoding="utf-8")))
    Ls = np.array([int(r["L"]) for r in qrows])
    ed = np.array([max(float(r["err_dom"]), 1e-20) for r in qrows])
    ea = np.array([max(float(r["err_ana"]), 1e-20) for r in qrows])
    ax2.loglog(Ls, ed, "s--", color=C_GRAY, lw=1.6, ms=5.0, label=r"Domínguez Alg. 4 ($n_0=144$)")
    ax2.loglog(Ls, ea, "o-", color=C_ORANGE, lw=1.8, ms=4.2, label=r"Angle hybrid $n_0^{\mathrm{ana}}$ (pure Phase 1)")
    ax2.axvline(144, color=C_BLUE, ls=":", lw=1.2)
    ax2.axvspan(144, 1100, color="#ddeeff", alpha=0.38)
    ax2.text(165, 2e-6, "Domínguez triggers\nPhase 2/3 (size 5889)\nwhile $n_0^{\\mathrm{ana}}$ stays in\npure Phase 1",
             fontsize=7.5, color="#004477")
    ax2.set_xlim(14, 1150)
    ax2.set_ylim(1e-20, 1e-2)
    ax2.set_xlabel(r"Quadrature degree $L$ ($z = -0.1 + 5000\mathrm{i}$)")
    ax2.set_ylabel(r"Quadrature error $|I_L(f_{\mathrm{osc}};z) - I_{\mathrm{ref}}|$")
    ax2.set_title(r"(b) End-to-end FCC quadrature ($f_{\mathrm{osc}}$)", pad=7)
    ax2.grid(True, which="major", ls=":", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGDIR / "fig4_small_z_and_quadrature.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / "fig4_small_z_and_quadrature.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Figure 4")


if __name__ == "__main__":
    make_fig3()
    make_fig4()
