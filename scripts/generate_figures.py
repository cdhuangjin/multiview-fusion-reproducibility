"""
Generate publication-quality vector PDF and 300-DPI PNG figures for the upgraded P11 manuscript.
Uses colorblind-safe Okabe-Ito palette and strict typography.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"


def make_fig1():
    with open(RES_DIR / "exp6_sensitivity_and_scatter.json", "r", encoding="utf-8") as f:
        d6 = json.load(f)
    with open(RES_DIR / "exp1_exp2_archived_180draws.json", "r", encoding="utf-8") as f:
        d12 = json.load(f)

    pts = np.array(d6["strict_scatter"]["fashion"])  # [572, 4]: fst, ivrd, utoe_rec, gap_rec
    fst, ivrd, urec = pts[:, 0], pts[:, 1], pts[:, 2].astype(bool)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Orthogonal decomposition scatter
    ax1.axhline(0, color="#999999", lw=0.8, ls=":")
    ax1.axvline(0, color="#999999", lw=0.8, ls=":")
    lo = min(fst.min(), ivrd.min()) - 0.5
    hi = max(fst.max(), ivrd.max()) + 0.5
    xs = np.linspace(lo, hi, 200)
    ax1.plot(xs, -xs, color="#333333", lw=1.0, ls="--", label="Cancellation ($\\mathrm{FST} + \\mathrm{IVRD} = 0$)")

    ax1.scatter(fst[~urec], ivrd[~urec], s=18, alpha=0.75, color=C_ORANGE, marker="x", lw=1.0,
                label=f"Not recovered by UTOE ($n={int((~urec).sum())}$)")
    ax1.scatter(fst[urec], ivrd[urec], s=18, alpha=0.65, color=C_BLUE, edgecolors="none",
                label=f"Recovered by UTOE ($n={int(urec.sum())}$, 83.6%)")

    # Annotate Quadrant IV
    q4 = int(((fst >= 0) & (ivrd < 0)).sum())
    ax1.text(0.97, 0.06, f"Q-IV: $\\mathrm{{FST}}\\geq 0, \\mathrm{{IVRD}}<0$\n$n={q4}/572$ ({100*q4/572:.1f}%)",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F8FB", edgecolor=C_BLUE, alpha=0.9))

    ax1.set_xlabel("Fault-Suppression Transfer (FST, logit units)")
    ax1.set_ylabel("Intact-View Reweighting Distortion (IVRD, logit units)")
    ax1.set_title("(a) Orthogonal Margin Decomposition on Fashion Strict Losses")
    ax1.set_xlim(-5.5, 5.5)
    ax1.set_ylim(-14.5, 2.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Fashion accuracy by stratum (Uniform vs Native vs UTOE vs UTOE-Gap-0.8)
    fb = d12["benchmark"]["fashion"]
    strata = ["All\n(120k)", "Intact\n(60.2k)", "Replaced\n(59.8k)"]
    m_list = [("Uniform", C_GRAY), ("Native", C_ORANGE), ("UTOE", C_BLUE), ("UTOE-Gap-0.8", C_GREEN)]
    x = np.arange(len(strata))
    width = 0.19
    for idx, (m, col) in enumerate(m_list):
        vals = [
            fb[m]["acc_all"] - fb["Uniform"]["acc_all"],
            fb[m]["acc_intact"] - fb["Uniform"]["acc_intact"],
            fb[m]["acc_replaced"] - fb["Uniform"]["acc_replaced"],
        ]
        bars = ax2.bar(x + (idx - 1.5) * width, vals, width, label=m, color=col, alpha=0.9)
        if m in ("Native", "UTOE-Gap-0.8"):
            for b, v in zip(bars, vals):
                if abs(v) > 0.005:
                    va = "bottom" if v >= 0 else "top"
                    off = 0.02 if v >= 0 else -0.02
                    ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.5)

    ax2.axhline(0, color="#333333", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(strata)
    ax2.set_ylabel("Accuracy Difference vs. Uniform (pp)")
    ax2.set_title("(b) Fashion Stratum Recovery vs. Uniform Baseline")
    ax2.set_ylim(-0.66, 0.56)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_orthogonal_decomposition.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_orthogonal_decomposition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_orthogonal_decomposition")


def make_fig2():
    with open(RES_DIR / "exp1_exp2_archived_180draws.json", "r", encoding="utf-8") as f:
        d12 = json.load(f)["benchmark"]
    with open(RES_DIR / "exp3_multidataset_bml.json", "r", encoding="utf-8") as f:
        d3 = json.load(f)

    ds_names = ["100Leaves", "Handwritten", "Fashion", "Caltech-5V", "LandUse_21", "Scene15", "CCV", "NUSWIDEOBJ"]
    methods = [("TopK-Hard", C_ORANGE), ("Shrink-0.5", C_YELLOW), ("UTOE", C_BLUE), ("UTOE-Gap-0.8", C_GREEN)]

    deltas = {m: [] for m, _ in methods}
    for ds in ds_names:
        if ds in ("100Leaves", "Handwritten", "Fashion"):
            key = ds.lower() if ds != "100Leaves" else "100Leaves"
            nat = d12[key]["Native"]["acc_all"]
            for m, _ in methods:
                deltas[m].append(d12[key][m]["acc_all"] - nat)
        else:
            r50 = d3[ds]["rates"]["0.5"]
            nat = r50["Native"]["acc_mean"]
            for m, _ in methods:
                deltas[m].append(r50[m]["acc_mean"] - nat)

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    x = np.arange(len(ds_names))
    w = 0.19
    for idx, (m, col) in enumerate(methods):
        vals = deltas[m]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=m, color=col, alpha=0.9)

    ax.axhline(0, color="#222222", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, rotation=15, ha="right")
    ax.set_ylabel("Accuracy Gain over Native BML (pp)")
    ax.set_title("Cross-Dataset Comparison at 50% Correspondence Noise (8 Benchmarks)")
    ax.set_ylim(-5.5, 0.85)
    # Add inset or break note? No, better clip y-axis cleanly or show exact values for TopK-Hard
    ax.set_ylim(-1.6, 0.72)
    # Annotate clipped TopK-Hard bars vertically inside bar
    for i, v in enumerate(deltas["TopK-Hard"]):
        if v < -1.55:
            ax.text(x[i] - 1.5 * w, -1.48, f"{v:.1f} pp", ha="center", va="bottom",
                    fontsize=7.0, color="white", fontweight="bold", rotation=90)

    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, ncol=4)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cross_dataset_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_cross_dataset_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_cross_dataset_summary")


def make_fig3():
    with open(RES_DIR / "exp3_multidataset_bml.json", "r", encoding="utf-8") as f:
        d3 = json.load(f)
    with open(RES_DIR / "exp6_sensitivity_and_scatter.json", "r", encoding="utf-8") as f:
        d6 = json.load(f)["sensitivity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Mean accuracy across 5 new benchmarks vs noise rate r (delta vs Native)
    rates = [0.0, 0.25, 0.5, 0.75, 1.0]
    ds5 = ["Caltech-5V", "LandUse_21", "Scene15", "CCV", "NUSWIDEOBJ"]
    for m, col, mk, ls in [
        ("Uniform", C_GRAY, "s", "--"),
        ("TopK-Hard", C_ORANGE, "^", ":"),
        ("Shrink-0.5", C_YELLOW, "d", "-."),
        ("UTOE", C_BLUE, "o", "-"),
        ("UTOE-Gap-0.8", C_GREEN, "v", "-"),
    ]:
        ys = []
        for r in rates:
            diffs = [d3[ds]["rates"][str(r)][m]["acc_mean"] - d3[ds]["rates"][str(r)]["Native"]["acc_mean"] for ds in ds5]
            ys.append(np.mean(diffs))
        ax1.plot([r * 100 for r in rates], ys, marker=mk, color=col, ls=ls, lw=1.8, ms=5.5, label=m)

    ax1.axhline(0, color="#222222", lw=0.8)
    ax1.set_xlabel("Test-Time Correspondence Noise Rate (%)")
    ax1.set_ylabel("Mean Gain vs. Native BML (pp, 5 datasets)")
    ax1.set_title("(a) Mean Gain vs. Native Across Noise Rates")
    ax1.set_ylim(-2.5, 0.45)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # Panel B: rho sensitivity on 100Leaves, Handwritten, Fashion (delta vs Native)
    rhos = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    for ds, label, col, mk in [
        ("fashion", "Fashion (V=3)", C_BLUE, "o"),
        ("100Leaves", "100Leaves (V=3)", C_GREEN, "s"),
        ("handwritten", "Handwritten (V=6)", C_PURPLE, "^"),
    ]:
        nat = d6[ds]["native_acc"]
        ys = [d6[ds]["rho_sweep"][str(r)]["all"] - nat for r in rhos]
        ax2.plot(rhos, ys, marker=mk, color=col, lw=1.8, ms=5.5, label=label)

    ax2.axhline(0, color="#222222", lw=0.8, ls="--", label="Native BML (0 pp)")
    ax2.axvline(0.8, color="#888888", lw=0.9, ls=":", label="Default $\\rho=0.8$")
    ax2.set_xlabel("Relative-Gap Threshold $\\rho$ ($\\rho=1.0$ is UTOE)")
    ax2.set_ylabel("Accuracy Gain over Native BML (pp)")
    ax2.set_title("(b) Sensitivity of UTOE-Gap to $\\rho$ (180 Archived Draws)")
    ax2.set_ylim(-0.30, 0.56)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_noise_rate_and_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_noise_rate_and_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_noise_rate_and_sensitivity")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
