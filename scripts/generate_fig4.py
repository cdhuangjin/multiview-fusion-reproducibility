"""
Generate Figure 4: (a) Cross-Architecture Generalization on Evidential TMC (6 benchmarks, r=0.50)
and (b) Post-Hoc UTOE vs Training-Time BML-Eq vs Combined BML-Eq+UTOE (6 benchmarks, r=0.50).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_GRAY = "#555555"


def make_fig4():
    with open(RES_DIR / "exp4_tmc_cross_architecture.json", "r", encoding="utf-8") as f:
        d4 = json.load(f)
    with open(RES_DIR / "exp5_bmleq_training_ablation.json", "r", encoding="utf-8") as f:
        d5 = json.load(f)

    ds_list = ["100Leaves", "handwritten", "Caltech-5V", "LandUse_21", "Scene15", "CCV"]
    labels = ["100Leaves", "Handwritten", "Caltech-5V", "LandUse_21", "Scene15", "CCV"]
    x = np.arange(len(ds_list))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel A: TMC gain over TMC-RelWt at r=0.50
    w = 0.25
    tmc_utoe = [d4[d]["rates"]["0.5"]["TMC-UTOE"]["mean"] - d4[d]["rates"]["0.5"]["TMC-RelWt"]["mean"] for d in ds_list]
    tmc_gap = [d4[d]["rates"]["0.5"]["TMC-UTOE-Gap-0.8"]["mean"] - d4[d]["rates"]["0.5"]["TMC-RelWt"]["mean"] for d in ds_list]
    tmc_ds = [d4[d]["rates"]["0.5"]["TMC-DS"]["mean"] - d4[d]["rates"]["0.5"]["TMC-RelWt"]["mean"] for d in ds_list]

    ax1.bar(x - w, tmc_ds, w, label="TMC-DS", color=C_GRAY, alpha=0.85)
    ax1.bar(x, tmc_utoe, w, label="TMC-UTOE", color=C_BLUE, alpha=0.92)
    ax1.bar(x + w, tmc_gap, w, label="TMC-UTOE-Gap-0.8", color=C_GREEN, alpha=0.92)
    ax1.axhline(0, color="#222222", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Accuracy Gain over TMC-RelWt (pp)")
    ax1.set_title("(a) Evidential TMC Generalization ($r=50\\%$)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: BML-Eq training ablation vs BML-Native at r=0.50
    bml_utoe = [d5[d]["rates"]["0.5"]["BML_UTOE"]["mean"] - d5[d]["rates"]["0.5"]["BML_Native"]["mean"] for d in ds_list]
    eq_nat = [d5[d]["rates"]["0.5"]["BMLEq_Native"]["mean"] - d5[d]["rates"]["0.5"]["BML_Native"]["mean"] for d in ds_list]
    eq_utoe = [d5[d]["rates"]["0.5"]["BMLEq_UTOE"]["mean"] - d5[d]["rates"]["0.5"]["BML_Native"]["mean"] for d in ds_list]

    ax2.bar(x - w, bml_utoe, w, label="BML + UTOE (post-hoc)", color=C_BLUE, alpha=0.92)
    ax2.bar(x, eq_nat, w, label="BML-Eq + Native (train)", color=C_YELLOW, alpha=0.92)
    ax2.bar(x + w, eq_utoe, w, label="BML-Eq + UTOE (both)", color=C_GREEN, alpha=0.92)
    ax2.axhline(0, color="#222222", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Accuracy Gain over Standard BML-Native (pp)")
    ax2.set_title("(b) Post-Hoc UTOE vs. Training-Time BML-Eq ($r=50\\%$)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_tmc_and_bmleq.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_tmc_and_bmleq.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_tmc_and_bmleq")


if __name__ == "__main__":
    make_fig4()
