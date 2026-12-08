"""
Experiment 6: Sensitivity to gap threshold rho in [0.5, 1.0] and ceiling rank k,
plus exact per-appearance (FST, IVRD, UTOE_recovered) arrays for publication figures.
"""
import json
from pathlib import Path
import numpy as np

ARCHIVE_ROOT = Path(__file__).resolve().parents[1] / "archive"
RAW_DIR = ARCHIVE_ROOT / "analysis" / "native_fusion_all_saved_20261114" / "revision2" / "raw"
TRACE_DIRS = {
    "100Leaves": ARCHIVE_ROOT / "experiments" / "alpha_corruption_transfer_gate_20261112" / "raw",
    "handwritten": ARCHIVE_ROOT / "experiments" / "alpha_corruption_transfer_gate_20261112" / "raw",
    "fashion": ARCHIVE_ROOT / "experiments" / "alpha_corruption_transfer_fashion_confirmation_gate_20261112" / "raw",
}
OUT_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    rhos = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    datasets = [("100Leaves", [0, 1, 2]), ("handwritten", [0, 1, 2]), ("fashion", [3, 4, 5])]
    sens_out = {}
    scatter_out = {}

    for ds, seeds in datasets:
        rho_acc = {str(r): [0, 0, 0] for r in rhos}  # [all_ok, intact_ok, rep_ok]
        k_acc = {}
        tot_all = tot_int = tot_rep = 0
        u_all = n_all = 0
        pts = []  # (fst, ivrd, utoe_rec, gap_rec)

        for s in seeds:
            tr = np.load(TRACE_DIRS[ds] / f"{ds}_seed{s}.npz")
            donor_all = tr["donor_ids"]
            for j in range(20):
                z = np.load(RAW_DIR / f"{ds}_{s}_{j}.npz")
                y = z["y"]
                logits = z["logits"].astype(np.float64)
                alpha = z["alpha"].astype(np.float64)
                N, V, C = logits.shape
                k_def = (V + 1) // 2
                if not k_acc:
                    k_acc = {str(kk): 0 for kk in range(1, V + 1)}

                donor = donor_all[j]
                diff_mask = donor != np.arange(N)[:, None]
                is_rep = diff_mask.any(axis=1)
                max_sub = np.where(diff_mask, alpha, -np.inf).max(axis=1)
                min_int = np.where(diff_mask, np.inf, alpha).min(axis=1)
                is_strict = is_rep & (max_sub < min_int)

                tot_all += N
                tot_rep += int(is_rep.sum())
                tot_int += int((~is_rep).sum())

                u_pred = logits.mean(axis=1).argmax(axis=1)
                anorm = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)
                n_pred = (anorm[:, :, None] * logits).sum(axis=1).argmax(axis=1)
                u_all += int((u_pred == y).sum())
                n_all += int((n_pred == y).sum())

                sa = np.sort(alpha, axis=1)
                cv = sa[:, V - k_def : V - k_def + 1]

                # Sweep rho
                utoe_pred = None
                gap08_pred = None
                for r in rhos:
                    wc = np.where(alpha >= r * cv, cv, alpha)
                    w = wc / np.maximum(wc.sum(axis=1, keepdims=True), 1e-12)
                    pred = (w[:, :, None] * logits).sum(axis=1).argmax(axis=1)
                    ok = pred == y
                    rho_acc[str(r)][0] += int(ok.sum())
                    rho_acc[str(r)][1] += int((ok & (~is_rep)).sum())
                    rho_acc[str(r)][2] += int((ok & is_rep).sum())
                    if r == 1.00:
                        utoe_pred = pred
                    if r == 0.80:
                        gap08_pred = pred

                # Sweep k (for UTOE)
                for kk in range(1, V + 1):
                    cvk = sa[:, V - kk : V - kk + 1]
                    wc = np.minimum(alpha, cvk)
                    w = wc / np.maximum(wc.sum(axis=1, keepdims=True), 1e-12)
                    pred = (w[:, :, None] * logits).sum(axis=1).argmax(axis=1)
                    k_acc[str(kk)] += int((pred == y).sum())

                # Collect strict introduced error scatter points
                strict_intro = (u_pred == y) & (n_pred != y) & is_strict
                for i in np.where(strict_intro)[0]:
                    yi, ri = y[i], n_pred[i]
                    mv = logits[i, :, yi] - logits[i, :, ri]
                    av = anorm[i]
                    Sm = diff_mask[i]
                    Im = ~Sm
                    mI = mv[Im].mean()
                    aI = av[Im].mean()
                    fst = float(np.sum((1.0 / V - av[Sm]) * (mI - mv[Sm])))
                    ivrd = float(np.sum((av[Im] - aI) * (mv[Im] - mI)))
                    pts.append([fst, ivrd, int(utoe_pred[i] == yi), int(gap08_pred[i] == yi)])

        sens_out[ds] = {
            "V": V,
            "k_default": (V + 1) // 2,
            "uniform_acc": 100.0 * u_all / tot_all,
            "native_acc": 100.0 * n_all / tot_all,
            "rho_sweep": {
                r: {
                    "all": 100.0 * rho_acc[r][0] / tot_all,
                    "intact": 100.0 * rho_acc[r][1] / tot_int,
                    "replaced": 100.0 * rho_acc[r][2] / tot_rep,
                }
                for r in rho_acc
            },
            "k_sweep": {kk: 100.0 * k_acc[kk] / tot_all for kk in k_acc},
        }
        scatter_out[ds] = pts
        print(f"[{ds}] k_sweep: " + ", ".join(f"k={kk}:{100*k_acc[kk]/tot_all:.3f}%" for kk in k_acc))
        print(f"[{ds}] rho_sweep(all): " + ", ".join(f"{r}:{sens_out[ds]['rho_sweep'][r]['all']:.3f}%" for r in ["0.6", "0.7", "0.8", "0.9", "1.0"]))

    with open(OUT_DIR / "exp6_sensitivity_and_scatter.json", "w", encoding="utf-8") as f:
        json.dump({"sensitivity": sens_out, "strict_scatter": scatter_out}, f, indent=2)
    print("EXP 6 COMPLETE.")


if __name__ == "__main__":
    main()
