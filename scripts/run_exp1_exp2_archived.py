"""
Experiment 1 & 2: Exact Orthogonal Margin-Change Decomposition (FST vs IVRD)
and Post-Hoc Readout Benchmark across all 180 archived draws (100Leaves, Handwritten, Fashion).
"""
import json
import os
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
OUT_DIR.mkdir(parents=True, exist_ok=True)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_brier(logits, y):
    probs = softmax(logits, axis=-1)
    N, C = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(N), y] = 1.0
    return np.sum((probs - onehot) ** 2, axis=-1)


def apply_weights(alpha, logits, method):
    N, V, C = logits.shape
    k = (V + 1) // 2
    anorm = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)
    if method == "Uniform":
        w = np.full((N, V), 1.0 / V, dtype=np.float64)
    elif method == "Native":
        w = anorm.astype(np.float64)
    elif method == "TopK-Hard":
        sa = np.sort(alpha, axis=1)
        cv = sa[:, V - k : V - k + 1]
        w = (alpha >= cv).astype(np.float64)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    elif method == "Shrink-0.5":
        w = 0.5 * anorm + 0.5 * (1.0 / V)
    elif method == "Power-0.5":
        ap = np.sqrt(np.maximum(alpha, 1e-12))
        w = ap / np.maximum(ap.sum(axis=1, keepdims=True), 1e-12)
    elif method == "Entropy-Wt":
        probs = softmax(logits.astype(np.float64), axis=-1)
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=-1)
        max_ent = np.log(C)
        conf = np.maximum(1.0 - ent / max_ent, 1e-6)
        w = conf / conf.sum(axis=1, keepdims=True)
    elif method == "UTOE":
        sa = np.sort(alpha, axis=1)
        cv = sa[:, V - k : V - k + 1]
        wc = np.minimum(alpha, cv).astype(np.float64)
        w = wc / np.maximum(wc.sum(axis=1, keepdims=True), 1e-12)
    elif method.startswith("UTOE-Gap-"):
        rho = float(method.split("-")[-1])
        sa = np.sort(alpha, axis=1)
        cv = sa[:, V - k : V - k + 1]
        wc = np.where(alpha >= rho * cv, cv, alpha).astype(np.float64)
        w = wc / np.maximum(wc.sum(axis=1, keepdims=True), 1e-12)
    else:
        raise ValueError(method)
    fused = np.sum(w[:, :, None] * logits.astype(np.float64), axis=1)
    return w, fused


def recipient_cluster_bootstrap(ids, diff_vec, n_boot=5000, seed=20261208):
    uniq_ids, inv = np.unique(ids, return_inverse=True)
    G = len(uniq_ids)
    # Sum diff_vec and counts per unique recipient
    g_sum = np.bincount(inv, weights=diff_vec, minlength=G)
    g_cnt = np.bincount(inv, minlength=G)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    boot_means = g_sum[idx].sum(axis=1) / g_cnt[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diff_vec.mean()), float(lo), float(hi)


def main():
    datasets = [
        ("100Leaves", [0, 1, 2]),
        ("handwritten", [0, 1, 2]),
        ("fashion", [3, 4, 5]),
    ]
    methods = [
        "Uniform",
        "Native",
        "TopK-Hard",
        "Shrink-0.5",
        "Power-0.5",
        "Entropy-Wt",
        "UTOE",
        "UTOE-Gap-0.7",
        "UTOE-Gap-0.8",
        "UTOE-Gap-0.85",
    ]

    summary = {}
    decomp_summary = {}

    for ds, seeds in datasets:
        all_ids = []
        all_is_replaced = []
        all_is_strict = []
        method_correct = {m: [] for m in methods}
        method_brier = {m: [] for m in methods}

        # Decomposition accumulators for Native introduced errors
        decomp_records = {
            "intact_I": 0,
            "intact_ivrd_neg": 0,
            "strict_I": 0,
            "strict_fst_pos_ivrd_neg": 0,
            "strict_fst_neg_ivrd_neg": 0,
            "strict_fst_neg_ivrd_pos": 0,
            "strict_max_identity_err": 0.0,
            "strict_mean_fst": [],
            "strict_mean_ivrd": [],
            "non_strict_I": 0,
            "non_strict_fst_pos_ivrd_neg": 0,
            "non_strict_mean_fst": [],
            "non_strict_mean_ivrd": [],
            # Also track how many of Native's introduced errors are RECOVERED by UTOE and UTOE-Gap-0.8
            "strict_I_recovered_by_UTOE": 0,
            "strict_I_recovered_by_UTOE_Gap_0.8": 0,
            "intact_I_recovered_by_UTOE": 0,
            "intact_I_recovered_by_UTOE_Gap_0.8": 0,
        }

        for s in seeds:
            tr_path = TRACE_DIRS[ds] / f"{ds}_seed{s}.npz"
            tr = np.load(tr_path)
            donor_ids_all = tr["donor_ids"]  # [20, N, V]
            rec_ids_ref = tr["recipient_ids"]
            for j in range(20):
                z = np.load(RAW_DIR / f"{ds}_{s}_{j}.npz")
                ids = z["ids"]
                y = z["y"]
                logits = z["logits"].astype(np.float64)
                alpha = z["alpha"].astype(np.float64)
                assert np.array_equal(ids, rec_ids_ref)
                N, V, C = logits.shape
                donor = donor_ids_all[j]
                diff_mask = donor != np.arange(N)[:, None]  # True where substituted
                is_rep = diff_mask.any(axis=1)
                max_sub = np.where(diff_mask, alpha, -np.inf).max(axis=1)
                min_int = np.where(diff_mask, np.inf, alpha).min(axis=1)
                is_strict = is_rep & (max_sub < min_int)

                all_ids.append(ids)
                all_is_replaced.append(is_rep)
                all_is_strict.append(is_strict)

                preds = {}
                for m in methods:
                    w, fused = apply_weights(alpha, logits, m)
                    pred = fused.argmax(axis=1)
                    preds[m] = pred
                    method_correct[m].append((pred == y).astype(np.float64))
                    method_brier[m].append(compute_brier(fused, y))

                # Exact orthogonal decomposition on Native introduced errors (Uniform correct, Native wrong)
                u_ok = preds["Uniform"] == y
                n_ok = preds["Native"] == y
                intro = u_ok & (~n_ok)
                anorm = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)

                for i in np.where(intro)[0]:
                    yi = y[i]
                    ri = preds["Native"][i]
                    mv = logits[i, :, yi] - logits[i, :, ri]  # [V]
                    av = anorm[i]
                    dm_total = np.sum((av - 1.0 / V) * mv)
                    S_mask = diff_mask[i]
                    I_mask = ~S_mask
                    mI_bar = mv[I_mask].mean()
                    aI_bar = av[I_mask].mean()
                    if S_mask.any():
                        fst = float(np.sum((1.0 / V - av[S_mask]) * (mI_bar - mv[S_mask])))
                    else:
                        fst = 0.0
                    ivrd = float(np.sum((av[I_mask] - aI_bar) * (mv[I_mask] - mI_bar)))
                    err = abs((fst + ivrd) - dm_total)
                    if err > decomp_records["strict_max_identity_err"]:
                        decomp_records["strict_max_identity_err"] = float(err)

                    if not is_rep[i]:
                        decomp_records["intact_I"] += 1
                        if ivrd < 0:
                            decomp_records["intact_ivrd_neg"] += 1
                        if preds["UTOE"][i] == yi:
                            decomp_records["intact_I_recovered_by_UTOE"] += 1
                        if preds["UTOE-Gap-0.8"][i] == yi:
                            decomp_records["intact_I_recovered_by_UTOE_Gap_0.8"] += 1
                    elif is_strict[i]:
                        decomp_records["strict_I"] += 1
                        decomp_records["strict_mean_fst"].append(fst)
                        decomp_records["strict_mean_ivrd"].append(ivrd)
                        if fst >= 0 and ivrd < 0:
                            decomp_records["strict_fst_pos_ivrd_neg"] += 1
                        elif fst < 0 and ivrd < 0:
                            decomp_records["strict_fst_neg_ivrd_neg"] += 1
                        elif fst < 0 and ivrd >= 0:
                            decomp_records["strict_fst_neg_ivrd_pos"] += 1
                        if preds["UTOE"][i] == yi:
                            decomp_records["strict_I_recovered_by_UTOE"] += 1
                        if preds["UTOE-Gap-0.8"][i] == yi:
                            decomp_records["strict_I_recovered_by_UTOE_Gap_0.8"] += 1
                    else:
                        decomp_records["non_strict_I"] += 1
                        decomp_records["non_strict_mean_fst"].append(fst)
                        decomp_records["non_strict_mean_ivrd"].append(ivrd)
                        if fst >= 0 and ivrd < 0:
                            decomp_records["non_strict_fst_pos_ivrd_neg"] += 1

        ids_cat = np.concatenate(all_ids)
        rep_cat = np.concatenate(all_is_replaced)
        str_cat = np.concatenate(all_is_strict)
        u_vec = np.concatenate(method_correct["Uniform"])
        n_vec = np.concatenate(method_correct["Native"])

        ds_res = {}
        for m in methods:
            c_vec = np.concatenate(method_correct[m])
            b_vec = np.concatenate(method_brier[m])
            gain_u, lo_u, hi_u = recipient_cluster_bootstrap(ids_cat, (c_vec - u_vec) * 100.0)
            gain_n, lo_n, hi_n = recipient_cluster_bootstrap(ids_cat, (c_vec - n_vec) * 100.0)
            # Stratum accuracies
            acc_all = float(c_vec.mean() * 100.0)
            acc_intact = float(c_vec[~rep_cat].mean() * 100.0)
            acc_rep = float(c_vec[rep_cat].mean() * 100.0)
            acc_strict = float(c_vec[str_cat].mean() * 100.0)
            C_vs_U = int(((c_vec == 1) & (u_vec == 0)).sum())
            I_vs_U = int(((c_vec == 0) & (u_vec == 1)).sum())
            C_intact = int(((c_vec == 1) & (u_vec == 0) & (~rep_cat)).sum())
            I_intact = int(((c_vec == 0) & (u_vec == 1) & (~rep_cat)).sum())
            ds_res[m] = {
                "acc_all": acc_all,
                "acc_intact": acc_intact,
                "acc_replaced": acc_rep,
                "acc_strict": acc_strict,
                "brier": float(b_vec.mean()),
                "C_vs_U": C_vs_U,
                "I_vs_U": I_vs_U,
                "net_vs_U": C_vs_U - I_vs_U,
                "C_intact_vs_U": C_intact,
                "I_intact_vs_U": I_intact,
                "gain_vs_U_pp": [gain_u, lo_u, hi_u],
                "gain_vs_N_pp": [gain_n, lo_n, hi_n],
            }
        summary[ds] = ds_res

        decomp_records["strict_mean_fst"] = float(np.mean(decomp_records["strict_mean_fst"])) if decomp_records["strict_mean_fst"] else 0.0
        decomp_records["strict_mean_ivrd"] = float(np.mean(decomp_records["strict_mean_ivrd"])) if decomp_records["strict_mean_ivrd"] else 0.0
        decomp_records["non_strict_mean_fst"] = float(np.mean(decomp_records["non_strict_mean_fst"])) if decomp_records["non_strict_mean_fst"] else 0.0
        decomp_records["non_strict_mean_ivrd"] = float(np.mean(decomp_records["non_strict_mean_ivrd"])) if decomp_records["non_strict_mean_ivrd"] else 0.0
        decomp_summary[ds] = decomp_records

    out = {"benchmark": summary, "decomposition": decomp_summary}
    out_file = OUT_DIR / "exp1_exp2_archived_180draws.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== DECOMPOSITION SUMMARY (Native Introduced Errors) ===")
    for ds, d in decomp_summary.items():
        print(f"\n[{ds}] max_identity_err={d['strict_max_identity_err']:.2e}")
        print(f"  Intact I={d['intact_I']} (IVRD<0: {d['intact_ivrd_neg']}); recovered by UTOE={d['intact_I_recovered_by_UTOE']}, UTOE-Gap-0.8={d['intact_I_recovered_by_UTOE_Gap_0.8']}")
        print(f"  Strict I={d['strict_I']} | FST>=0 & IVRD<0: {d['strict_fst_pos_ivrd_neg']} | FST<0 & IVRD<0: {d['strict_fst_neg_ivrd_neg']} | FST<0 & IVRD>=0: {d['strict_fst_neg_ivrd_pos']}")
        print(f"  Strict mean FST={d['strict_mean_fst']:+.4f}, mean IVRD={d['strict_mean_ivrd']:+.4f}; recovered by UTOE={d['strict_I_recovered_by_UTOE']}, UTOE-Gap-0.8={d['strict_I_recovered_by_UTOE_Gap_0.8']}")

    print("\n=== BENCHMARK SUMMARY (180 draws) ===")
    for ds, mdict in summary.items():
        print(f"\n[{ds}]")
        for m, v in mdict.items():
            gu = v["gain_vs_U_pp"]
            gn = v["gain_vs_N_pp"]
            print(f"  {m:14s}: All={v['acc_all']:6.3f}% | Intact={v['acc_intact']:6.3f}% | Rep={v['acc_replaced']:6.3f}% | vsU={gu[0]:+6.3f}[{gu[1]:+6.3f},{gu[2]:+6.3f}] | vsN={gn[0]:+6.3f}[{gn[1]:+6.3f},{gn[2]:+6.3f}] | Brier={v['brier']:.4f}")


if __name__ == "__main__":
    main()
