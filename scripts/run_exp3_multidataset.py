"""
Experiment 3: Broad Cross-Dataset Generalization (5 New Multi-View Benchmarks x 5 Seeds)
Evaluates Uniform, Native BML, TopK-Hard, Shrink-0.5, Power-0.5, Entropy-Wt, UTOE, and UTOE-Gap-0.8
across noise rates r in {0.0, 0.25, 0.50, 0.75, 1.0} and computes exact FST/IVRD decomposition at r=0.50.
Uses strict train-only MinMax scaling to prevent train-test leakage.
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.io as sio
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_raw_dataset(name):
    mat = sio.loadmat(str(DATA_DIR / f"{name}.mat"))
    if name == "100Leaves":
        data_list = [mat["X"][0][i] for i in range(3)]
        labels = np.squeeze(mat["Y"].astype(np.int64))
    elif name == "handwritten":
        data_list = [mat["X"][0][i] for i in range(6)]
        labels = np.squeeze(mat["Y"].astype(np.int64))
    elif name == "LandUse_21":
        data_list = [sparse.csr_matrix(mat["X"][0, i]).toarray() for i in range(3)]
        labels = np.squeeze(mat["Y"].astype(np.int64))
    elif name == "Scene15":
        data_list = [mat["X"][0][i].T for i in range(3)]
        labels = np.squeeze(mat["gt"].astype(np.int64))
    elif name == "CCV":
        data_list = [mat["X"][0][i] for i in range(3)]
        labels = np.squeeze(mat["Y"].astype(np.int64))
    elif name == "Caltech-5V":
        data_list = [mat[f"X{i}"] for i in range(1, 6)]
        labels = np.squeeze(mat["Y"].astype(np.int64))
    elif name == "NUSWIDEOBJ":
        data_list = [mat["X"][0][i] for i in range(5)]
        labels = np.squeeze(mat["Y"].astype(np.int64))
    else:
        raise ValueError(name)

    if labels.min() == 1:
        labels = labels - 1
    out_X = []
    for d in data_list:
        if scipy.sparse.issparse(d):
            d = d.toarray()
        out_X.append(np.asarray(d, dtype=np.float32))
    return out_X, labels.astype(np.int64), len(np.unique(labels))


def inject_nc(data, labels, noise_ratio, rng):
    n_samples = len(labels)
    m = len(data)
    noisy_data = [np.copy(mod) for mod in data]
    noisy_labels = np.copy(labels)
    donor_ids = np.tile(np.arange(n_samples, dtype=np.int64)[:, None], (1, m))
    noise_indicator = np.ones((n_samples, m), dtype=np.int64)
    num_noisy = int(noise_ratio * n_samples)
    if num_noisy == 0:
        return noisy_data, noisy_labels, noise_indicator, donor_ids

    indices_to_corrupt = rng.choice(n_samples, size=num_noisy, replace=False)
    all_mods = np.arange(m)
    num_to_keep = int(np.ceil(m / 2.0))
    planned_corrupt = np.zeros((n_samples, m), dtype=bool)
    for idx in indices_to_corrupt:
        keep = rng.choice(all_mods, size=num_to_keep, replace=False)
        corrupt = np.setdiff1d(all_mods, keep)
        planned_corrupt[idx, corrupt] = True

    per_mod_labels = np.tile(labels.reshape(-1, 1), (1, m))
    for mod_idx in range(m):
        c_idx = np.where(planned_corrupt[:, mod_idx])[0]
        if len(c_idx) == 0:
            continue
        perm = rng.permutation(len(c_idx))
        src_idx = c_idx[perm]
        noisy_data[mod_idx][c_idx] = data[mod_idx][src_idx]
        per_mod_labels[c_idx, mod_idx] = labels[src_idx]
        donor_ids[c_idx, mod_idx] = src_idx

    clean_indicator = (per_mod_labels == noisy_labels.reshape(-1, 1)).astype(np.int64)
    return noisy_data, noisy_labels, clean_indicator, donor_ids


class MultiViewBML(nn.Module):
    def __init__(self, dims_list, num_classes, feat_dim=128, eps=1e-8):
        super().__init__()
        self.num_views = len(dims_list)
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.eps = eps

        self.encoder_list = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
                nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
                nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
                nn.Linear(1024, feat_dim),
            )
            for d in dims_list
        ])
        self.classifier_list = nn.ModuleList([nn.Linear(feat_dim, num_classes) for _ in dims_list])
        self.router_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(feat_dim + 2, 256), nn.ReLU(inplace=True), nn.Linear(256, 1), nn.Sigmoid())
            for _ in dims_list
        ])

    def forward(self, views):
        feats, logits_list = [], []
        for i, v in enumerate(views):
            f = self.encoder_list[i](v)
            feats.append(f)
            logits_list.append(self.classifier_list[i](f))

        probs_list, ent_list = [], []
        max_ent = np.log(self.num_classes)
        for lg in logits_list:
            lp = F.log_softmax(lg, dim=-1)
            p = torch.exp(lp)
            ent = -(p * lp).sum(dim=-1, keepdim=True) / max_ent
            scaled_ent = -torch.log(torch.clamp(1.0 - ent, min=self.eps))
            probs_list.append(p)
            ent_list.append(scaled_ent)

        agree_list = []
        M = self.num_views
        for m in range(M):
            p = probs_list[m].clamp_min(self.eps)
            tot_kl = 0.0
            for j in range(M):
                if j == m:
                    continue
                q = probs_list[j].clamp_min(self.eps)
                tot_kl = tot_kl + F.kl_div(q.log(), p, reduction="none").sum(dim=-1, keepdim=True) \
                                + F.kl_div(p.log(), q, reduction="none").sum(dim=-1, keepdim=True)
            agree_list.append(tot_kl / max(M - 1, 1))

        rels = []
        for m in range(M):
            rin = torch.cat([feats[m], ent_list[m], agree_list[m]], dim=-1)
            rels.append(self.router_mlps[m](rin))
        alpha = torch.cat(rels, dim=-1)  # [B, M]
        logits_stack = torch.stack(logits_list, dim=1)  # [B, M, C]
        fused = (alpha.unsqueeze(-1) * logits_stack).sum(dim=1)
        return logits_stack, fused, alpha


def softmax_np(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def evaluate_readouts(logits, alpha, y):
    N, V, C = logits.shape
    k = (V + 1) // 2
    anorm = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)
    sa = np.sort(alpha, axis=1)
    cv = sa[:, V - k : V - k + 1]

    weights_map = {
        "Uniform": np.full((N, V), 1.0 / V),
        "Native": anorm,
        "TopK-Hard": (alpha >= cv).astype(np.float64),
        "Shrink-0.5": 0.5 * anorm + 0.5 / V,
        "Power-0.5": np.sqrt(np.maximum(alpha, 1e-12)),
        "UTOE": np.minimum(alpha, cv),
        "UTOE-Gap-0.8": np.where(alpha >= 0.8 * cv, cv, alpha),
    }
    # Entropy-Wt
    probs = softmax_np(logits)
    ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=-1)
    weights_map["Entropy-Wt"] = np.maximum(1.0 - ent / np.log(C), 1e-6)

    out = {}
    for name, w in weights_map.items():
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        fused = np.sum(w[:, :, None] * logits, axis=1)
        pred = fused.argmax(axis=1)
        acc = float((pred == y).mean() * 100.0)
        fp = softmax_np(fused)
        oh = np.zeros_like(fp)
        oh[np.arange(N), y] = 1.0
        brier = float(np.sum((fp - oh) ** 2, axis=-1).mean())
        out[name] = (acc, brier, pred)
    return out


def train_and_eval_dataset(name, seeds=(0, 1, 2, 3, 4), epochs=150, batch_size=2048, lr=0.002):
    t0 = time.time()
    X_raw, Y, num_classes = load_raw_dataset(name)
    dims_list = [x.shape[1] for x in X_raw]
    V = len(dims_list)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    noise_rates = [0.0, 0.25, 0.50, 0.75, 1.0]
    methods = ["Uniform", "Native", "TopK-Hard", "Shrink-0.5", "Power-0.5", "Entropy-Wt", "UTOE", "UTOE-Gap-0.8"]
    # Store per-seed mean acc & brier per noise rate
    acc_store = {r: {m: [] for m in methods} for r in noise_rates}
    brier_store = {r: {m: [] for m in methods} for r in noise_rates}
    decomp_50 = {
        "intact_I": 0, "strict_I": 0, "strict_fst_pos_ivrd_neg": 0,
        "strict_I_rec_UTOE": 0, "strict_I_rec_UTOE_Gap": 0,
        "intact_I_rec_UTOE": 0, "intact_I_rec_UTOE_Gap": 0,
    }

    for seed in seeds:
        set_seed(seed)
        train_idx, test_idx = train_test_split(np.arange(len(Y)), test_size=0.2, stratify=Y, random_state=seed)
        # Strict train-only MinMax scaling
        X_train, X_test = [], []
        for v in range(V):
            scaler = MinMaxScaler()
            X_train.append(scaler.fit_transform(X_raw[v][train_idx]).astype(np.float32))
            X_test.append(scaler.transform(X_raw[v][test_idx]).astype(np.float32))
        y_train, y_test = Y[train_idx], Y[test_idx]

        model = MultiViewBML(dims_list, num_classes).to(device)
        opt = optim.Adam(model.parameters(), lr=lr)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-8)
        ce = nn.CrossEntropyLoss()

        n_tr = len(y_train)
        for ep in range(epochs):
            model.train()
            rng_ep = np.random.default_rng(seed * 10000 + ep)
            nd, nl, ci, _ = inject_nc(X_train, y_train, 0.5, rng_ep)
            perm = rng_ep.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                bidx = perm[start : start + batch_size]
                if len(bidx) < 2:
                    continue
                views_b = [torch.from_numpy(nd[v][bidx]).to(device) for v in range(V)]
                yb = torch.from_numpy(nl[bidx]).to(device)
                cb = torch.from_numpy(ci[bidx]).float().to(device)
                _, fused, alpha = model(views_b)
                loss = ce(fused, yb) + F.binary_cross_entropy(alpha, cb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            for r in noise_rates:
                n_draws = 1 if r == 0.0 else 5
                draw_acc = {m: [] for m in methods}
                draw_brier = {m: [] for m in methods}
                for d in range(n_draws):
                    rng_te = np.random.default_rng(seed * 1000 + int(r * 100) * 10 + d)
                    nd, nl, _, donor_ids = inject_nc(X_test, y_test, r, rng_te)
                    # Forward in batches
                    all_lg, all_al = [], []
                    for start in range(0, len(y_test), batch_size):
                        views_b = [torch.from_numpy(nd[v][start : start + batch_size]).to(device) for v in range(V)]
                        lg_s, _, al = model(views_b)
                        all_lg.append(lg_s.cpu().numpy())
                        all_al.append(al.cpu().numpy())
                    logits = np.concatenate(all_lg, axis=0).astype(np.float64)
                    alpha = np.concatenate(all_al, axis=0).astype(np.float64)
                    res = evaluate_readouts(logits, alpha, nl)
                    for m in methods:
                        draw_acc[m].append(res[m][0])
                        draw_brier[m].append(res[m][1])

                    if r == 0.50:
                        N_te = len(nl)
                        diff_mask = donor_ids != np.arange(N_te)[:, None]
                        is_rep = diff_mask.any(axis=1)
                        max_sub = np.where(diff_mask, alpha, -np.inf).max(axis=1)
                        min_int = np.where(diff_mask, np.inf, alpha).min(axis=1)
                        is_strict = is_rep & (max_sub < min_int)
                        u_pred = res["Uniform"][2]
                        n_pred = res["Native"][2]
                        utoe_pred = res["UTOE"][2]
                        gap_pred = res["UTOE-Gap-0.8"][2]
                        intro = (u_pred == nl) & (n_pred != nl)
                        anorm = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)
                        for i in np.where(intro)[0]:
                            yi, ri = nl[i], n_pred[i]
                            mv = logits[i, :, yi] - logits[i, :, ri]
                            av = anorm[i]
                            S_m = diff_mask[i]
                            I_m = ~S_m
                            mI = mv[I_m].mean()
                            aI = av[I_m].mean()
                            fst = float(np.sum((1.0 / V - av[S_m]) * (mI - mv[S_m]))) if S_m.any() else 0.0
                            ivrd = float(np.sum((av[I_m] - aI) * (mv[I_m] - mI)))
                            if not is_rep[i]:
                                decomp_50["intact_I"] += 1
                                if utoe_pred[i] == yi:
                                    decomp_50["intact_I_rec_UTOE"] += 1
                                if gap_pred[i] == yi:
                                    decomp_50["intact_I_rec_UTOE_Gap"] += 1
                            elif is_strict[i]:
                                decomp_50["strict_I"] += 1
                                if fst >= 0 and ivrd < 0:
                                    decomp_50["strict_fst_pos_ivrd_neg"] += 1
                                if utoe_pred[i] == yi:
                                    decomp_50["strict_I_rec_UTOE"] += 1
                                if gap_pred[i] == yi:
                                    decomp_50["strict_I_rec_UTOE_Gap"] += 1

                for m in methods:
                    acc_store[r][m].append(float(np.mean(draw_acc[m])))
                    brier_store[r][m].append(float(np.mean(draw_brier[m])))

    summary = {
        "dataset": name,
        "num_samples": int(len(Y)),
        "num_views": V,
        "num_classes": int(num_classes),
        "seeds": list(seeds),
        "elapsed_sec": round(time.time() - t0, 1),
        "decomposition_r50": decomp_50,
        "rates": {},
    }
    for r in noise_rates:
        summary["rates"][str(r)] = {}
        for m in methods:
            arr = np.array(acc_store[r][m])
            barr = np.array(brier_store[r][m])
            summary["rates"][str(r)][m] = {
                "acc_mean": float(arr.mean()),
                "acc_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "brier_mean": float(barr.mean()),
                "per_seed_acc": [float(x) for x in arr],
            }
    print(f"[{name}] done in {summary['elapsed_sec']}s | V={V}, C={num_classes}, N={len(Y)}")
    for r in [0.0, 0.5, 1.0]:
        row = summary["rates"][str(r)]
        print(
            f"  r={r:.2f}: U={row['Uniform']['acc_mean']:.2f} | N={row['Native']['acc_mean']:.2f} | "
            f"TopK-H={row['TopK-Hard']['acc_mean']:.2f} | Shr={row['Shrink-0.5']['acc_mean']:.2f} | "
            f"UTOE={row['UTOE']['acc_mean']:.2f} | UTOE-Gap={row['UTOE-Gap-0.8']['acc_mean']:.2f}"
        )
    print(f"  r=0.50 decomp: {decomp_50}")
    return summary


def main():
    datasets = ["Caltech-5V", "LandUse_21", "Scene15", "CCV", "NUSWIDEOBJ"]
    all_out = {}
    for ds in datasets:
        all_out[ds] = train_and_eval_dataset(ds, seeds=(0, 1, 2, 3, 4), epochs=150)
        # Incremental save
        with open(OUT_DIR / "exp3_multidataset_bml.json", "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)
    print("ALL 5 DATASETS COMPLETE.")


if __name__ == "__main__":
    main()
