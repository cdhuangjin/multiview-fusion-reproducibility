"""
Experiment 4 (Cross-Architecture Generalization: Evidential/TMC Reliability Estimator)
and Experiment 5 (Training-Time Intact-View Variance Regularization: BML-Eq).
"""
import json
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

from run_exp3_multidataset import DATA_DIR, OUT_DIR, load_raw_dataset, inject_nc, set_seed, MultiViewBML, evaluate_readouts, softmax_np


class EvidentialMultiViewNet(nn.Module):
    """TMC-style Evidential Multi-View Classifier (Han et al., ICLR 2021)."""
    def __init__(self, dims_list, num_classes, feat_dim=128):
        super().__init__()
        self.num_views = len(dims_list)
        self.num_classes = num_classes
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.5),
                nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.5),
                nn.Linear(512, feat_dim), nn.ReLU(inplace=True),
                nn.Linear(feat_dim, num_classes),
            )
            for d in dims_list
        ])

    def forward(self, views):
        evidences = []
        for i, v in enumerate(views):
            evidences.append(F.softplus(self.encoders[i](v)))
        return evidences  # list of [B, C]


def edl_digamma_loss(evidence, target, num_classes, epoch, annealing_step=50):
    alpha = evidence + 1.0
    S = torch.sum(alpha, dim=1, keepdim=True)
    y_oh = F.one_hot(target, num_classes).float()
    A = torch.sum(y_oh * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
    # KL divergence to uniform Dirichlet
    alp_tilde = y_oh + (1.0 - y_oh) * alpha
    S_tilde = torch.sum(alp_tilde, dim=1, keepdim=True)
    K = float(num_classes)
    kl = (
        torch.lgamma(S_tilde) - torch.lgamma(torch.tensor(K, device=alpha.device))
        - torch.sum(torch.lgamma(alp_tilde), dim=1, keepdim=True)
        + torch.sum((alp_tilde - 1.0) * (torch.digamma(alp_tilde) - torch.digamma(S_tilde)), dim=1, keepdim=True)
    )
    anneal = min(1.0, float(epoch) / float(annealing_step))
    return torch.mean(A + anneal * kl)


def ds_combine_two(alpha1, alpha2):
    """Dempster-Shafer combination of two Dirichlet parameter tensors [N, C]."""
    C = alpha1.shape[1]
    S1 = np.sum(alpha1, axis=1, keepdims=True)
    S2 = np.sum(alpha2, axis=1, keepdims=True)
    b1 = (alpha1 - 1.0) / S1
    b2 = (alpha2 - 1.0) / S2
    u1 = C / S1
    u2 = C / S2
    # Conflict C_conf = sum_{i != j} b1_i b2_j = sum(b1)*sum(b2) - sum(b1*b2)
    bb_dot = np.sum(b1 * b2, axis=1, keepdims=True)
    conflict = np.sum(b1, axis=1, keepdims=True) * np.sum(b2, axis=1, keepdims=True) - bb_dot
    denom = np.maximum(1.0 - conflict, 1e-12)
    b = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    u = (u1 * u2) / denom
    S = C / np.maximum(u, 1e-12)
    return b * S + 1.0


def eval_tmc_readouts(evidences_np, y):
    # evidences_np: [N, V, C]
    N, V, C = evidences_np.shape
    k = (V + 1) // 2
    alphas = evidences_np + 1.0
    S = np.sum(alphas, axis=-1)  # [N, V]
    u = C / S                    # uncertainty in (0, 1]
    rel = 1.0 - u                # belief mass reliability in [0, 1)
    # Per-view expected probability p_v = alpha_v / S_v
    probs = alphas / S[:, :, None]

    # 1. Standard DS combination
    fused_a = alphas[:, 0, :]
    for v in range(1, V):
        fused_a = ds_combine_two(fused_a, alphas[:, v, :])
    pred_ds = (fused_a - 1.0).argmax(axis=1)

    # 2. Reliability-weighted combinations on log-evidence / expected probability
    # Use log(probs + 1e-12) or beliefs b_v = e_v / S_v
    beliefs = evidences_np / S[:, :, None]
    sa = np.sort(rel, axis=1)
    cv = sa[:, V - k : V - k + 1]

    w_map = {
        "TMC-Uniform": np.full((N, V), 1.0 / V),
        "TMC-RelWt": rel / np.maximum(rel.sum(axis=1, keepdims=True), 1e-12),
        "TMC-UTOE": np.minimum(rel, cv),
        "TMC-UTOE-Gap-0.8": np.where(rel >= 0.8 * cv, cv, rel),
    }
    res = {"TMC-DS": float((pred_ds == y).mean() * 100.0)}
    for name, w in w_map.items():
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        pred = np.sum(w[:, :, None] * probs, axis=1).argmax(axis=1)
        res[name] = float((pred == y).mean() * 100.0)
    return res


def run_exp4_tmc(datasets=("100Leaves", "handwritten", "Caltech-5V", "LandUse_21", "Scene15", "CCV"), seeds=(0, 1, 2)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ds in datasets:
        t0 = time.time()
        X_raw, Y, num_classes = load_raw_dataset(ds)
        dims_list = [x.shape[1] for x in X_raw]
        V = len(dims_list)
        rates = [0.0, 0.50, 1.0]
        methods = ["TMC-DS", "TMC-Uniform", "TMC-RelWt", "TMC-UTOE", "TMC-UTOE-Gap-0.8"]
        store = {r: {m: [] for m in methods} for r in rates}

        for seed in seeds:
            set_seed(seed)
            tr_idx, te_idx = train_test_split(np.arange(len(Y)), test_size=0.2, stratify=Y, random_state=seed)
            X_tr, X_te = [], []
            for v in range(V):
                sc = MinMaxScaler()
                X_tr.append(sc.fit_transform(X_raw[v][tr_idx]).astype(np.float32))
                X_te.append(sc.transform(X_raw[v][te_idx]).astype(np.float32))
            y_tr, y_te = Y[tr_idx], Y[te_idx]

            model = EvidentialMultiViewNet(dims_list, num_classes).to(device)
            opt = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-6)
            bs = 512
            n_tr = len(y_tr)
            for ep in range(120):
                model.train()
                perm = np.random.default_rng(seed * 1000 + ep).permutation(n_tr)
                for st in range(0, n_tr, bs):
                    bidx = perm[st : st + bs]
                    if len(bidx) < 2:
                        continue
                    vb = [torch.from_numpy(X_tr[v][bidx]).to(device) for v in range(V)]
                    yb = torch.from_numpy(y_tr[bidx]).to(device)
                    evs = model(vb)
                    loss = sum(edl_digamma_loss(ev, yb, num_classes, ep) for ev in evs) / V
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                for r in rates:
                    n_draws = 1 if r == 0.0 else 5
                    d_acc = {m: [] for m in methods}
                    for d in range(n_draws):
                        rng_te = np.random.default_rng(seed * 1000 + int(r * 100) * 10 + d)
                        nd, nl, _, _ = inject_nc(X_te, y_te, r, rng_te)
                        all_ev = []
                        for st in range(0, len(y_te), bs):
                            vb = [torch.from_numpy(nd[v][st : st + bs]).to(device) for v in range(V)]
                            evs = model(vb)
                            all_ev.append(torch.stack(evs, dim=1).cpu().numpy())
                        evs_np = np.concatenate(all_ev, axis=0).astype(np.float64)
                        res = eval_tmc_readouts(evs_np, nl)
                        for m in methods:
                            d_acc[m].append(res[m])
                    for m in methods:
                        store[r][m].append(float(np.mean(d_acc[m])))

        out[ds] = {
            "elapsed_sec": round(time.time() - t0, 1),
            "rates": {
                str(r): {m: {"mean": float(np.mean(store[r][m])), "std": float(np.std(store[r][m], ddof=1))} for m in methods}
                for r in rates
            },
        }
        r50 = out[ds]["rates"]["0.5"]
        print(
            f"[TMC {ds}] r=0.50: DS={r50['TMC-DS']['mean']:.2f} | Unif={r50['TMC-Uniform']['mean']:.2f} | "
            f"RelWt={r50['TMC-RelWt']['mean']:.2f} | UTOE={r50['TMC-UTOE']['mean']:.2f} | UTOE-Gap={r50['TMC-UTOE-Gap-0.8']['mean']:.2f}"
        )
    with open(OUT_DIR / "exp4_tmc_cross_architecture.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_exp5_bmleq(datasets=("100Leaves", "handwritten", "Caltech-5V", "LandUse_21", "Scene15", "CCV"), seeds=(0, 1, 2), lam_eq=1.0):
    """Compare BML (lam_eq=0) vs BML-Eq (intact-view variance penalty lam_eq>0) with Native & UTOE readouts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    rates = [0.0, 0.50, 1.0]
    for ds in datasets:
        t0 = time.time()
        X_raw, Y, num_classes = load_raw_dataset(ds)
        dims_list = [x.shape[1] for x in X_raw]
        V = len(dims_list)
        variants = ["BML_Native", "BML_UTOE", "BML_UTOE_Gap", "BMLEq_Native", "BMLEq_UTOE", "BMLEq_UTOE_Gap"]
        store = {r: {k: [] for k in variants} for r in rates}

        for seed in seeds:
            set_seed(seed)
            tr_idx, te_idx = train_test_split(np.arange(len(Y)), test_size=0.2, stratify=Y, random_state=seed)
            X_tr, X_te = [], []
            for v in range(V):
                sc = MinMaxScaler()
                X_tr.append(sc.fit_transform(X_raw[v][tr_idx]).astype(np.float32))
                X_te.append(sc.transform(X_raw[v][te_idx]).astype(np.float32))
            y_tr, y_te = Y[tr_idx], Y[te_idx]

            for tag, leq in [("BML", 0.0), ("BMLEq", lam_eq)]:
                set_seed(seed)
                model = MultiViewBML(dims_list, num_classes).to(device)
                opt = optim.Adam(model.parameters(), lr=0.002)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=1e-8)
                ce = nn.CrossEntropyLoss()
                bs = 2048
                n_tr = len(y_tr)
                for ep in range(150):
                    model.train()
                    rng_ep = np.random.default_rng(seed * 10000 + ep)
                    nd, nl, ci, _ = inject_nc(X_tr, y_tr, 0.5, rng_ep)
                    perm = rng_ep.permutation(n_tr)
                    for st in range(0, n_tr, bs):
                        bidx = perm[st : st + bs]
                        if len(bidx) < 2:
                            continue
                        vb = [torch.from_numpy(nd[v][bidx]).to(device) for v in range(V)]
                        yb = torch.from_numpy(nl[bidx]).to(device)
                        cb = torch.from_numpy(ci[bidx]).float().to(device)
                        _, fused, alpha = model(vb)
                        loss = ce(fused, yb) + F.binary_cross_entropy(alpha, cb)
                        if leq > 0.0:
                            # Intact-view variance penalty per sample
                            cnt = cb.sum(dim=1, keepdim=True).clamp_min(1.0)
                            mean_i = (alpha * cb).sum(dim=1, keepdim=True) / cnt
                            var_i = (((alpha - mean_i) ** 2) * cb).sum(dim=1) / cnt.squeeze(1)
                            # Only average over samples with >=2 intact views
                            valid_s = (cb.sum(dim=1) >= 2).float()
                            loss_eq = (var_i * valid_s).sum() / valid_s.sum().clamp_min(1.0)
                            loss = loss + leq * loss_eq
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    sched.step()

                model.eval()
                with torch.no_grad():
                    for r in rates:
                        n_draws = 1 if r == 0.0 else 5
                        d_acc = {"Native": [], "UTOE": [], "UTOE-Gap-0.8": []}
                        for d in range(n_draws):
                            rng_te = np.random.default_rng(seed * 1000 + int(r * 100) * 10 + d)
                            nd, nl, _, _ = inject_nc(X_te, y_te, r, rng_te)
                            all_lg, all_al = [], []
                            for st in range(0, len(y_te), bs):
                                vb = [torch.from_numpy(nd[v][st : st + bs]).to(device) for v in range(V)]
                                lg_s, _, al = model(vb)
                                all_lg.append(lg_s.cpu().numpy())
                                all_al.append(al.cpu().numpy())
                            res = evaluate_readouts(np.concatenate(all_lg, 0).astype(np.float64), np.concatenate(all_al, 0).astype(np.float64), nl)
                            for m in d_acc:
                                d_acc[m].append(res[m][0])
                        store[r][f"{tag}_Native"].append(float(np.mean(d_acc["Native"])))
                        store[r][f"{tag}_UTOE"].append(float(np.mean(d_acc["UTOE"])))
                        store[r][f"{tag}_UTOE_Gap"].append(float(np.mean(d_acc["UTOE-Gap-0.8"])))

        out[ds] = {
            "elapsed_sec": round(time.time() - t0, 1),
            "lam_eq": lam_eq,
            "rates": {
                str(r): {k: {"mean": float(np.mean(store[r][k])), "std": float(np.std(store[r][k], ddof=1))} for k in variants}
                for r in rates
            },
        }
        r50 = out[ds]["rates"]["0.5"]
        print(
            f"[BML-Eq {ds}] r=0.50: BML-Nat={r50['BML_Native']['mean']:.2f} | BML-UTOE={r50['BML_UTOE']['mean']:.2f} | "
            f"BMLEq-Nat={r50['BMLEq_Native']['mean']:.2f} | BMLEq-UTOE={r50['BMLEq_UTOE']['mean']:.2f}"
        )
    with open(OUT_DIR / "exp5_bmleq_training_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    print("=== RUNNING EXP 4 (TMC Cross-Architecture) ===")
    run_exp4_tmc()
    print("\n=== RUNNING EXP 5 (BML-Eq Training Regularization) ===")
    run_exp5_bmleq()
    print("\nEXP 4 & EXP 5 COMPLETE.")
