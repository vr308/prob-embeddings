"""
Per-layer evidence over semantic (cluster) components, as an ambiguity term.

Components: G clusters found by k-means on the reference trajectories (GCCA
space, Q = 10, whitened by the matrix-normal Sigma^{-1/2}, all layers stacked),
so every cluster g has one mean per layer, mu_l^(g), and the labels agree
across layers. Each layer also gets a tied within-cluster covariance C_l.

Per-layer evidence uses positions (not innovations):
    e_l^(g)(Y) = log pi_g - 0.5 (y_l - mu_l^(g))^T C_l^{-1} (y_l - mu_l^(g))
Per-layer membership r_l = softmax_g e_l^(g), each layer on its own.

Scores (higher = more ambiguous):
  mean_entropy   mean_l H(r_l)
  last_entropy   H(r_L)
  late_entropy   mean of H(r_l) over the last third of layers
  layer_js       H(mean_l r_l) - mean_l H(r_l)   (disagreement between layers)
  lead_changes   fraction of consecutive layers whose leading cluster differs
  joint_entropy  H(softmax_g sum_l e_l^(g))      (layers combined)
  conflict       top-2 joint clusters a, b; delta_l = e_l^(a) - e_l^(b);
                 min(sum_l delta_l^+, sum_l delta_l^-)

Fitted on the 1k reference set only. G in {10, 20, 50}.
AUROC: VisAlign label 1 vs 0; control: ImageNet-D vs 5,000 ImageNet-val images.
"""
import os
import sys

import numpy as np
import torch
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from depth_switching_scores import ENC, Q, N_VAL, traj
from load_data import get_layer_names
from summarise_kl_scores import auroc

GS = (10, 20, 50)


def kmeans(X, G, seed, iters=100):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, G):                                   # k-means++
        d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(C)
    for _ in range(iters):
        z = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([X[z == g].mean(0) if np.any(z == g) else C[g] for g in range(G)])
        if np.allclose(newC, C):
            break
        C = newC
    return z, ((X - C[z]) ** 2).sum()


def fit_clusters(Wr, G):
    N, L, Qd = Wr.shape
    X = Wr.reshape(N, -1)
    z = min((kmeans(X, G, s) for s in range(10)), key=lambda t: t[1])[0]
    G = len(np.unique(z))
    z = np.unique(z, return_inverse=True)[1]
    pi = np.bincount(z, minlength=G) / N
    mu = np.stack([Wr[z == g].mean(0) for g in range(G)])          # (G, L, Q)
    R = Wr - mu[z]
    Cinv = np.stack([np.linalg.inv(R[:, l].T @ R[:, l] / (N - G) + 1e-6 * np.eye(Qd)) for l in range(L)])
    return np.log(pi), mu, Cinv


def H(logp, axis):
    return -(np.exp(logp) * logp).sum(axis)


def scores(Wt, logpi, mu, Cinv):
    D = Wt[:, None] - mu[None]                                     # (T, G, L, Q)
    e = logpi[None, :, None] - 0.5 * np.einsum("tglq,lqr,tglr->tgl", D, Cinv, D)
    logr = e - logsumexp(e, axis=1, keepdims=True)                 # per layer
    T, G, L = e.shape
    Hl = H(logr, 1)                                                # (T, L)
    rbar = np.exp(logr).mean(2)
    js = -(rbar * np.log(rbar + 1e-300)).sum(1) - Hl.mean(1)
    lead = logr.argmax(1)
    joint = e.sum(2) - (L - 1) * logpi[None]                       # prior counted once
    logj = joint - logsumexp(joint, axis=1, keepdims=True)
    top = np.argsort(-logj, axis=1)[:, :2]
    idx = np.arange(T)
    delta = e[idx, top[:, 0]] - e[idx, top[:, 1]]
    return {"mean_entropy": Hl.mean(1),
            "last_entropy": Hl[:, -1],
            "late_entropy": Hl[:, -max(1, L // 3):].mean(1),
            "layer_js": js,
            "lead_changes": (lead[:, 1:] != lead[:, :-1]).mean(1),
            "joint_entropy": H(logj, 1),
            "conflict": np.minimum(np.clip(delta, 0, None).sum(1), np.clip(-delta, 0, None).sum(1))}


def main():
    for arch, (ref_path, va_path, dpath) in ENC.items():
        ln = get_layer_names(ref_path)
        train = [torch.load(ref_path, map_location="cpu", weights_only=False)["layer_embeddings"][l].double().numpy()
                 for l in ln]
        means = [t.mean(0) for t in train]
        cen = [t - m for t, m in zip(train, means)]
        al = Aligner("gcca", cen, Q)
        Yr = al(cen)
        K, S = fit_mn(Yr)
        w, U = np.linalg.eigh(S)
        Sih = U @ np.diag(w ** -0.5) @ U.T
        W = lambda Y: Y @ Sih

        Yv, lab = traj(va_path, ln, means, al)
        lab = lab.numpy()
        n_val = torch.load(dpath("imagenet_val"), map_location="cpu", weights_only=False,
                           mmap=True)["layer_embeddings"][ln[0]].shape[0]
        idx = np.sort(np.random.default_rng(0).choice(n_val, N_VAL, replace=False))
        Wval = W(traj(dpath("imagenet_val"), ln, means, al, idx)[0])
        Wd = {s: W(traj(dpath(f"imagenetd_{s}"), ln, means, al)[0]) for s in ("background", "material", "texture")}
        print(f"\n{arch}: L={len(ln)}", flush=True)
        for G in GS:
            m = fit_clusters(W(Yr), G)
            sv = scores(W(Yv), *m)
            s_val = scores(Wval, *m)
            print(f"  G={G:<3} VisAlign:   " + " | ".join(f"{k} {auroc(v[lab == 1], v[lab == 0]):.3f}"
                                                     for k, v in sv.items()), flush=True)
            for sub, Wx in Wd.items():
                s_d = scores(Wx, *m)
                print(f"        IN-D {sub[:3]} vs val: " + " | ".join(f"{k} {auroc(s_d[k], s_val[k]):.3f}"
                                                                   for k in s_d), flush=True)


if __name__ == "__main__":
    main()
