"""
Membership switching across depth, with the reference trajectories as mixture
components (option 1: a kernel density over the reference set).

Model: p(Y) = (1/N) sum_n MN(Y; Y_n, h^2 K, Sigma), where Y_n are the N = 1000
reference trajectories (GCCA space, Q = 10) and K, Sigma come from the existing
single matrix-normal fit. Only the bandwidth h is chosen, by leave-one-out
likelihood on the reference set.

Per-layer evidence for component n uses innovations (the part of layer l not
predicted from layers < l under K). With W(Y) = diag(1/sqrt(v)) B Y Sigma^{-1/2}
(B the innovation map), e_l^(n)(Y) = -0.5 ||W(Y)_l - W(Y_n)_l||^2 / h^2.
Belief after layer l: r^(l) = softmax_n( sum_{j<=l} e_j^(n) ).

Scores (higher = more ambiguous):
  conflict      top-2 final components a, b; delta_l = e_l^(a) - e_l^(b);
                min( sum_l delta_l^+ , sum_l delta_l^- )      [primary]
  belief_change sum_{l>=2} KL( r^(l) || r^(l-1) )
  late_switch   last layer at which the leading component changes (as fraction of L)
  final_entropy H( r^(L) )
  kde_nll       -log p(Y) under the kernel density (a shift score, for reference)

AUROC: VisAlign label 1 vs 0; control: ImageNet-D vs 5,000 ImageNet-val images.
"""
import os
import sys

import numpy as np
import torch
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from load_data import get_layer_names
from summarise_kl_scores import auroc

R = "/ewsc/ewsc/repu"
P = f"{R}/embeddings_sana_protocol"
ENC = {
    "vit_dino": (f"{R}/reference_embeddings_vit_dino_imagenet.pt", f"{R}/reference_embeddings_vit_dino_visalign.pt",
                 lambda d: f"{P}/reference_embeddings_vit_dino_{d}.pt"),
    "resnet_simclr": (f"{R}/reference_embeddings_resnet50_simclr.pt", f"{R}/reference_embeddings_resnet50_simclr_test.pt",
                      lambda d: f"{P}/reference_embeddings_resnet50_simclr_{d}.pt"),
    "resnet_dino": (f"{R}/reference_embeddings_resnet50_dino.pt", f"{R}/reference_embeddings_resnet50_dino_test.pt",
                    lambda d: f"{P}/reference_embeddings_resnet50_dino_{d}.pt"),
    "vit_aim": (f"{R}/reference_embeddings_vit_aim_imagenet.pt", f"{R}/reference_embeddings_vit_aim_visalign.pt",
                lambda d: f"{R}/reference_embeddings_vit_aim_{d}.pt"),
}
Q, N_VAL = 10, 5000


def innovation_whitener(K, S):
    """Return f(Y) -> W(Y) (..., L, Q) with per-layer innovations whitened."""
    L = K.shape[0]
    B = np.eye(L)
    v = np.empty(L)
    v[0] = K[0, 0]
    for l in range(1, L):
        A = K[l, :l] @ np.linalg.inv(K[:l, :l])
        B[l, :l] = -A
        v[l] = K[l, l] - A @ K[:l, l]
    w, U = np.linalg.eigh(S)
    S_inv_half = U @ np.diag(w ** -0.5) @ U.T
    return lambda Y: np.einsum("lm,nmq,qr->nlr", B, Y, S_inv_half) / np.sqrt(v)[None, :, None]


def layer_sqdist(Wt, Wr):
    """(T, L, Q), (N, L, Q) -> (T, N, L) squared distances per layer."""
    return ((Wt ** 2).sum(-1)[:, None, :] + (Wr ** 2).sum(-1)[None, :, :]
            - 2 * np.einsum("tlq,nlq->tnl", Wt, Wr))


def choose_bandwidth(Wr, LQ):
    d2 = layer_sqdist(Wr, Wr).sum(-1)
    np.fill_diagonal(d2, np.inf)
    best = None
    for h in np.exp(np.linspace(np.log(0.05), np.log(1.5), 60)):
        loo = np.mean(logsumexp(-0.5 * d2 / h ** 2, axis=1)) - LQ * np.log(h)
        if best is None or loo > best[1]:
            best = (h, loo)
    return best[0]


def scores(Wt, Wr, h, chunk=500):
    out = {k: [] for k in ("conflict", "belief_change", "late_switch", "final_entropy", "kde_nll")}
    for s in range(0, len(Wt), chunk):
        e = -0.5 * layer_sqdist(Wt[s:s + chunk], Wr) / h ** 2          # (T, N, L)
        c = np.cumsum(e, axis=2)
        logr = c - logsumexp(c, axis=1, keepdims=True)                 # (T, N, L)
        r = np.exp(logr)
        T, N, L = e.shape
        kl = (r[:, :, 1:] * (logr[:, :, 1:] - logr[:, :, :-1])).sum(1).sum(1)
        top = np.argsort(-logr[:, :, -1], axis=1)[:, :2]
        idx = np.arange(T)
        delta = e[idx, top[:, 0], :] - e[idx, top[:, 1], :]
        conflict = np.minimum(np.clip(delta, 0, None).sum(1), np.clip(-delta, 0, None).sum(1))
        lead = logr.argmax(1)                                           # (T, L)
        changes = lead[:, 1:] != lead[:, :-1]
        last = np.where(changes.any(1), L - 1 - np.argmax(changes[:, ::-1], axis=1), 0) / (L - 1)
        out["conflict"].append(conflict)
        out["belief_change"].append(kl)
        out["late_switch"].append(last)
        out["final_entropy"].append(-(r[:, :, -1] * logr[:, :, -1]).sum(1))
        out["kde_nll"].append(-logsumexp(c[:, :, -1], axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}


def traj(path, ln, means, al, idx=None):
    p = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    layers = [p["layer_embeddings"][l] for l in ln]
    if idx is not None:
        layers = [t[idx] for t in layers]
    return al([t.double().numpy() - m for t, m in zip(layers, means)]), p.get("labels")


def main():
    for arch, (ref_path, va_path, dpath) in ENC.items():
        ln = get_layer_names(ref_path)
        train = [t.double().numpy() for t in
                 [torch.load(ref_path, map_location="cpu", weights_only=False)["layer_embeddings"][l] for l in ln]]
        means = [t.mean(0) for t in train]
        cen = [t - m for t, m in zip(train, means)]
        al = Aligner("gcca", cen, Q)
        Yr = al(cen)
        K, S = fit_mn(Yr)
        W = innovation_whitener(K, S)
        Wr = W(Yr)
        h = choose_bandwidth(Wr, Yr.shape[1] * Q)

        Yv, lab = traj(va_path, ln, means, al)
        sv = scores(W(Yv), Wr, h)
        lab = lab.numpy()
        print(f"\n{arch}: L={len(ln)}, bandwidth h={h:.3f} (leave-one-out on reference set)", flush=True)
        print("  VisAlign AUROC: " + " | ".join(f"{k} {auroc(v[lab == 1], v[lab == 0]):.3f}" for k, v in sv.items()),
              flush=True)

        n_val = torch.load(dpath("imagenet_val"), map_location="cpu", weights_only=False, mmap=True)["layer_embeddings"][ln[0]].shape[0]
        idx = np.sort(np.random.default_rng(0).choice(n_val, N_VAL, replace=False))
        s_val = scores(W(traj(dpath("imagenet_val"), ln, means, al, idx)[0]), Wr, h)
        for sub in ("background", "material", "texture"):
            s_d = scores(W(traj(dpath(f"imagenetd_{sub}"), ln, means, al)[0]), Wr, h)
            print(f"  control ImageNet-D {sub:<10} vs val: " +
                  " | ".join(f"{k} {auroc(s_d[k], s_val[k]):.3f}" for k in s_d), flush=True)


if __name__ == "__main__":
    main()
