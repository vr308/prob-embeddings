"""
Matrix-normal (ICM, full B) and ICM with diagonal B on layer trajectories whose
layers are first mapped into ONE shared Q-dim coordinate system, so the models
apply to backbones with different per-layer widths (ResNet).

Alignments (all fitted on the 1k reference set; layers centred on training means,
no z-scoring):
  unaligned   per-layer PCA to Q, used as-is (control: column q differs per layer)
  procrustes  per-layer PCA to Q, each layer rotated (orthogonal Procrustes) onto
              the deepest layer's PCA coordinates using the reference images
  gcca        per-layer PCA to PRE_DIM, then ridge-regularised MAXVAR multiset
              CCA to Q shared canonical coordinates: y_l = x_l W_l
  shared      one PCA basis on all layers pooled (ViT only: same width per layer)

Models on Y_n in R^{L x Q}:
  mn          matrix-normal, K and Sigma by flip-flop MLE
  icmdiag     same with Sigma diagonal (shared depth kernel, independent features)

Writes AUROC summary (shift set vs ImageNet val) to a new CSV.

    python aligned_trajectory_scores.py --arch resnet_simclr
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from trajectory_gaussian_scores import load_layers, mn_score, EMB_DIR, ARCH_FILE_KEY
from export_kl_scores import _build_datasets
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

OUT_DIR = "/ewsc/ewsc/repu/trajectory_gaussian"
QS = [10, 20, 50]
PRE_DIM = 128      # per-layer PCA dim before GCCA
GCCA_RIDGE = 0.1   # ridge as a fraction of mean eigenvalue of X_l^T X_l


def pca_basis(X, q):
    return np.linalg.svd(X, full_matrices=False)[2][:q].T


def fit_mn(E, diag_sigma=False, iters=200, ridge=1e-6):
    """Flip-flop MLE for vec(Y) ~ N(0, Sigma (x) K); trace(K) = L."""
    N, L, Q = E.shape
    K = np.eye(L)
    for _ in range(iters):
        Ki = np.linalg.inv(K)
        S = np.einsum("nlq,lm,nmr->qr", E, Ki, E) / (N * L)
        S += ridge * np.trace(S) / Q * np.eye(Q)
        if diag_sigma:
            S = np.diag(np.diag(S))
        Si = np.linalg.inv(S)
        K_new = np.einsum("nlq,qr,nmr->lm", E, Si, E) / (N * Q)
        K_new += ridge * np.trace(K_new) / L * np.eye(L)
        K_new *= L / np.trace(K_new)
        done = np.abs(K_new - K).max() < 1e-9
        K = K_new
        if done:
            break
    return K, S


class Aligner:
    """Maps a list of centred layer arrays (N, D_l) to Y (N, L, q)."""
    def __init__(self, kind, cen, q):
        self.kind, self.q = kind, q
        L = len(cen)
        if kind == "shared":
            self.maps = [pca_basis(np.concatenate(cen, 0), q)] * L
        elif kind in ("unaligned", "procrustes"):
            P = [pca_basis(c, q) for c in cen]
            if kind == "procrustes":
                ref = cen[-1] @ P[-1]
                for l in range(L - 1):
                    U, _, Vt = np.linalg.svd((cen[l] @ P[l]).T @ ref)
                    P[l] = P[l] @ (U @ Vt)
            self.maps = P
        elif kind == "gcca":
            pre = [pca_basis(c, min(PRE_DIM, c.shape[1])) for c in cen]
            Xs = [c @ p for c, p in zip(cen, pre)]
            invs, M = [], 0
            for X in Xs:
                XtX = X.T @ X
                A = np.linalg.inv(XtX + GCCA_RIDGE * np.trace(XtX) / XtX.shape[0] * np.eye(XtX.shape[0]))
                invs.append(A)
                M = M + X @ A @ X.T
            w, V = np.linalg.eigh(M)
            G = V[:, ::-1][:, :q]
            self.maps = [p @ (A @ X.T @ G) for p, A, X in zip(pre, invs, Xs)]
        else:
            raise ValueError(kind)

    def __call__(self, cen):
        return np.stack([c @ m for c, m in zip(cen, self.maps)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCH_FILE_KEY))
    args = ap.parse_args()
    out = os.path.join(OUT_DIR, f"aligned_{args.arch}_summary.csv")
    if os.path.exists(out):
        raise FileExistsError(out)

    tp = get_arch_manifest(args.arch)["train"]
    ln = get_layer_names(tp)
    train = load_layers(tp, ln)
    means = [t.mean(0) for t in train]
    cen = [t - m for t, m in zip(train, means)]
    kinds = ["unaligned", "procrustes", "gcca"] + (["shared"] if args.arch == "vit_dino" else [])

    models = {}
    for kind in kinds:
        for q in QS:
            al = Aligner(kind, cen, q)
            Y = al(cen)
            for model in ("mn", "icmdiag"):
                K, S = fit_mn(Y, diag_sigma=(model == "icmdiag"))
                models[f"{model}_{kind}_Q{q}"] = (al, K, S)
                if model == "mn":
                    d = np.sqrt(np.diag(K))
                    adj = [K[i, i + 1] / (d[i] * d[i + 1]) for i in range(len(ln) - 1)]
                    print(f"  {kind:<10} Q={q:<3} adjacent-layer corr of K: {np.round(adj, 2).tolist()}", flush=True)

    scores = {}
    for lab, p in _build_datasets(ARCH_FILE_KEY[args.arch], EMB_DIR):
        if not os.path.exists(p):
            continue
        c = [t - m for t, m in zip(load_layers(p, ln), means)]
        proj = {}
        scores[lab] = {}
        for name, (al, K, S) in models.items():
            key = (al.kind, al.q)
            if key not in proj:
                proj[key] = al(c)
            scores[lab][name] = mn_score(proj[key], K, S)
        print(f"  scored {lab}", flush=True)

    idv = scores.pop("imagenet_val")
    with open(out, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "D_bg", "D_mat", "D_tex", "D_mean", "C_mean", "C_s1", "C_s3", "C_s5"])
        for v in models:
            D = [auroc(scores[d][v], idv[v]) for d in scores if d.startswith("imagenetd")]
            Cs = {s: [auroc(scores[d][v], idv[v]) for d in scores
                      if d.startswith("imagenetc") and d.endswith(f"_s{s}")] for s in (1, 3, 5)}
            Call = sum(Cs.values(), [])
            w.writerow([v] + [f"{x:.4f}" for x in (*D, np.mean(D), np.mean(Call),
                                                   *(np.mean(Cs[s]) for s in (1, 3, 5)))])
            print(f"{v:<26} D={D[0]:.3f}/{D[1]:.3f}/{D[2]:.3f} mean={np.mean(D):.3f} | C={np.mean(Call):.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
