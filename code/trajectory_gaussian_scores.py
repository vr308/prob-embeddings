"""
Closed-form Gaussian models over layer trajectories (no encoder, no decoder).

Each image is a trajectory Y_n in R^{L x Q}: its layer embeddings centred on the
training layer means and projected to Q dims with PCA fitted on the 1k
reference set (no per-dimension z-scoring). Variants:

  mn_learnedK_Q{q}  matrix-normal vec(Y) ~ N(vec(M), Sigma (x) K), K (L x L) and
                    Sigma (Q x Q) by flip-flop MLE. Needs one PCA basis shared
                    by all layers, so ViT only (layers share the residual stream).
  mn_fixedSE_Q{q}   same, but K fixed to the GPLVM's SE prior (lengthscale 2,
                    jitter 1e-2), only Sigma fitted: eq. 6 on PCA coordinates.
  full_Q{q}         one Gaussian over the stacked L*Q vector (per-layer PCA),
                    Ledoit-Wolf covariance.
  indep_Q{q}        per-layer Gaussians (per-layer PCA, Ledoit-Wolf), summed:
                    the no-cross-layer-coupling control.

Score = squared Mahalanobis distance / 2 under the fitted Gaussian.
AUROC: each shifted set vs ImageNet val (50k). Writes only to a new directory.

    python trajectory_gaussian_scores.py --arch vit_dino
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

sys.path.insert(0, os.path.dirname(__file__))
from export_kl_scores import _build_datasets
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

EMB_DIR      = "/ewsc/ewsc/repu/embeddings_sana_protocol"
OUT_DIR      = "/ewsc/ewsc/repu/trajectory_gaussian"
BASELINE_DIR = "/ewsc/ewsc/repu/uncertainty_scores"
ARCH_FILE_KEY = {"resnet_simclr": "resnet50_simclr", "vit_dino": "vit_dino",
                 "resnet_dino": "resnet50_dino", "vit_aim": "vit_aim"}


def se_kernel(L, lengthscale=2.0, jitter=1e-2):
    idx = np.arange(1, L + 1, dtype=np.float64)
    return np.exp(-0.5 * (idx[:, None] - idx[None, :]) ** 2 / lengthscale ** 2) + jitter * np.eye(L)


def fit_matrix_normal(E, K_fixed=None, iters=100, ridge=1e-6):
    """E: (N, L, Q) centred trajectories -> (K, Sigma) with trace(K) = L."""
    N, L, Q = E.shape
    K = np.eye(L) if K_fixed is None else K_fixed
    for _ in range(iters):
        Ki = np.linalg.inv(K)
        S = np.einsum("nlq,lm,nmr->qr", E, Ki, E) / (N * L)
        S += ridge * np.trace(S) / Q * np.eye(Q)
        if K_fixed is not None:
            break
        Si = np.linalg.inv(S)
        K_new = np.einsum("nlq,qr,nmr->lm", E, Si, E) / (N * Q)
        K_new += ridge * np.trace(K_new) / L * np.eye(L)
        K_new *= L / np.trace(K_new)
        done = np.abs(K_new - K).max() < 1e-8
        K = K_new
        if done:
            break
    return K, S


def mn_score(E, K, S):
    Ki, Si = np.linalg.inv(K), np.linalg.inv(S)
    return 0.5 * np.einsum("nlq,lm,qr,nmr->n", E, Ki, Si, E, optimize=True)


def maha_score(X, prec):
    return 0.5 * np.einsum("ni,ij,nj->n", X, prec, X, optimize=True)


class TrajectoryModels:
    def __init__(self, train_layers, arch, qs):
        """train_layers: list of L (N, D_l) float64 arrays."""
        self.L = len(train_layers)
        self.means = [t.mean(0) for t in train_layers]
        cen = [t - m for t, m in zip(train_layers, self.means)]
        self.qs = qs
        qmax = max(qs)
        # Per-layer PCA bases (top qmax right singular vectors).
        self.P_layer = [np.linalg.svd(c, full_matrices=False)[2][:qmax].T for c in cen]
        # Shared basis across layers (only meaningful when layers share a space).
        self.shared = arch == "vit_dino"
        if self.shared:
            pooled = np.concatenate(cen, 0)
            self.P_shared = np.linalg.svd(pooled, full_matrices=False)[2][:qmax].T

        self.models = {}
        for q in qs:
            Yl = self._per_layer(cen, q)                          # (N, L, q)
            self.models[f"full_Q{q}"] = np.linalg.inv(
                LedoitWolf().fit(Yl.reshape(len(Yl), -1)).covariance_)
            self.models[f"indep_Q{q}"] = [np.linalg.inv(LedoitWolf().fit(Yl[:, l]).covariance_)
                                          for l in range(self.L)]
            if self.shared:
                Ys = self._shared(cen, q)
                self.models[f"mn_learnedK_Q{q}"] = fit_matrix_normal(Ys)
                self.models[f"mn_fixedSE_Q{q}"] = fit_matrix_normal(Ys, K_fixed=se_kernel(self.L))

    def _per_layer(self, cen, q):
        return np.stack([c @ P[:, :q] for c, P in zip(cen, self.P_layer)], 1)

    def _shared(self, cen, q):
        return np.stack([c @ self.P_shared[:, :q] for c in cen], 1)

    def score(self, layers):
        cen = [t - m for t, m in zip(layers, self.means)]
        out = {}
        for q in self.qs:
            Yl = self._per_layer(cen, q)
            out[f"full_Q{q}"] = maha_score(Yl.reshape(len(Yl), -1), self.models[f"full_Q{q}"])
            out[f"indep_Q{q}"] = sum(maha_score(Yl[:, l], P)
                                     for l, P in enumerate(self.models[f"indep_Q{q}"]))
            if self.shared:
                Ys = self._shared(cen, q)
                for key in (f"mn_learnedK_Q{q}", f"mn_fixedSE_Q{q}"):
                    out[key] = mn_score(Ys, *self.models[key])
        return out


def load_layers(path, layer_names):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return [payload["layer_embeddings"][l].double().numpy() for l in layer_names]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=list(ARCH_FILE_KEY))
    p.add_argument("--qs", default="10,20,50")
    p.add_argument("--emb-dir", default=EMB_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    args = p.parse_args()
    if os.path.realpath(args.out_dir).startswith(os.path.realpath(BASELINE_DIR)):
        raise ValueError("refusing to write into the baseline uncertainty_scores directory")
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, f"summary_{args.arch}.csv")
    scores_path = os.path.join(args.out_dir, f"scores_{args.arch}.npz")
    for path in (summary_path, scores_path):
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; refusing to overwrite")

    qs = [int(q) for q in args.qs.split(",")]
    train_path = get_arch_manifest(args.arch)["train"]
    layer_names = get_layer_names(train_path)
    tm = TrajectoryModels(load_layers(train_path, layer_names), args.arch, qs)
    print(f"{args.arch}: layers={layer_names}  variants={list(tm.models)}", flush=True)
    for q in qs:
        if f"mn_learnedK_Q{q}" in tm.models:
            K = tm.models[f"mn_learnedK_Q{q}"][0]
            d = np.sqrt(np.diag(K))
            print(f"  learned K (Q={q}) corr, adjacent layers:",
                  np.round([K[i, i + 1] / (d[i] * d[i + 1]) for i in range(tm.L - 1)], 2).tolist())

    scores = {}
    for label, path in _build_datasets(ARCH_FILE_KEY[args.arch], args.emb_dir):
        if not os.path.exists(path):
            print(f"  [skip] {label}")
            continue
        scores[label] = {k: v.astype(np.float32) for k, v in tm.score(load_layers(path, layer_names)).items()}
        print(f"  scored {label} (n={len(next(iter(scores[label].values())))})", flush=True)

    np.savez_compressed(scores_path, **{f"{ds}__{v}": s for ds, d in scores.items() for v, s in d.items()})

    baseline = {}
    base_path = os.path.join(BASELINE_DIR, f"kl_summary_{args.arch}.csv")
    if os.path.exists(base_path):
        with open(base_path) as f:
            baseline = {r["dataset"]: r["auroc"] for r in csv.DictReader(f)}
    variants = list(tm.models)
    id_scores = scores["imagenet_val"]
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n_samples", "baseline_auroc"] + variants)
        for ds, d in scores.items():
            if ds == "imagenet_val":
                continue
            w.writerow([ds, len(d[variants[0]]), baseline.get(ds, "")]
                       + [f"{auroc(d[v], id_scores[v]):.4f}" for v in variants])
    print(f"Saved {summary_path}\nSaved {scores_path}")


if __name__ == "__main__":
    main()
