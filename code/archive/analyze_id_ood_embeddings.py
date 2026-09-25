"""
Layer-by-layer linear separability of raw ViT-DINO embeddings: ID (clean
single-object) vs OOD (composite/blended) images from the 200-sample labeled
test set.

Per-layer centroid-direction probe (5-fold CV AUC). Of the checks tried here
(embedding norm, step size between layers, cross-layer variance, this probe),
only this one shows a real ID/OOD signal -- norm/step-size/cross-layer-var
are all within noise between the two groups.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

LAYER_NAMES = [f"l{i}" for i in range(1, 11)]


def load(test_data_path):
    payload = torch.load(test_data_path, map_location="cpu")
    Y = torch.stack(
        [payload["layer_embeddings"][l] for l in LAYER_NAMES], dim=1
    ).float()                                              # (N, L, D)
    labels = payload["labels"].numpy()
    return Y.numpy(), labels


def cv_auc_centroid(X, labels, n_folds=5, seed=0):
    """Centroid-direction probe with k-fold CV, returns mean/std AUC."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(labels))
    folds = np.array_split(idx, n_folds)
    aucs = []
    for k in range(n_folds):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        Xtr, ytr = X[train_idx], labels[train_idx]
        direction = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
        direction /= np.linalg.norm(direction) + 1e-12

        scores, ytest = X[test_idx] @ direction, labels[test_idx]
        pos, neg = scores[ytest == 1], scores[ytest == 0]
        auc = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
        aucs.append(auc)
    return np.mean(aucs), np.std(aucs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-data-path", default="/ewsc/ewsc/repu/reference_embeddings_vit_dino_test.pt")
    args = ap.parse_args()

    Y, labels = load(args.test_data_path)
    N, L, D = Y.shape
    print(f"N={N}, L={L}, D={D}, ID={(labels == 0).sum()}, OOD={(labels == 1).sum()}")

    print("\n=== Per-layer linear separability (centroid-direction probe, 5-fold CV AUC) ===")
    aucs = []
    for l in range(L):
        auc, std = cv_auc_centroid(Y[:, l, :], labels)
        aucs.append(auc)
        print(f"  {LAYER_NAMES[l]:>4} | AUC = {auc:.3f} ± {std:.3f}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(range(1, L + 1), aucs, marker="o", color="black")
    ax.axhline(0.5, color="grey", linestyle="--", label="chance")
    ax.set_xlabel("Layer"); ax.set_ylabel("AUC")
    ax.set_title("Linear ID/OOD separability per layer (raw embeddings)")
    ax.set_ylim(0.3, 1.0); ax.legend()
    plt.tight_layout()
    plt.savefig("plots/embedding_eda_id_ood.png", dpi=150)
    print("\nSaved plots/embedding_eda_id_ood.png")

    # ── Example heatmaps: one ID image, one OOD image, layers x dims ────────
    id_idx  = np.where(labels == 0)[0][0]
    ood_idx = np.where(labels == 1)[0][0]
    vmax = np.percentile(np.abs(Y[[id_idx, ood_idx]]), 99)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, idx, title in [(axes[0], id_idx, "ID example embedding"),
                            (axes[1], ood_idx, "OOD example embedding")]:
        im = ax.imshow(Y[idx], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_ylabel("Layer")
        ax.set_title(title)
        ax.set_yticks(range(L))
        ax.set_yticklabels(LAYER_NAMES)
    axes[-1].set_xlabel("Embedding dimension")
    fig.colorbar(im, ax=list(axes), shrink=0.8)
    plt.savefig("plots/embedding_heatmap_examples.png", dpi=150)
    print("Saved plots/embedding_heatmap_examples.png")


if __name__ == "__main__":
    main()
