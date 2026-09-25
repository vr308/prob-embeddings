"""
Z-space probe: does the GPLVM's learned mu (Q-D per layer) preserve the
per-layer ID/OOD location signal found in raw ViT-DINO embeddings?

Uses the trained checkpoint (saved_models/correlated_prob_embeddings.pt) --
no retraining. For each layer:
  - Mahalanobis^2 distance of mu_test to the training set's mu_l distribution
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from gpytorch.likelihoods import GaussianLikelihood

from correlated_gplvm_run import CorrelatedGPLVM, LAYER_NAMES, get_probabilistic_embeddings
from load_data import load_test, TEST_DATA_PATH

BLUE, RED = "tab:blue", "tab:red"


def mahalanobis_sq(X_train, X_test):
    mean = X_train.mean(0)
    cov  = np.cov(X_train, rowvar=False) + 1e-6 * np.eye(X_train.shape[1])
    inv  = np.linalg.inv(cov)
    diff = X_test - mean
    return np.einsum("ni,ij,nj->n", diff, inv, diff)


def rank_auc(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-path", default="saved_models/correlated_prob_embeddings.pt")
    ap.add_argument("--test-data-path", default=TEST_DATA_PATH)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    hp   = ckpt["hparams"]

    mu_train = ckpt["mu"].numpy()        # (N_train, L, Q)
    N_train, L, Q = mu_train.shape
    print(f"Train mu: N={N_train}, L={L}, Q={Q}")

    Y_test, Y_test_norm, labels_t = load_test(args.test_data_path, LAYER_NAMES, ckpt["Y_mean"], ckpt["Y_std"])
    labels = labels_t.numpy()
    D = Y_test.shape[-1]
    id_mask, ood_mask = labels == 0, labels == 1

    # ── Rebuild model + load trained weights ────────────────────────────────
    model = CorrelatedGPLVM(
        n=N_train, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L, hidden_dim=hp["hidden_dim"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    likelihoods = [GaussianLikelihood(batch_shape=torch.Size([D])).to(device) for _ in range(L)]
    for lh, sd in zip(likelihoods, ckpt["likelihood_state_dicts"]):
        lh.load_state_dict(sd)

    _, _, mu_test, _ = get_probabilistic_embeddings(model, likelihoods, Y_test_norm.to(device))
    mu_test = mu_test.cpu().numpy()      # (N_test, L, Q)

    # ── Per-layer Mahalanobis^2 distance to the training mu_l distribution ──
    print("\n=== Per-layer Mahalanobis^2(mu_test, train mu_l) ===")
    maha = np.zeros((mu_test.shape[0], L))
    maha_aucs = []
    for l in range(L):
        maha[:, l] = mahalanobis_sq(mu_train[:, l, :], mu_test[:, l, :])
        auc = rank_auc(maha[:, l], labels)
        maha_aucs.append(auc)
        print(f"  {LAYER_NAMES[l]:>4} | ID  {maha[id_mask, l].mean():8.3f} ± {maha[id_mask, l].std():.3f} | "
              f"OOD {maha[ood_mask, l].mean():8.3f} ± {maha[ood_mask, l].std():.3f} | AUC = {auc:.3f}")

    total = maha.sum(axis=1)
    total_auc = rank_auc(total, labels)
    print("\n=== Summed Mahalanobis^2 over all layers ===")
    print(f"  ID  mean={total[id_mask].mean():.3f}  std={total[id_mask].std():.3f}")
    print(f"  OOD mean={total[ood_mask].mean():.3f}  std={total[ood_mask].std():.3f}")
    print(f"  AUC = {total_auc:.3f}")

    # ── Plots ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    ax = axes[0]
    ax.plot(range(1, L + 1), maha_aucs, marker="o", color="black")
    ax.axhline(0.5, color="grey", linestyle="--")
    ax.set_xlabel("Layer"); ax.set_ylabel("AUC"); ax.set_title("Per-layer Mahalanobis AUC")
    ax.set_ylim(0.3, 1.0)

    ax = axes[1]
    ax.hist(total[id_mask], bins=20, alpha=0.6, color=BLUE, label="ID", density=True)
    ax.hist(total[ood_mask], bins=20, alpha=0.6, color=RED, label="OOD", density=True)
    ax.set_xlabel("Summed Mahalanobis^2"); ax.set_title(f"Aggregate score (AUC={total_auc:.3f})"); ax.legend()

    plt.tight_layout()
    plt.savefig("plots/zspace_id_ood.png", dpi=150)
    print("\nSaved plots/zspace_id_ood.png")


if __name__ == "__main__":
    main()
