"""
How well does the trained GPLVM reconstruct the ViT-DINO embeddings?

Per-layer R^2:
  - train (ID, transductive fit -- decoder was trained on this mu/Y pair)
  - test, split into ID and OOD (decoder is frozen, mu_test comes from the
    same encoder applied to held-out images)

Plus true-vs-reconstructed scatter plots per layer (train set) to see what
the R^2 numbers actually look like.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from gpytorch.likelihoods import GaussianLikelihood

from correlated_gplvm_run import CorrelatedGPLVM, LAYER_NAMES, get_probabilistic_embeddings
from load_data import load_raw, load_test, TRAIN_DATA_PATH, TEST_DATA_PATH


def r2_per_layer(gt, rec):
    """gt, rec: (N, L, D) -> (L,) R^2, averaged over D."""
    ss_res = ((gt - rec) ** 2).sum(axis=0)                       # (L, D)
    ss_tot = ((gt - gt.mean(axis=0)) ** 2).sum(axis=0)
    return (1 - ss_res / (ss_tot + 1e-8)).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-path", default="saved_models/correlated_prob_embeddings.pt")
    ap.add_argument("--train-data-path", default=TRAIN_DATA_PATH)
    ap.add_argument("--test-data-path", default=TEST_DATA_PATH)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    hp = ckpt["hparams"]
    Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]

    # ── Train set (in-sample reconstruction, already computed at train time) ──
    Y_train, _ = load_raw(args.train_data_path, LAYER_NAMES)
    N, L, D = Y_train.shape
    Y_train_norm = (Y_train - Y_mean) / Y_std
    mean_train = ckpt["mean"]  # (N, L, D)

    r2_train = r2_per_layer(Y_train_norm.numpy(), mean_train.numpy())

    # ── Test set (frozen-decoder reconstruction, ID vs OOD) ─────────────────
    Y_test, Y_test_norm, labels_t = load_test(args.test_data_path, LAYER_NAMES, Y_mean, Y_std)
    labels = labels_t.numpy()

    model = CorrelatedGPLVM(
        n=N, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L, hidden_dim=hp["hidden_dim"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    likelihoods = [GaussianLikelihood(batch_shape=torch.Size([D])).to(device) for _ in range(L)]
    for lh, sd in zip(likelihoods, ckpt["likelihood_state_dicts"]):
        lh.load_state_dict(sd)

    mean_test, _, _, _ = get_probabilistic_embeddings(model, likelihoods, Y_test_norm.to(device))
    mean_test = mean_test.cpu()

    r2_test_all = r2_per_layer(Y_test_norm.numpy(), mean_test.numpy())
    r2_test_id  = r2_per_layer(Y_test_norm[labels == 0].numpy(), mean_test[labels == 0].numpy())
    r2_test_ood = r2_per_layer(Y_test_norm[labels == 1].numpy(), mean_test[labels == 1].numpy())

    print(f"{'Layer':>6} | {'R2 train':>9} | {'R2 test(all)':>12} | {'R2 test(ID)':>11} | {'R2 test(OOD)':>12}")
    for l in range(L):
        print(f"{LAYER_NAMES[l]:>6} | {r2_train[l]:9.3f} | {r2_test_all[l]:12.3f} | {r2_test_id[l]:11.3f} | {r2_test_ood[l]:12.3f}")
    print(f"{'overall':>6} | {r2_train.mean():9.3f} | {r2_test_all.mean():12.3f} | {r2_test_id.mean():11.3f} | {r2_test_ood.mean():12.3f}")

    # ── Scatter: true vs reconstructed (train set), per layer ───────────────
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    rng = np.random.RandomState(0)
    gt_all  = Y_train_norm.numpy()
    rec_all = mean_train.numpy()
    for l, ax in enumerate(axes.flat):
        gt, rec = gt_all[:, l, :].ravel(), rec_all[:, l, :].ravel()
        idx = rng.choice(len(gt), size=5000, replace=False)
        ax.scatter(gt[idx], rec[idx], s=2, alpha=0.2)
        lim = max(np.abs(gt[idx]).max(), np.abs(rec[idx]).max())
        ax.plot([-lim, lim], [-lim, lim], "r--", linewidth=0.8)
        ax.set_title(f"{LAYER_NAMES[l]}  R2={r2_train[l]:.3f}")
        ax.set_xlabel("true (normalized)")
        ax.set_ylabel("reconstructed mean")
    fig.suptitle("Train set: true vs reconstructed embeddings, per layer")
    plt.tight_layout()
    plt.savefig("plots/reconstruction_scatter_train.png", dpi=150)
    print("\nSaved plots/reconstruction_scatter_train.png")


if __name__ == "__main__":
    main()
