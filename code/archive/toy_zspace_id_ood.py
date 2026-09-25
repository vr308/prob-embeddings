"""
OOD signal test on the Q=20 toy GPLVM (N=100 train images, exact M=N GP per
layer, amortized encoder, overall train R2=0.981).

Loads:
  - saved_models/toy_q20_n100.pt  (trained encoder + mu_train, from
    exact_gplvm_multi_image.py --save-ckpt)
  - the labeled 200-image test set (ID/OOD)

Encodes the test set with the SAME frozen encoder -> mu_test (N_test, L, Q),
then compares three OOD signals on the labeled test set:
  - GP reconstruction (predictive) variance at z_test, averaged over D and
    summed over layers -- no signal (AUC~0.5).
  - Cross-layer variance of mu (var over L per latent dim q, summed over Q)
    -- no signal (AUC~0.5).
  - Supervised centroid-direction probe (5-fold CV): strong signal
    (AUC~0.885-0.894).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.likelihoods import GaussianLikelihood

import sys
sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import LAYER_NAMES, AmortisedBayesianLatentVariable
from load_data import load_test, TEST_DATA_PATH
from analyze_zspace_id_ood import rank_auc, cv_auc_multilayer
from analyze_id_ood_embeddings import cv_auc_centroid

BLUE, RED = "tab:blue", "tab:red"


def cv_scores_multilayer(mu, labels, layers, n_folds=5, seed=0):
    """Like cv_auc_multilayer, but returns the out-of-fold combined score S_n
    for every sample (collected across folds) instead of per-fold AUCs."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(labels))
    folds = np.array_split(idx, n_folds)
    scores = np.zeros(len(labels))
    for k in range(n_folds):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        ytr = labels[train_idx]

        combined_test = np.zeros(len(test_idx))
        for l in layers:
            X = mu[:, l, :]
            Xtr = X[train_idx]
            direction = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
            direction /= np.linalg.norm(direction) + 1e-12
            proj_tr = Xtr @ direction
            m, s = proj_tr.mean(), proj_tr.std() + 1e-12
            combined_test += (X[test_idx] @ direction - m) / s

        scores[test_idx] = combined_test
    return scores, rank_auc(scores, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy-ckpt", default="saved_models/toy_q20_n100.pt")
    ap.add_argument("--test-data-path", default=TEST_DATA_PATH)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.toy_ckpt, map_location="cpu")
    Q, D, L, N = ckpt["Q"], ckpt["D"], ckpt["L"], ckpt["N"]
    Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]
    mu_train = ckpt["mu_train"]  # (N, L, Q)
    r2 = ckpt["r2_per_layer"]
    print(f"Toy model: N_train={N}, L={L}, D={D}, Q={Q} (overall train R2={sum(r2) / L:.4f})")

    encoder = AmortisedBayesianLatentVariable(Q, D, hidden_dim=ckpt["hidden_dim"]).to(device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()

    _, Y_test_norm_cpu, labels_t = load_test(args.test_data_path, LAYER_NAMES, Y_mean, Y_std)
    labels = labels_t.numpy()
    id_mask, ood_mask = labels == 0, labels == 1
    print(f"Test set: N={len(labels)}, ID={id_mask.sum()}, OOD={ood_mask.sum()}")

    Y_test_norm = Y_test_norm_cpu.to(device)
    with torch.no_grad():
        _, mu_test, _ = encoder(Y_test_norm)  # mu, (N_test, L, Q)
    mu_train = mu_train.numpy()
    mu_test = mu_test.cpu().numpy()

    # ── GP reconstruction (predictive) variance at z_test ───────────────────
    # Epistemic GP variance at z*: K(z*,z*) - k_*^T (K_tt + noise I)^-1 k_*,
    # averaged over the D=384 output dimensions, summed over layers.
    print("\n=== GP reconstruction variance at z_test (avg over D, summed over layers) ===")
    covar_modules = nn.ModuleList([
        ScaleKernel(RBFKernel(ard_num_dims=Q, batch_shape=torch.Size([D])),
                    batch_shape=torch.Size([D])).to(device)
        for _ in range(L)
    ])
    likelihoods = nn.ModuleList([
        GaussianLikelihood(batch_shape=torch.Size([D])).to(device) for _ in range(L)
    ])
    for cm, sd in zip(covar_modules, ckpt["covar_state_dicts"]):
        cm.load_state_dict(sd)
    for lh, sd in zip(likelihoods, ckpt["likelihood_state_dicts"]):
        lh.load_state_dict(sd)

    mu_train_t = torch.from_numpy(mu_train).to(device)
    mu_test_t = torch.from_numpy(mu_test).to(device)
    Ntr = mu_train_t.shape[0]

    gp_var = np.zeros((mu_test.shape[0], L))
    with torch.no_grad():
        for l in range(L):
            ztr, zte = mu_train_t[:, l, :], mu_test_t[:, l, :]
            K_tt = covar_modules[l](ztr).to_dense()                       # (D, N, N)
            noise = likelihoods[l].noise.squeeze(-1)                       # (D,)
            K_tt_noisy = K_tt + torch.diag_embed(noise.unsqueeze(-1).expand(D, Ntr))
            K_ts = covar_modules[l](zte, ztr).to_dense()                   # (D, N_test, N)
            k_ss_diag = covar_modules[l](zte, diag=True)                   # (D, N_test)

            K_st = K_ts.transpose(-1, -2)                                  # (D, N, N_test)
            Kinv_Kst = torch.linalg.solve(K_tt_noisy, K_st)                # (D, N, N_test)
            var_reduction = (K_st * Kinv_Kst).sum(dim=-2)                  # (D, N_test)
            var_pred = (k_ss_diag - var_reduction).clamp(min=0)            # (D, N_test)
            gp_var[:, l] = var_pred.mean(dim=0).cpu().numpy()               # avg over D

    gp_var_total = gp_var.sum(axis=1)
    gp_var_total_auc = rank_auc(gp_var_total, labels)
    print(f"  ID  mean={gp_var_total[id_mask].mean():.3f}  std={gp_var_total[id_mask].std():.3f}")
    print(f"  OOD mean={gp_var_total[ood_mask].mean():.3f}  std={gp_var_total[ood_mask].std():.3f}")
    print(f"  AUC = {gp_var_total_auc:.3f}")

    # ── Cross-layer z-space variance ────────────────────────────────────────
    # For each sample and latent dim q, the variance of mu_{n,:,q} across the
    # L layers, summed over q.
    print("\n=== Cross-layer variance of mu (var over L per latent dim, summed over Q) ===")
    cross_var = mu_test.var(axis=1).sum(axis=1)  # (N_test,)
    cross_var_auc = rank_auc(cross_var, labels)
    print(f"  ID  mean={cross_var[id_mask].mean():.3f}  std={cross_var[id_mask].std():.3f}")
    print(f"  OOD mean={cross_var[ood_mask].mean():.3f}  std={cross_var[ood_mask].std():.3f}")
    print(f"  AUC = {cross_var_auc:.3f}")

    # ── Supervised centroid-direction probe (5-fold CV) ─────────────────────
    print("\n=== Supervised centroid-direction probe, 5-fold CV AUC ===")
    for l in range(L):
        auc, std = cv_auc_centroid(mu_test[:, l, :], labels)
        print(f"  {LAYER_NAMES[l]:>4} | AUC = {auc:.3f} ± {std:.3f}")
    for name, layer_set in [("all layers (1-10)", range(L)),
                             ("later layers (4-10)", range(3, L))]:
        auc, std = cv_auc_multilayer(mu_test, labels, list(layer_set))
        print(f"  combined {name:<18} | AUC = {auc:.3f} ± {std:.3f}")

    Sn, Sn_auc = cv_scores_multilayer(mu_test, labels, list(range(L)))
    print(f"  S_n (all layers, out-of-fold) | ID mean={Sn[id_mask].mean():.3f} | "
          f"OOD mean={Sn[ood_mask].mean():.3f} | AUC = {Sn_auc:.3f}")

    # ── Plot: 3 panels ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ax.hist(gp_var_total[id_mask], bins=20, alpha=0.6, color=BLUE, label="ID", density=True)
    ax.hist(gp_var_total[ood_mask], bins=20, alpha=0.6, color=RED, label="OOD", density=True)
    ax.set_xlabel("Summed GP variance")
    ax.set_title(f"GP reconstruction variance (AUC={gp_var_total_auc:.3f})")
    ax.legend()

    ax = axes[1]
    ax.hist(cross_var[id_mask], bins=20, alpha=0.6, color=BLUE, label="ID", density=True)
    ax.hist(cross_var[ood_mask], bins=20, alpha=0.6, color=RED, label="OOD", density=True)
    ax.set_xlabel("Cross-layer variance of mu (summed over Q)")
    ax.set_title(f"Cross-layer z-space variance (AUC={cross_var_auc:.3f})")
    ax.legend()

    ax = axes[2]
    ax.hist(Sn[id_mask], bins=20, alpha=0.6, color=BLUE, label="ID", density=True)
    ax.hist(Sn[ood_mask], bins=20, alpha=0.6, color=RED, label="OOD", density=True)
    ax.set_xlabel("S_n (centroid-direction score)")
    ax.set_title(f"Centroid-direction probe (AUC={Sn_auc:.3f})")
    ax.legend()

    plt.tight_layout()
    plt.savefig("plots/toy_zspace_id_ood.png", dpi=150)
    print("\nSaved plots/toy_zspace_id_ood.png")


if __name__ == "__main__":
    main()
