"""Unsupervised OOD signal check: cross-layer TRAJECTORY ROUGHNESS, i.e. the
sum of squared consecutive-layer differences of mu, as opposed to the
(order-independent) cross-layer VARIANCE already checked in
toy_zspace_id_ood.py (AUC=0.407, no signal).

R_n = sum_{l=1}^{L-1} || mu_{n,l+1,:} - mu_{n,l,:} ||^2

This is the quantity the CorrelatedPrior's SE-kernel-over-layers (fixed,
global lengthscale=2.0) makes an implicit assumption about: that every
image's z-trajectory evolves at roughly the same "speed" across depth.
If composite/OOD images have a systematically different characteristic
roughness, that's a candidate unsupervised signal -- and motivates an
amortized per-image lengthscale in the prior.
"""
import numpy as np
import torch

import sys
sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import LAYER_NAMES, AmortisedBayesianLatentVariable
from analyze_zspace_id_ood import rank_auc
from load_data import load_test, TEST_DATA_PATH

ckpt = torch.load("saved_models/toy_q20_n100.pt", map_location="cpu")
Q, D, L = ckpt["Q"], ckpt["D"], ckpt["L"]
Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]
mu_train = ckpt["mu_train"].numpy()  # (N_train, L, Q)

encoder = AmortisedBayesianLatentVariable(Q, D, hidden_dim=ckpt["hidden_dim"])
encoder.load_state_dict(ckpt["encoder_state_dict"])
encoder.eval()

_, Y_test_norm, labels_t = load_test(TEST_DATA_PATH, LAYER_NAMES, Y_mean, Y_std)
labels = labels_t.numpy()
id_mask, ood_mask = labels == 0, labels == 1
with torch.no_grad():
    _, mu_test, _ = encoder(Y_test_norm)
mu_test = mu_test.numpy()  # (N_test, L, Q)


def roughness(mu):
    """sum_{l=1}^{L-1} ||mu_{l+1} - mu_l||^2, summed over Q -- (N,)"""
    diffs = mu[:, 1:, :] - mu[:, :-1, :]  # (N, L-1, Q)
    return (diffs ** 2).sum(axis=(1, 2))


R_train = roughness(mu_train)
R_test = roughness(mu_test)
auc = rank_auc(R_test, labels)

print(f"Train pool (unlabeled, N={len(R_train)}): roughness mean={R_train.mean():.4f}, std={R_train.std():.4f}")
print(f"\n=== Cross-layer trajectory roughness R_n = sum_l ||mu_{{l+1}}-mu_l||^2 ===")
print(f"  ID  mean={R_test[id_mask].mean():.4f}  std={R_test[id_mask].std():.4f}")
print(f"  OOD mean={R_test[ood_mask].mean():.4f}  std={R_test[ood_mask].std():.4f}")
print(f"  AUC = {auc:.3f}")

# Per-step breakdown: ||mu_{l+1} - mu_l||^2 for each consecutive pair
print(f"\n=== Per-step squared difference ||mu_{{l+1}}-mu_l||^2 (summed over Q) ===")
diffs = mu_test[:, 1:, :] - mu_test[:, :-1, :]  # (N_test, L-1, Q)
step_sq = (diffs ** 2).sum(axis=2)  # (N_test, L-1)
for l in range(L - 1):
    auc_l = rank_auc(step_sq[:, l], labels)
    print(f"  {LAYER_NAMES[l]:>4}->{LAYER_NAMES[l+1]:<4} | ID mean={step_sq[id_mask, l].mean():.4f} | "
          f"OOD mean={step_sq[ood_mask, l].mean():.4f} | AUC = {auc_l:.3f}")
