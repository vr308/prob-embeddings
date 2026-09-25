"""Unsupervised OOD signal check: the amortized encoder's own posterior
uncertainty q(z|y) = N(mu, sigma^2), via log_sigma (third return value of
AmortisedBayesianLatentVariable.forward), which toy_zspace_id_ood.py
currently discards.

Unlike distance-to-centroid / GP-predictive-variance / cross-layer-var(mu)
(all about where the point estimate mu lands), this is about how confident
the encoder is in compressing y -> z for this image at all -- computable
with zero labels, and specific to having a trained probabilistic encoder
(a raw-embedding classifier has no analogue).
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

encoder = AmortisedBayesianLatentVariable(Q, D, hidden_dim=ckpt["hidden_dim"])
encoder.load_state_dict(ckpt["encoder_state_dict"])
encoder.eval()

_, Y_test_norm, labels_t = load_test(TEST_DATA_PATH, LAYER_NAMES, Y_mean, Y_std)
labels = labels_t.numpy()
id_mask, ood_mask = labels == 0, labels == 1
with torch.no_grad():
    _, mu_test, log_sigma_test = encoder(Y_test_norm)  # each (N_test, L, Q)

sigma_test = log_sigma_test.exp().numpy()  # (N_test, L, Q)
log_sigma_test = log_sigma_test.numpy()

print(f"Test set: N={len(labels)}, ID={id_mask.sum()}, OOD={ood_mask.sum()}")
print(f"sigma range: min={sigma_test.min():.4f}, max={sigma_test.max():.4f}, mean={sigma_test.mean():.4f}")

# ── Total posterior variance, summed over L and Q ───────────────────────────
total_var = (sigma_test ** 2).sum(axis=(1, 2))  # (N_test,)
auc = rank_auc(total_var, labels)
print(f"\n=== Sum of posterior variance sigma^2 (over L,Q) ===")
print(f"  ID  mean={total_var[id_mask].mean():.4f}  std={total_var[id_mask].std():.4f}")
print(f"  OOD mean={total_var[ood_mask].mean():.4f}  std={total_var[ood_mask].std():.4f}")
print(f"  AUC = {auc:.3f}")

# ── Mean log_sigma, averaged over L and Q ───────────────────────────────────
mean_log_sigma = log_sigma_test.mean(axis=(1, 2))  # (N_test,)
auc2 = rank_auc(mean_log_sigma, labels)
print(f"\n=== Mean log_sigma (over L,Q) ===")
print(f"  ID  mean={mean_log_sigma[id_mask].mean():.4f}  std={mean_log_sigma[id_mask].std():.4f}")
print(f"  OOD mean={mean_log_sigma[ood_mask].mean():.4f}  std={mean_log_sigma[ood_mask].std():.4f}")
print(f"  AUC = {auc2:.3f}")

# ── Per-layer breakdown ──────────────────────────────────────────────────────
print(f"\n=== Per-layer: sum sigma^2 over Q ===")
for l in range(L):
    layer_var = (sigma_test[:, l, :] ** 2).sum(axis=1)
    auc_l = rank_auc(layer_var, labels)
    print(f"  {LAYER_NAMES[l]:>4} | ID mean={layer_var[id_mask].mean():.4f} | "
          f"OOD mean={layer_var[ood_mask].mean():.4f} | AUC = {auc_l:.3f}")
