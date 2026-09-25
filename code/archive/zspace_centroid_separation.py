"""Quick check: how do the ID and OOD group centroids in z-space relate to
the global (training-set) centroid, vs. the within-group spread?

Resolves the apparent tension between:
  - distance-to-global-centroid / GP variance show NO signal (AUC~0.33)
  - the supervised centroid-DIRECTION probe works well (AUC~0.89)
"""
import torch
import numpy as np

import sys
sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import LAYER_NAMES, AmortisedBayesianLatentVariable
from load_data import load_test, TEST_DATA_PATH

ckpt = torch.load("saved_models/toy_q20_n100.pt", map_location="cpu")
Q, D, L, N = ckpt["Q"], ckpt["D"], ckpt["L"], ckpt["N"]
Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]
mu_train = ckpt["mu_train"].numpy()  # (N, L, Q)

encoder = AmortisedBayesianLatentVariable(Q, D, hidden_dim=ckpt["hidden_dim"])
encoder.load_state_dict(ckpt["encoder_state_dict"])
encoder.eval()

_, Y_test_norm, labels_t = load_test(TEST_DATA_PATH, LAYER_NAMES, Y_mean, Y_std)
labels = labels_t.numpy()
id_mask, ood_mask = labels == 0, labels == 1
with torch.no_grad():
    _, mu_test, _ = encoder(Y_test_norm)
mu_test = mu_test.numpy()

global_centroid = mu_train.mean(axis=0)        # (L, Q) -- train-set centroid
centroid_id = mu_test[id_mask].mean(axis=0)    # (L, Q)
centroid_ood = mu_test[ood_mask].mean(axis=0)  # (L, Q)


def norm_LQ(x):
    """L2 norm over (L,Q), i.e. sqrt(sum over l,q of x^2)."""
    return np.sqrt((x ** 2).sum())


print(f"||centroid_ID  - global_train_centroid|| = {norm_LQ(centroid_id - global_centroid):.3f}")
print(f"||centroid_OOD - global_train_centroid|| = {norm_LQ(centroid_ood - global_centroid):.3f}")
print(f"||centroid_ID  - centroid_OOD||          = {norm_LQ(centroid_id - centroid_ood):.3f}")

# within-group spread: mean distance of each point to its OWN group centroid
within_id = np.sqrt(((mu_test[id_mask] - centroid_id) ** 2).sum(axis=(1, 2))).mean()
within_ood = np.sqrt(((mu_test[ood_mask] - centroid_ood) ** 2).sum(axis=(1, 2))).mean()
print(f"mean within-ID  spread (dist to ID centroid)  = {within_id:.3f}")
print(f"mean within-OOD spread (dist to OOD centroid) = {within_ood:.3f}")
