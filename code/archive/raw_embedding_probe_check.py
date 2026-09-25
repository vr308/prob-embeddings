"""Quick check: does the calibrated centroid-direction probe work on RAW
ViT-DINO embeddings (no GPLVM at all), or does the GPLVM's compressed
Q=20 latent space (mu) actually add something?

Same 5-fold CV centroid-direction probe as toy_zspace_id_ood.py /
analyze_zspace_id_ood.py (AUC=0.885 on GPLVM mu_test), but applied
directly to the raw per-layer embeddings Y_test (D=384 per layer)
instead of mu_test (Q=20 per layer).
"""
import torch

import sys
sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import LAYER_NAMES
from analyze_zspace_id_ood import cv_auc_multilayer, cv_auc_centroid
from load_data import load_raw, TEST_DATA_PATH

Y_test_t, labels_t = load_raw(TEST_DATA_PATH, LAYER_NAMES)
Y_test = Y_test_t.numpy()   # (N, L, D)
labels = labels_t.numpy()

print(f"Raw embeddings: N={Y_test.shape[0]}, L={Y_test.shape[1]}, D={Y_test.shape[2]}")
print("\n=== Centroid-direction probe on RAW embeddings, 5-fold CV AUC ===")
for l in range(Y_test.shape[1]):
    auc, std = cv_auc_centroid(Y_test[:, l, :], labels)
    print(f"  {LAYER_NAMES[l]:>4} | AUC = {auc:.3f} +/- {std:.3f}")

for name, layer_set in [("all layers (1-10)", range(Y_test.shape[1])),
                         ("later layers (4-10)", range(3, Y_test.shape[1]))]:
    auc, std = cv_auc_multilayer(Y_test, labels, list(layer_set))
    print(f"  combined {name:<18} | AUC = {auc:.3f} +/- {std:.3f}")
