"""
Export per-image KL uncertainty scores to CSV.

One CSV per architecture:
    kl_scores_{arch}.csv
    columns: dataset, sample_idx, kl

Usage
-----
    python export_kl_scores.py --arch resnet_dino \
        --ckpt /local_home/vrameshl/prob-emb-checkpoints/correlated_resnet_dino_v4.pt \
        --out-dir ./kl_exports

    python export_kl_scores.py --arch resnet_simclr \
        --ckpt /local_home/vrameshl/prob-emb-checkpoints/correlated_resnet_simclr_v1.pt

    python export_kl_scores.py --arch vit_dino \
        --ckpt /local_home/vrameshl/prob-emb-checkpoints/correlated_vit_dino_v1.pt
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
import gpytorch

sys.path.insert(0, os.path.dirname(__file__))
from correlated_gplvm_run import CorrelatedGPLVM
from load_data import (
    load_train, apply_proj,
    get_arch_manifest, get_layer_names, ARCH_TARGET_DIM,
)

EMB_DIR = "/ewsc/ewsc/repu"

IMAGENETC_CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform",
    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
    "snow", "zoom_blur",
]
SEVERITIES = [1, 3, 5]


def _emb_path(arch_key, dataset, emb_dir=EMB_DIR):
    return os.path.join(emb_dir, f"reference_embeddings_{arch_key}_{dataset}.pt")


def _build_datasets(arch_key, emb_dir=EMB_DIR):
    """Return list of (dataset_label, pt_path) to score — val, ImageNet-D and -C."""
    names = (["imagenet_val"]
             + [f"imagenetd_{s}" for s in ["background", "material", "texture"]]
             + [f"imagenetc_{c}_s{s}" for c in IMAGENETC_CORRUPTIONS for s in SEVERITIES])
    return [(n, _emb_path(arch_key, n, emb_dir)) for n in names]


@torch.no_grad()
def kl_per_image(model, Y_norm, chunk=512):
    """Return (N,) Mahalanobis scores: 0.5 * mu^T K^{-1} mu.

    Using the quadratic term only — the sigma/entropy terms do not reliably
    indicate OOD (they can decrease for generated images that are more regular).
    The quad term is the posterior mean's Mahalanobis distance from the prior
    mean and is the correct discriminant for ID vs OOD detection.
    """
    model.eval()
    device = next(model.parameters()).device
    N = Y_norm.shape[0]
    all_kl = []
    K     = model.prior.kernel_matrix()
    K_inv = torch.linalg.inv(K)
    for start in range(0, N, chunk):
        batch = Y_norm[start:start + chunk].to(device)
        _, mu, _ = model.encoder(batch)
        mu_p = mu.permute(0, 2, 1)                          # (B, Q, L)
        quad = (mu_p @ K_inv * mu_p).sum(dim=(1, 2))        # (B,)
        all_kl.append((0.5 * quad).cpu())
    return torch.cat(all_kl, dim=0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True,
                        choices=["resnet_dino", "resnet_simclr", "vit_dino"])
    parser.add_argument("--ckpt", required=True,
                        help="Path to .pt checkpoint file")
    parser.add_argument("--emb-dir", default=EMB_DIR,
                        help="Directory holding reference_embeddings_{arch}_{dataset}.pt files")
    parser.add_argument("--out-dir", default="./kl_exports",
                        help="Directory to write CSV files")
    parser.add_argument("--sigma-min", type=float, default=None,
                        help="Override sigma_min from checkpoint (use when hparams missing it)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # -- Load checkpoint -------------------------------------------------------
    print(f"Loading checkpoint: {args.ckpt}")
    ckpt        = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp          = ckpt["hparams"]
    layer_names = ckpt["layer_names"]
    Y_mean      = ckpt["Y_mean"]
    Y_std       = ckpt["Y_std"]
    proj_Vs     = ckpt.get("proj_Vs", None)
    L, D        = Y_mean.shape

    # arch key used in .pt filenames
    arch_file_key = {
        "resnet_dino":   "resnet50_dino",
        "resnet_simclr": "resnet50_simclr",
        "vit_dino":      "vit_dino",
    }[args.arch]

    import math as _math
    sigma_min = args.sigma_min if args.sigma_min is not None else hp.get("sigma_min", 0.3)
    model = CorrelatedGPLVM(
        n=1, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "mlp"),
        n_heads=hp.get("n_heads", 4),
        n_attn_layers=hp.get("n_attn_layers", 2),
        log_sigma_min=_math.log(sigma_min),
        decoder_kernel=hp.get("decoder_kernel", "rbf"),
    ).to(device)
    print(f"  sigma_min={sigma_min} ({'from --sigma-min' if args.sigma_min is not None else 'from checkpoint'})")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  layers={layer_names}  L={L}  D={D}")

    # -- Score each dataset ----------------------------------------------------
    out_path = os.path.join(args.out_dir, f"kl_scores_{args.arch}.csv")
    datasets = _build_datasets(arch_file_key, args.emb_dir)

    # Centre with the training-set mean (as in training), not each dataset's own mean,
    # which would erase the mean shift of an OOD set.
    train_means = None
    if proj_Vs is not None:
        train = torch.load(get_arch_manifest(args.arch)["train"], map_location="cpu",
                           weights_only=False)
        train_means = [train["layer_embeddings"][l].float().mean(dim=0) for l in layer_names]
        del train

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "sample_idx", "kl"])

        for label, pt_path in datasets:
            if not os.path.exists(pt_path):
                print(f"  [skip] {label} — file not found")
                continue

            print(f"  Scoring {label} …", end=" ", flush=True)
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            layers  = [payload["layer_embeddings"][l].float() for l in layer_names]

            # Apply pre-computed PCA projections if needed
            if proj_Vs is not None:
                projected = []
                for t, P, m in zip(layers, proj_Vs, train_means):
                    t_c = t - m
                    projected.append((t_c @ P).float() if P is not None else t_c.float())
                layers = projected

            Y = torch.stack(layers, dim=1)          # (N, L, D)
            Y_norm = (Y - Y_mean) / Y_std

            kl_scores = kl_per_image(model, Y_norm)

            for idx, score in enumerate(kl_scores):
                writer.writerow([label, idx, f"{score:.6f}"])

            print(f"n={len(kl_scores)}  mean_kl={kl_scores.mean():.2f}")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
