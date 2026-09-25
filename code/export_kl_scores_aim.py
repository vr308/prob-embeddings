"""
Export per-image KL scores for the AIM2 architecture.

Unlike the precomputed-embedding approach for ViT-DINO / ResNet, AIM2 evaluation
datasets have no cached .pt files.  This script runs the AIM2 backbone live for
each image and computes KL scores on-the-fly.

Output: kl_scores_vit_aim.csv  (dataset, sample_idx, kl)

Usage:
    python export_kl_scores_aim.py \
        --ckpt /local_home/vrameshl/prob-emb-checkpoints/correlated_vit_aim_v1_ep1000.pt \
        --gpu 2
"""

import argparse
import csv
import math
import os
import sys

import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from correlated_gplvm_run import CorrelatedGPLVM
from extract_aim_embeddings import load_aim2, HOOK_LAYERS

EMB_DIR = "/ewsc/ewsc/repu"
DATA_DIR = "/ewsc/ewsc/repu/data"

IMAGENET_VAL_DIR = f"{DATA_DIR}/imagenet/val"
IMAGENETD_DIR    = f"{DATA_DIR}/ImageNet-D"
IMAGENETC_DIR    = f"{DATA_DIR}/ImageNet-C"
VISALIGN_DIR     = f"{DATA_DIR}/visalign"

IMAGENETD_SUBTYPES = ["background", "material", "texture"]
IMAGENETC_CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform",
    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
    "snow", "zoom_blur",
]
SEVERITIES = [1, 3, 5]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

IMG_EXTS = {".jpeg", ".jpg", ".png", ".JPEG", ".JPG", ".PNG"}


def collect_images(root, max_n=None):
    """Return sorted list of image paths under root."""
    paths = []
    for dirpath, _, fnames in os.walk(root):
        for f in sorted(fnames):
            if any(f.endswith(ext) for ext in IMG_EXTS):
                paths.append(os.path.join(dirpath, f))
    paths.sort()
    if max_n is not None:
        paths = paths[:max_n]
    return paths


@torch.no_grad()
def embed_batch(backbone, imgs_tensor):
    """imgs_tensor: (B,3,224,224) → list of (B,D) tensors per layer."""
    _, all_features = backbone(imgs_tensor, output_features=True)
    return [all_features[i].mean(dim=1).cpu() for i in range(len(HOOK_LAYERS))]


@torch.no_grad()
def kl_per_image(gplvm, Y_norm, chunk=256):
    """Y_norm: (N, L, D) z-normalised → (N,) Mahalanobis scores (quad only)."""
    gplvm.eval()
    device = next(gplvm.parameters()).device
    N = Y_norm.shape[0]
    all_kl = []
    K     = gplvm.prior.kernel_matrix()
    K_inv = torch.linalg.inv(K)
    for start in range(0, N, chunk):
        batch = Y_norm[start:start + chunk].to(device)
        _, mu, _ = gplvm.encoder(batch)
        mu_p = mu.permute(0, 2, 1)
        quad = (mu_p @ K_inv * mu_p).sum(dim=(1, 2))
        all_kl.append((0.5 * quad).cpu())
    return torch.cat(all_kl, dim=0).numpy()


def score_image_dir(label, image_paths, backbone, gplvm,
                    proj_Vs, Y_mean, Y_std, device, batch_size=64):
    """Extract AIM2 embeddings for all images, apply GPLVM, return kl array."""
    import numpy as np
    n_layers = len(HOOK_LAYERS)
    all_layers = [[] for _ in range(n_layers)]

    n = len(image_paths)
    for start in range(0, n, batch_size):
        batch_paths = image_paths[start:start + batch_size]
        imgs = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                imgs.append(preprocess(img))
            except Exception as e:
                imgs.append(torch.zeros(3, 224, 224))
        imgs_t = torch.stack(imgs).to(device)
        layer_outputs = embed_batch(backbone, imgs_t)  # list of (B, D=1024)
        for l_idx, l_out in enumerate(layer_outputs):
            all_layers[l_idx].append(l_out.cpu())

        if (start // batch_size + 1) % 10 == 0:
            done = min(start + batch_size, n)
            print(f"    [{done}/{n}]", flush=True)

    # Stack: each layer → (N, 1024)
    stacked = [torch.cat(all_layers[l], dim=0) for l in range(n_layers)]

    # Apply PCA projection (1024 → 256)
    if proj_Vs is not None:
        projected = []
        for t, P in zip(stacked, proj_Vs):
            t_c = t - t.mean(dim=0, keepdim=True)
            projected.append((t_c @ P).float())
        stacked = projected

    Y = torch.stack(stacked, dim=1)          # (N, L, D_proj)
    Y_norm = (Y - Y_mean) / Y_std            # z-normalise with training stats

    kl = kl_per_image(gplvm, Y_norm)
    return kl


def build_datasets(max_val=50000, max_c_per=50000):
    """Return list of (label, [image_paths]) for all eval datasets."""
    datasets = []

    # ImageNet-val
    val_paths = collect_images(IMAGENET_VAL_DIR, max_n=max_val)
    datasets.append(("imagenet_val", val_paths))

    # ImageNet-D
    for subtype in IMAGENETD_SUBTYPES:
        d = os.path.join(IMAGENETD_DIR, subtype)
        if os.path.isdir(d):
            paths = collect_images(d)
            datasets.append((f"imagenetd_{subtype}", paths))

    # ImageNet-C
    for corruption in IMAGENETC_CORRUPTIONS:
        for sev in SEVERITIES:
            d = os.path.join(IMAGENETC_DIR, corruption, str(sev))
            if os.path.isdir(d):
                paths = collect_images(d, max_n=max_c_per)
                datasets.append((f"imagenetc_{corruption}_s{sev}", paths))

    return datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out-dir", default="/ewsc/ewsc/repu/uncertainty_scores")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-val", type=int, default=50000,
                        help="Max imagenet_val images (default: all 50k)")
    parser.add_argument("--max-c", type=int, default=50000,
                        help="Max ImageNet-C images per dataset (default: all 50k)")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # -- Load GPLVM checkpoint --------------------------------------------------
    print(f"Loading GPLVM: {args.ckpt}", flush=True)
    ckpt     = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp       = ckpt["hparams"]
    L_names  = ckpt["layer_names"]
    Y_mean   = ckpt["Y_mean"].to(device)
    Y_std    = ckpt["Y_std"].to(device)
    proj_Vs  = ckpt.get("proj_Vs", None)
    L, D     = Y_mean.shape

    if proj_Vs is not None:
        proj_Vs = [P.to(device) if P is not None else None for P in proj_Vs]

    gplvm = CorrelatedGPLVM(
        n=1, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "mlp"),
        n_heads=hp.get("n_heads", 4),
        n_attn_layers=hp.get("n_attn_layers", 2),
        log_sigma_min=math.log(hp.get("sigma_min", 0.1)),
    ).to(device)
    gplvm.load_state_dict(ckpt["model_state_dict"])
    gplvm.eval()
    print(f"  L={L}  D={D}  layers={L_names}", flush=True)

    # -- Load AIM2 backbone -----------------------------------------------------
    print("Loading AIM2 backbone...", flush=True)
    backbone = load_aim2(device)
    print("Backbone ready.", flush=True)

    # -- Build dataset list and score -------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "kl_scores_vit_aim.csv")
    datasets = build_datasets(max_val=args.max_val, max_c_per=args.max_c)

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "sample_idx", "kl"])

        for label, image_paths in datasets:
            if not image_paths:
                print(f"  [skip] {label} — no images found")
                continue
            print(f"  Scoring {label}  (n={len(image_paths)})...", flush=True)
            kl = score_image_dir(
                label, image_paths, backbone, gplvm,
                proj_Vs, Y_mean, Y_std, device, batch_size=args.batch_size,
            )
            mean_kl = kl.mean()
            print(f"    → mean_kl={mean_kl:.2f}", flush=True)
            for idx, score in enumerate(kl):
                writer.writerow([label, idx, f"{score:.6f}"])
            f.flush()

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
