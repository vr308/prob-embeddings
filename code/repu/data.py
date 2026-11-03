"""
Where the embeddings live, how to load them, and AUROC.

Every embedding file is a dict with
    layer_embeddings  {layer name: (N, D_l) tensor}
    final_embeddings  (N, D) tensor
    sample_ids        list of N image paths (or ids)
    labels            (N,) tensor, VisAlign only (1 = AI-generated hybrid, 0 = real photo)
"""
import numpy as np
import torch
from scipy.stats import mannwhitneyu, rankdata

R = "/ewsc/ewsc/repu"
DATA_DIR = f"{R}/data"
PROTOCOL_DIR = f"{R}/embeddings_sana_protocol"

# ref       the 1k ImageNet reference set the model is fitted on
# emb_dir   folder holding reference_embeddings_{key}_{dataset}.pt for val / ImageNet-D / ImageNet-C
# visalign  VisAlign whole-image embeddings with labels
ENCODERS = {
    "vit_dino": dict(key="vit_dino", emb_dir=PROTOCOL_DIR,
                     ref=f"{R}/reference_embeddings_vit_dino_imagenet.pt",
                     visalign=f"{R}/reference_embeddings_vit_dino_visalign.pt"),
    "resnet_simclr": dict(key="resnet50_simclr", emb_dir=PROTOCOL_DIR,
                          ref=f"{R}/reference_embeddings_resnet50_simclr.pt",
                          visalign=f"{R}/reference_embeddings_resnet50_simclr_test.pt"),
    "resnet_dino": dict(key="resnet50_dino", emb_dir=PROTOCOL_DIR,
                        ref=f"{R}/reference_embeddings_resnet50_dino.pt",
                        visalign=f"{R}/reference_embeddings_resnet50_dino_test.pt"),
    "vit_aim": dict(key="vit_aim", emb_dir=R,          # Sana's mean-pooled AIMv2 files
                    ref=f"{R}/reference_embeddings_vit_aim_imagenet.pt",
                    visalign=f"{R}/reference_embeddings_vit_aim_visalign.pt"),
}

IMAGENETD_SPLITS = ["background", "material", "texture"]
IMAGENETC_CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform", "fog", "frost",
    "gaussian_noise", "glass_blur", "impulse_noise", "jpeg_compression",
    "motion_blur", "pixelate", "shot_noise", "snow", "zoom_blur",
]
SEVERITIES = [1, 3, 5]
# Evaluation sets, in output order; imagenet_val is the in-distribution reference for AUROC.
DATASETS = (["imagenet_val"] + [f"imagenetd_{s}" for s in IMAGENETD_SPLITS]
            + [f"imagenetc_{c}_s{s}" for c in IMAGENETC_CORRUPTIONS for s in SEVERITIES])


def emb_path(arch, dataset):
    e = ENCODERS[arch]
    return f"{e['emb_dir']}/reference_embeddings_{e['key']}_{dataset}.pt"


def layer_names(path):
    """Layer keys of an embedding file in depth order (l1, l2, ..., l22)."""
    keys = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["layer_embeddings"].keys()
    return sorted(keys, key=lambda k: int(k.lstrip("l")))


def load_layers(path, names, idx=None):
    """List of (N, D_l) float64 arrays, one per layer, optionally only rows idx."""
    emb = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["layer_embeddings"]
    return [(emb[l] if idx is None else emb[l][idx]).double().numpy() for l in names]


def auroc(pos, neg):
    """P(score of a positive > score of a negative), Mann-Whitney."""
    u, _ = mannwhitneyu(pos, neg, alternative="greater")
    return float(u) / (len(pos) * len(neg))


def auroc_bootstrap(pos, neg, n=200, seed=0):
    """Mean and std of AUROC over n bootstrap resamples of the pooled set (as in Sana's utils)."""
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yb, rb = y[i], rankdata(s[i])
        n1 = yb.sum()
        out.append((rb[yb == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yb) - n1)))
    return float(np.mean(out)), float(np.std(out))
