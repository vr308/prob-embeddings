"""
Multi-crop disagreement signal for VisAlign.

For each image, extract top-half and bottom-half crops, score each
through the GPLVM, and use |KL_top - KL_bottom| as the OOD signal.

Chimeric composites (label=1) combine two different animals vertically,
so the two halves should produce very different KL scores under the model.
Normal images (label=0) should have consistent KL across both halves.

Usage:
    python visalign_crop_disagreement.py \
        --ckpt /local_home/vrameshl/prob-emb-checkpoints/correlated_vit_dino_v2_ep1000.pt
"""

import argparse
import math
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(__file__))
from correlated_gplvm_run import CorrelatedGPLVM

VISALIGN_DIR = "/ewsc/ewsc/repu/data/visalign"
EMB_FILE     = "/ewsc/ewsc/repu/reference_embeddings_vit_dino_visalign.pt"

# Same normalisation used when training the ViT backbone
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def load_vit_dino():
    """Load the ViT-S/8 DINO backbone (same hooks as embedding extraction)."""
    import torchvision.models as tvm
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits8", pretrained=True)
    model.eval()
    return model


def extract_layer_embeddings(vit, img_tensor, hook_layers=None):
    """
    Run img_tensor (1, 3, H, W) through ViT and return CLS tokens per layer.
    Returns dict {layer_name: (1, D)} tensor.
    """
    if hook_layers is None:
        hook_layers = [f"l{i}" for i in range(1, 11)]

    activations = {}
    hooks = []

    def make_hook(name):
        def hook(module, inp, out):
            # out is (1, n_patches+1, D); take CLS token
            activations[name] = out[:, 0, :].detach().cpu()
        return hook

    for i, block in enumerate(vit.blocks):
        layer_name = f"l{i + 1}"
        if layer_name in hook_layers:
            hooks.append(block.register_forward_hook(make_hook(layer_name)))

    with torch.no_grad():
        vit(img_tensor)

    for h in hooks:
        h.remove()

    return activations


@torch.no_grad()
def kl_score(model, Y_norm):
    """Mahalanobis score: 0.5 * mu^T K^{-1} mu for a (1, L, D) embedding.

    Quad-only — sigma/entropy terms are unreliable for OOD with free sigma.
    """
    model.eval()
    _, mu, _ = model.encoder(Y_norm)
    K     = model.prior.kernel_matrix()
    K_inv = torch.linalg.inv(K)
    mu_p  = mu.permute(0, 2, 1)
    quad  = (mu_p @ K_inv * mu_p).sum(dim=(1, 2))
    return (0.5 * quad).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=
        "/local_home/vrameshl/prob-emb-checkpoints/correlated_vit_dino_v2_ep1000.pt")
    parser.add_argument("--sigma-min", type=float, default=None,
                        help="Override sigma_min (use when checkpoint hparams is missing it)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load GPLVM checkpoint ─────────────────────────────────────────────────
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp   = ckpt["hparams"]
    layer_names = ckpt["layer_names"]
    Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]
    L, D = Y_mean.shape

    sigma_min = args.sigma_min if args.sigma_min is not None else hp.get("sigma_min", 0.3)
    print(f"sigma_min={sigma_min} ({'from --sigma-min' if args.sigma_min is not None else 'from checkpoint'})")
    gplvm = CorrelatedGPLVM(
        n=1, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "mlp"),
        n_heads=hp.get("n_heads", 4),
        n_attn_layers=hp.get("n_attn_layers", 2),
        log_sigma_min=math.log(sigma_min),
    ).to(device)
    gplvm.load_state_dict(ckpt["model_state_dict"])
    gplvm.eval()
    Y_mean = Y_mean.to(device)
    Y_std  = Y_std.to(device)
    print(f"GPLVM loaded: layers={layer_names}")

    # ── Load ViT backbone ─────────────────────────────────────────────────────
    print("Loading ViT-DINO backbone...")
    vit = load_vit_dino().to(device)

    preprocess = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    half_preprocess = T.Compose([
        T.Resize((224, 224)),   # stretch half to square — ViT expects square input
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # ── Load VisAlign image list (use sample_ids from embedding file) ─────────
    meta = torch.load(EMB_FILE, map_location="cpu", weights_only=False)
    sample_ids = meta["sample_ids"]
    labels     = meta["labels"].numpy()

    # Map Sana's path prefix to local path
    def local_path(p):
        return p.replace("/data/stonekab/repu/datasets/visalign",
                         VISALIGN_DIR)

    # ── Score each image ──────────────────────────────────────────────────────
    def embed_and_score(img_pil):
        """Score a PIL image through ViT → GPLVM, return KL."""
        tensor = preprocess(img_pil).unsqueeze(0).to(device)
        acts   = extract_layer_embeddings(vit, tensor, hook_layers=layer_names)
        layers = [acts[l] for l in layer_names]          # list of (1, D)
        Y      = torch.stack(layers, dim=1).to(device)   # (1, L, D)
        Y_norm = (Y - Y_mean) / Y_std
        return kl_score(gplvm, Y_norm)

    def embed_and_score_crop(img_pil, crop):
        """Score top or bottom half of image. crop='top' or 'bottom'."""
        w, h = img_pil.size
        if crop == "top":
            half = img_pil.crop((0, 0, w, h // 2))
        else:
            half = img_pil.crop((0, h // 2, w, h))
        tensor = half_preprocess(half).unsqueeze(0).to(device)
        acts   = extract_layer_embeddings(vit, tensor, hook_layers=layer_names)
        layers = [acts[l] for l in layer_names]
        Y      = torch.stack(layers, dim=1).to(device)
        Y_norm = (Y - Y_mean) / Y_std
        return kl_score(gplvm, Y_norm)

    whole_scores       = []
    disagreement_scores = []
    top_scores, bot_scores = [], []
    true_labels = []
    missing = 0

    for i, sid in enumerate(sample_ids):
        path = local_path(sid)
        if not os.path.exists(path):
            missing += 1
            continue

        img = Image.open(path).convert("RGB")
        label = int(labels[i])

        kl_whole = embed_and_score(img)
        kl_top   = embed_and_score_crop(img, "top")
        kl_bot   = embed_and_score_crop(img, "bottom")
        disagree = abs(kl_top - kl_bot)

        whole_scores.append(kl_whole)
        top_scores.append(kl_top)
        bot_scores.append(kl_bot)
        disagreement_scores.append(disagree)
        true_labels.append(label)

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(sample_ids)}] label={label}  "
                  f"kl_whole={kl_whole:.2f}  kl_top={kl_top:.2f}  "
                  f"kl_bot={kl_bot:.2f}  |diff|={disagree:.2f}", flush=True)

    if missing:
        print(f"  Skipped {missing} images (not found locally)")

    labels_arr  = np.array(true_labels)
    whole_arr   = np.array(whole_scores)
    disagree_arr = np.array(disagreement_scores)

    def auroc(scores_ood, scores_id):
        u, _ = mannwhitneyu(scores_ood, scores_id, alternative="greater")
        return float(u) / (len(scores_ood) * len(scores_id))

    id_mask  = labels_arr == 0
    ood_mask = labels_arr == 1

    auc_whole   = auroc(whole_arr[ood_mask],   whole_arr[id_mask])
    auc_disagree = auroc(disagree_arr[ood_mask], disagree_arr[id_mask])

    print(f"\n{'Signal':<25} {'ID mean':>10} {'OOD mean':>10} {'AUROC':>8}")
    print(f"{'kl_whole':<25} {whole_arr[id_mask].mean():>10.3f} "
          f"{whole_arr[ood_mask].mean():>10.3f} {auc_whole:>8.3f}")
    print(f"{'|kl_top - kl_bot|':<25} {disagree_arr[id_mask].mean():>10.3f} "
          f"{disagree_arr[ood_mask].mean():>10.3f} {auc_disagree:>8.3f}")


if __name__ == "__main__":
    main()
