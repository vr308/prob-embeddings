"""
VisAlign crop-disagreement scoring for ResNet50-SimCLR.

Mirrors visalign_crop_disagreement.py but uses the ResNet50-SimCLR backbone
with hooks at l23/l32/l35/l42, applies the checkpoint's PCA projections,
then scores through the trained GPLVM.

Usage:
    python visalign_resnet_simclr.py \
        --ckpt /local_home/vrameshl/prob-emb-checkpoints/correlated_resnet_simclr_v3_ep1000.pt
"""

import argparse
import math
import os
import sys

import numpy as np
import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(__file__))
from correlated_gplvm_run import CorrelatedGPLVM

VISALIGN_DIR = "/ewsc/ewsc/repu/data/visalign"
EMB_FILE     = "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr_test.pt"
SIMCLR_URL   = "https://huggingface.co/lightly-ai/simclrv1-imagenet1k-resnet50-1x/resolve/main/resnet50-1x.pth"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

HOOK_MODULES = {
    "l23": lambda m: m.layer2[3].bn3,
    "l32": lambda m: m.layer3[2].bn3,
    "l35": lambda m: m.layer3[5].bn3,
    "l42": lambda m: m.layer4[2].bn3,
}


def load_resnet_simclr():
    """Load ResNet50 backbone with SimCLR weights (no head)."""
    model = tvm.resnet50(weights=None)
    model.fc = torch.nn.Identity()   # drop classification head

    state = torch.hub.load_state_dict_from_url(SIMCLR_URL, map_location="cpu")
    # SimCLR checkpoint may have a 'state_dict' or 'model' key
    if "state_dict" in state:
        state = state["state_dict"]
    elif "model" in state:
        state = state["model"]
    # Strip any 'backbone.' or 'encoder.' prefix
    state = {k.replace("backbone.", "").replace("encoder.", ""): v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:5]}")
    model.eval()
    return model


def extract_layer_embeddings(resnet, img_tensor, layer_names):
    """
    Run img_tensor (1, 3, H, W) through ResNet and return GAP-pooled features.
    Returns dict {layer_name: (1, C)} tensor.
    """
    activations = {}
    hooks = []

    def make_hook(name):
        def hook(module, inp, out):
            # out: (1, C, h, w) — global average pool → (1, C)
            activations[name] = out.mean(dim=[2, 3]).detach().cpu()
        return hook

    for lname in layer_names:
        module = HOOK_MODULES[lname](resnet)
        hooks.append(module.register_forward_hook(make_hook(lname)))

    with torch.no_grad():
        resnet(img_tensor)

    for h in hooks:
        h.remove()

    return activations


@torch.no_grad()
def kl_score(model, Y_norm):
    """Mahalanobis score: 0.5 * mu^T K^{-1} mu for a (1, L, D) embedding."""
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
        "/local_home/vrameshl/prob-emb-checkpoints/correlated_resnet_simclr_v3_ep1000.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load GPLVM checkpoint ─────────────────────────────────────────────────
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp          = ckpt["hparams"]
    layer_names = ckpt["layer_names"]   # ['l23', 'l32', 'l35', 'l42']
    Y_mean      = ckpt["Y_mean"].to(device)
    Y_std       = ckpt["Y_std"].to(device)
    proj_Vs     = ckpt.get("proj_Vs", None)  # list of (D_l, 256) PCA matrices
    L, D        = Y_mean.shape

    sigma_min = hp.get("sigma_min", 0.3)
    gplvm = CorrelatedGPLVM(
        n=1, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "attention"),
        n_heads=hp.get("n_heads", 4),
        n_attn_layers=hp.get("n_attn_layers", 2),
        log_sigma_min=math.log(sigma_min),
    ).to(device)
    gplvm.load_state_dict(ckpt["model_state_dict"])
    gplvm.eval()
    print(f"GPLVM loaded: layers={layer_names}  sigma_min={sigma_min}")

    # PCA projections — computed from training mean per layer
    # proj_Vs[l] : (D_raw_l, 256)
    # We also need the per-layer raw means (used when projecting in load_raw_with_proj)
    # Those aren't stored separately — we load the training file to get them.
    # Simpler: re-derive from the embedding file (training was done with these projections).
    # Actually the projection in load_raw_with_proj zero-means with training mean first.
    # We stored proj_Vs but not the raw means. Let's load the training file to get them.
    train_path = "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr.pt"
    payload_train = torch.load(train_path, map_location="cpu", weights_only=False)
    raw_means = {l: payload_train["layer_embeddings"][l].float().mean(dim=0)
                 for l in layer_names}
    print("Raw training means loaded for PCA zero-centering.")

    # ── Load ResNet50-SimCLR backbone ─────────────────────────────────────────
    print("Loading ResNet50-SimCLR backbone...")
    resnet = load_resnet_simclr().to(device)
    print("  backbone loaded.")

    preprocess = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    half_preprocess = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # ── Load VisAlign image list ───────────────────────────────────────────────
    meta = torch.load(EMB_FILE, map_location="cpu", weights_only=False)
    sample_ids = meta["sample_ids"]
    labels     = meta["labels"].numpy()

    def local_path(p):
        return p.replace("/data/stonekab/repu/datasets/visalign", VISALIGN_DIR)

    def embed_and_score(img_pil, transform):
        tensor = transform(img_pil).unsqueeze(0).to(device)
        acts   = extract_layer_embeddings(resnet, tensor, layer_names)

        layers = []
        for l_idx, lname in enumerate(layer_names):
            feat = acts[lname]   # (1, C)
            if proj_Vs is not None:
                P   = proj_Vs[l_idx].to(device)             # (C, 256)
                raw = raw_means[lname].to(device)            # (C,)
                feat = ((feat.to(device) - raw) @ P).cpu()  # (1, 256)
            layers.append(feat)

        Y      = torch.stack(layers, dim=1).to(device)      # (1, L, D)
        Y_norm = (Y - Y_mean) / Y_std
        return kl_score(gplvm, Y_norm)

    # ── Score each image ──────────────────────────────────────────────────────
    whole_scores        = []
    disagreement_scores = []
    true_labels         = []
    missing = 0

    for i, sid in enumerate(sample_ids):
        path = local_path(sid)
        if not os.path.exists(path):
            missing += 1
            continue

        img   = Image.open(path).convert("RGB")
        label = int(labels[i])

        kl_whole = embed_and_score(img, preprocess)

        w, h = img.size
        top_half = img.crop((0, 0, w, h // 2))
        bot_half = img.crop((0, h // 2, w, h))
        kl_top = embed_and_score(top_half, half_preprocess)
        kl_bot = embed_and_score(bot_half, half_preprocess)
        disagree = abs(kl_top - kl_bot)

        whole_scores.append(kl_whole)
        disagreement_scores.append(disagree)
        true_labels.append(label)

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(sample_ids)}] label={label}  "
                  f"kl_whole={kl_whole:.2f}  kl_top={kl_top:.2f}  "
                  f"kl_bot={kl_bot:.2f}  |diff|={disagree:.2f}", flush=True)

    if missing:
        print(f"  Skipped {missing} images (not found locally)")

    labels_arr   = np.array(true_labels)
    whole_arr    = np.array(whole_scores)
    disagree_arr = np.array(disagreement_scores)

    def auroc(scores_ood, scores_id):
        u, _ = mannwhitneyu(scores_ood, scores_id, alternative="greater")
        return float(u) / (len(scores_ood) * len(scores_id))

    id_mask  = labels_arr == 0
    ood_mask = labels_arr == 1

    auc_whole    = auroc(whole_arr[ood_mask],    whole_arr[id_mask])
    auc_disagree = auroc(disagree_arr[ood_mask], disagree_arr[id_mask])

    print(f"\n{'Signal':<25} {'ID mean':>10} {'OOD mean':>10} {'AUROC':>8}")
    print(f"{'kl_whole':<25} {whole_arr[id_mask].mean():>10.3f} "
          f"{whole_arr[ood_mask].mean():>10.3f} {auc_whole:>8.3f}")
    print(f"{'|kl_top - kl_bot|':<25} {disagree_arr[id_mask].mean():>10.3f} "
          f"{disagree_arr[ood_mask].mean():>10.3f} {auc_disagree:>8.3f}")


if __name__ == "__main__":
    main()
