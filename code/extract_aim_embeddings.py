"""
Extract AIM2 per-layer embeddings for a dataset.

Uses the cached HuggingFace model at /ewsc/ewsc/repu/hf_cache and
outputs a .pt file matching the format of reference_embeddings_vit_aim.pt.

Per-layer representation: mean-pool over all patch tokens (AIM2 has no CLS).

Usage:
    # Re-extract VisAlign test set with all 22 layers
    python extract_aim_embeddings.py \
        --dataset visalign \
        --out /ewsc/ewsc/repu/reference_embeddings_vit_aim_test_L22.pt

    # Extract imagenet_val subset
    python extract_aim_embeddings.py \
        --dataset imagenet_val \
        --out /ewsc/ewsc/repu/aim_embeddings_imagenet_val.pt
"""

import argparse
import os
import sys

import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

HF_CACHE   = "/ewsc/ewsc/repu/hf_cache"
MODEL_ID   = "apple/aimv2-large-patch14-224"
CKPT_PATH  = (
    f"{HF_CACHE}/models--apple--aimv2-large-patch14-224"
    "/snapshots/fcb5093a9c5b3efb7db5acee213849967fd18210/model.safetensors"
)

# Layers to extract (matching the training reference file, blocks 0-21)
HOOK_LAYERS = [f"l{i}" for i in range(1, 23)]   # l1 .. l22

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

VISALIGN_DIR = "/ewsc/ewsc/repu/data/visalign"
IMAGENET_VAL_DIR = "/ewsc/ewsc/repu/data/imagenet/val"


def _remap_hf_to_aimv2(hf_sd):
    """
    Remap HF safetensors keys (encoder.layers.N.X) to aim_v2 keys (trunk.blocks.N.Y).
    Also concatenates separate q/k/v proj weights into a single qkv weight.
    """
    remap = {}
    qkv = {}   # N → {q|k|v: tensor}

    for k, v in hf_sd.items():
        if k == "rms_norm.weight":
            remap["trunk.post_trunk_norm.weight"] = v
        elif k == "embeddings.patch_embed.weight":
            remap["preprocessor.patchifier.proj.weight"] = v
        elif k == "embeddings.patch_embed.bias":
            remap["preprocessor.patchifier.proj.bias"] = v
        elif k == "embeddings.rms_norm.weight":
            remap["preprocessor.patchifier.norm.weight"] = v
        elif k == "embeddings.position_embedding.weight":
            remap["preprocessor.pos_embed"] = v.unsqueeze(0)   # (N,D)→(1,N,D)
        elif k.startswith("encoder.layers."):
            parts = k.split(".")   # encoder, layers, N, sub, param
            N    = parts[2]
            rest = ".".join(parts[3:])
            dst  = f"trunk.blocks.{N}"
            if rest == "rms_norm1.weight":
                remap[f"{dst}.norm_1.weight"] = v
            elif rest == "rms_norm2.weight":
                remap[f"{dst}.norm_2.weight"] = v
            elif rest == "attention.out_proj.weight":
                remap[f"{dst}.attn.proj.weight"] = v
            elif rest == "ffn.up_proj.weight":
                remap[f"{dst}.mlp.fc1.weight"] = v
            elif rest == "ffn.down_proj.weight":
                remap[f"{dst}.mlp.fc2.weight"] = v
            elif rest == "ffn.gate_proj.weight":
                remap[f"{dst}.mlp.fc3.weight"] = v
            elif rest in ("attention.q_proj.weight",
                          "attention.k_proj.weight",
                          "attention.v_proj.weight"):
                which = rest.split(".")[1][0]   # q / k / v
                qkv.setdefault(N, {})[which] = v

    for N, qkv_dict in qkv.items():
        Q, K, V = qkv_dict["q"], qkv_dict["k"], qkv_dict["v"]
        remap[f"trunk.blocks.{N}.attn.qkv.weight"] = torch.cat([Q, K, V], dim=0)

    return remap


def load_aim2(device):
    from aim.v2.torch.models import aimv2_large
    from safetensors.torch import load_file

    model = aimv2_large(img_size=224)
    hf_sd = load_file(CKPT_PATH, device="cpu")
    sd    = _remap_hf_to_aimv2(hf_sd)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  [warn] unexpected keys: {unexpected[:3]}")

    model.eval().to(device)
    return model


preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


@torch.no_grad()
def embed_image(model, img_pil, device):
    """Returns dict {layer_name: (D,) tensor} and (D,) final embedding."""
    x = preprocess(img_pil).unsqueeze(0).to(device)
    # output_features=True → returns (final_tokens, tuple_of_per_block_features)
    final_tokens, all_features = model(x, output_features=True)
    # all_features[i]: (1, N_patches, D) — output after block i
    layer_embs = {}
    for i, lname in enumerate(HOOK_LAYERS):
        h = all_features[i]                              # (1, N, D)
        layer_embs[lname] = h.squeeze(0).mean(dim=0).cpu()   # (D,)
    final = final_tokens.squeeze(0).mean(dim=0).cpu()   # (D,) after post_trunk_norm
    return layer_embs, final


def collect_visalign(model, device):
    """Collect VisAlign embeddings with labels from Sana's reference file."""
    import torch as _torch
    ref = _torch.load(
        "/ewsc/ewsc/repu/reference_embeddings_vit_aim_test.pt",
        map_location="cpu", weights_only=False,
    )
    sample_ids = ref["sample_ids"]
    labels     = ref["labels"]

    def local_path(p):
        return p.replace("/data/stonekab/repu/datasets/visalign", VISALIGN_DIR)

    all_layers = {ln: [] for ln in HOOK_LAYERS}
    all_final  = []
    kept_ids   = []
    kept_labels = []

    for i, sid in enumerate(sample_ids):
        path = local_path(sid)
        if not os.path.exists(path):
            print(f"  [skip] {path}")
            continue
        img = Image.open(path).convert("RGB")
        layer_embs, final = embed_image(model, img, device)
        for ln in HOOK_LAYERS:
            all_layers[ln].append(layer_embs[ln])
        all_final.append(final)
        kept_ids.append(sid)
        kept_labels.append(labels[i].item())
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(sample_ids)}]", flush=True)

    return {
        "layer_embeddings": {ln: torch.stack(all_layers[ln]) for ln in HOOK_LAYERS},
        "final_embeddings": torch.stack(all_final),
        "sample_ids": kept_ids,
        "labels": torch.tensor(kept_labels, dtype=torch.int64),
        "metadata": {
            "arch": "vit", "training": "aim",
            "n_references": len(kept_ids),
            "model_type": "transformer",
            "hook_layers": HOOK_LAYERS,
        },
    }


def collect_imagenet_val(model, device, max_n=50000):
    import pathlib, random
    val_dir = pathlib.Path(IMAGENET_VAL_DIR)
    paths = sorted(val_dir.rglob("*.JPEG")) + sorted(val_dir.rglob("*.jpg"))
    random.seed(42)
    random.shuffle(paths)
    paths = paths[:max_n]

    all_layers = {ln: [] for ln in HOOK_LAYERS}
    all_final  = []
    kept_ids   = []

    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        layer_embs, final = embed_image(model, img, device)
        for ln in HOOK_LAYERS:
            all_layers[ln].append(layer_embs[ln])
        all_final.append(final)
        kept_ids.append(str(p))
        if (i + 1) % 500 == 0:
            print(f"  [{i+1}/{len(paths)}]", flush=True)

    return {
        "layer_embeddings": {ln: torch.stack(all_layers[ln]) for ln in HOOK_LAYERS},
        "final_embeddings": torch.stack(all_final),
        "sample_ids": kept_ids,
        "metadata": {
            "arch": "vit", "training": "aim",
            "n_references": len(kept_ids),
            "model_type": "transformer",
            "hook_layers": HOOK_LAYERS,
            "dataset": "imagenet_val",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["visalign", "imagenet_val"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-n", type=int, default=50000)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    print("Loading AIM2 model...", flush=True)
    model = load_aim2(device)
    print(f"Model loaded. Extracting {args.dataset}...", flush=True)

    if args.dataset == "visalign":
        payload = collect_visalign(model, device)
    else:
        payload = collect_imagenet_val(model, device, max_n=args.max_n)

    torch.save(payload, args.out)
    print(f"Saved {args.out}  ({payload['layer_embeddings'][HOOK_LAYERS[0]].shape[0]} samples)")


if __name__ == "__main__":
    main()
