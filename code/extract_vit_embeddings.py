"""
Extract ViT-DINO layer embeddings for ImageNet-C datasets,
saving in the same .pt format as Sana's reference_embeddings_*.pt files.

Hooks the CLS token output from each of the 10 transformer blocks.

Usage:
    # ImageNet-C (all 15 corruptions, severities 1 3 5)
    conda run -n prob-emb python extract_vit_embeddings.py

    # Specific corruptions / severities
    conda run -n prob-emb python extract_vit_embeddings.py \\
        --corruptions frost gaussian_noise --severities 1 3 5
"""
import argparse
import os
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from tqdm import tqdm

IMAGENETC_ROOT = "/ewsc/ewsc/repu/data/ImageNet-C"
OUT_DIR        = "/ewsc/ewsc/repu"

IMAGENETC_CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform",
    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
    "snow", "zoom_blur",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

N_LAYERS = 10   # ViT-small/8 has 12 blocks; Sana's embeddings use blocks 1-10


def load_model():
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits8", pretrained=True)
    model.eval()
    return model


def register_hooks(model):
    """Hook CLS-token output from each transformer block."""
    buffers = {}
    hooks   = []
    for i in range(N_LAYERS):
        def make_hook(key):
            def hook(module, inp, out):
                # out is (B, N_tokens, D); CLS is token 0
                buffers[key] = out[:, 0, :].detach().cpu()
            return hook
        key = f"l{i+1}"
        hooks.append(model.blocks[i].register_forward_hook(make_hook(key)))
    return buffers, hooks


@torch.no_grad()
def extract(model, loader, device, buffers):
    layer_accum = {f"l{i+1}": [] for i in range(N_LAYERS)}
    sample_ids  = []
    idx = 0
    for imgs, _ in tqdm(loader, desc="  extracting", leave=False):
        imgs = imgs.to(device)
        model(imgs)
        for k in layer_accum:
            layer_accum[k].append(buffers[k].clone())
        sample_ids.extend([f"sample_{i}" for i in range(idx, idx + len(imgs))])
        idx += len(imgs)
    return {k: torch.cat(v, dim=0) for k, v in layer_accum.items()}, sample_ids


def save_embeddings(layer_embs, sample_ids, out_path, dataset_name):
    payload = {
        "layer_embeddings": layer_embs,
        "final_embeddings": layer_embs[f"l{N_LAYERS}"],
        "sample_ids":       sample_ids,
        "metadata": {
            "arch":          "vit",
            "training":      "dino",
            "n_references":  len(sample_ids),
            "model_type":    "transformer",
            "hook_layers":   [f"l{i+1}" for i in range(N_LAYERS)],
            "dataset":       dataset_name,
        },
    }
    torch.save(payload, out_path)
    print(f"  Saved {out_path}  (N={len(sample_ids)})")
    for k, v in sorted(layer_embs.items()):
        print(f"    {k}: {tuple(v.shape)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruptions", nargs="+", default=IMAGENETC_CORRUPTIONS)
    ap.add_argument("--severities",  nargs="+", type=int, default=[1, 3, 5])
    ap.add_argument("--batch-size",  type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if args.device
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}  |  arch: vit_dino")

    model = load_model().to(device)
    buffers, hooks = register_hooks(model)

    print("\n=== ImageNet-C ===")
    for corruption in args.corruptions:
        for severity in args.severities:
            dataset_name = f"imagenetc_{corruption}_s{severity}"
            out_path = os.path.join(OUT_DIR,
                                    f"reference_embeddings_vit_dino_{dataset_name}.pt")
            if os.path.exists(out_path):
                print(f"  Already exists, skipping: {out_path}")
                continue
            root = os.path.join(IMAGENETC_ROOT, corruption, str(severity))
            if not os.path.isdir(root):
                print(f"  WARNING: {root} not found, skipping")
                continue
            print(f"\n  {dataset_name}  ({root})")
            ds     = ImageFolder(root=root, transform=transform)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
            layer_embs, sample_ids = extract(model, loader, device, buffers)
            save_embeddings(layer_embs, sample_ids, out_path, dataset_name)

    for h in hooks:
        h.remove()
    print("\nDone.")


if __name__ == "__main__":
    main()
