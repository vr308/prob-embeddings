"""
Extract ResNet50 layer embeddings for ImageNet-D and ImageNet-C datasets,
saving in the same .pt format as Sana's reference_embeddings_*.pt files.

Supports resnet_dino and resnet_simclr.
Hooks the 4 residual stages: layer1→l1, layer2→l2, layer3→l3, layer4→l4.

Usage:
    # ImageNet-D only (default)
    conda run -n prob-emb python extract_resnet_embeddings.py --arch resnet_dino

    # ImageNet-C only
    conda run -n prob-emb python extract_resnet_embeddings.py --arch resnet_dino --dataset imagenetc

    # Specific corruption types / severities
    conda run -n prob-emb python extract_resnet_embeddings.py --arch resnet_dino \\
        --dataset imagenetc --corruptions frost gaussian_noise --severities 1 3 5

    # Both ImageNet-D and ImageNet-C
    conda run -n prob-emb python extract_resnet_embeddings.py --arch resnet_dino --dataset all
"""
import argparse
import os
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from tqdm import tqdm

IMAGENETD_ROOT = "/ewsc/ewsc/repu/data/ImageNet-D"
IMAGENETC_ROOT = "/ewsc/ewsc/repu/data/ImageNet-C"
OUT_DIR        = "/ewsc/ewsc/repu"

IMAGENETD_SPLITS = ["background", "material", "texture"]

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


def load_model(arch):
    if arch == "resnet_dino":
        model = torch.hub.load("facebookresearch/dino:main", "dino_resnet50", pretrained=True)
        arch_key = "resnet50_dino"
    elif arch == "resnet_simclr":
        url = ("https://huggingface.co/lightly-ai/simclrv1-imagenet1k-resnet50-1x"
               "/resolve/main/resnet50-1x.pth")
        ckpt = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        import torchvision.models as tvm
        model = tvm.resnet50(pretrained=False)
        state = {k.replace("backbone.", ""): v for k, v in ckpt.items()
                 if k.startswith("backbone.")}
        if not state:
            state = {k: v for k, v in ckpt.items() if "fc" not in k}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"SimCLR load — missing: {len(missing)}, unexpected: {len(unexpected)}")
        arch_key = "resnet50_simclr"
    else:
        raise ValueError(f"Unknown arch: {arch}")
    model.eval()
    return model, arch_key


RESNET_HOOKS = {
    # l{stage}{block_idx} naming from Sana's SSL repo (embedding_inspect.py).
    # Hooks are placed on .bn3 (pre-residual-add, pre-ReLU) to match the
    # reference_embeddings_resnet50_simclr.pt training files exactly.
    "resnet_simclr": [
        ("layer2", 3, "l23"),   # layer2[3].bn3 → 512D
        ("layer3", 2, "l32"),   # layer3[2].bn3 → 1024D
        ("layer3", 5, "l35"),   # layer3[5].bn3 → 1024D
        ("layer4", 2, "l42"),   # layer4[2].bn3 → 2048D
    ],
    # ResNet-DINO training files use stage-boundary (full-block) hooks
    "resnet_dino": [
        ("layer1", -1, "l1"),
        ("layer2", -1, "l2"),
        ("layer3", -1, "l3"),
        ("layer4", -1, "l4"),
    ],
}


def register_hooks(model, arch):
    buffers = {}
    hooks   = []
    hook_spec = RESNET_HOOKS.get(arch, RESNET_HOOKS["resnet_dino"])
    use_bn3 = (arch == "resnet_simclr")
    for stage_name, block_idx, key in hook_spec:
        stage  = getattr(model, stage_name)
        block  = stage[block_idx]
        module = block.bn3 if use_bn3 else block
        def make_hook(k):
            def hook(module, inp, out):
                buffers[k] = out.mean(dim=[2, 3]).detach().cpu()
            return hook
        hooks.append(module.register_forward_hook(make_hook(key)))
    return buffers, hooks, [spec[2] for spec in hook_spec]


@torch.no_grad()
def extract(model, loader, device, buffers, layer_keys):
    layer_accum = {k: [] for k in layer_keys}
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


def save_embeddings(layer_embs, sample_ids, out_path, arch, training, dataset_name):
    last_key = sorted(layer_embs.keys())[-1]
    payload = {
        "layer_embeddings": layer_embs,
        "final_embeddings": layer_embs[last_key],
        "sample_ids":       sample_ids,
        "metadata": {
            "arch":          arch,
            "training":      training,
            "n_references":  len(sample_ids),
            "model_type":    "conv",
            "hook_layers":   sorted(layer_embs.keys()),
            "dataset":       dataset_name,
        },
    }
    torch.save(payload, out_path)
    print(f"  Saved {out_path}  (N={len(sample_ids)})")
    for k, v in layer_embs.items():
        print(f"    {k}: {tuple(v.shape)}")


def run_imagenetd(model, arch_key, training, device, buffers, layer_keys,
                  batch_size, num_workers, splits, overwrite=False):
    print("\n=== ImageNet-D ===")
    for split in splits:
        dataset_name = f"imagenetd_{split}"
        out_path = os.path.join(OUT_DIR, f"reference_embeddings_{arch_key}_{dataset_name}.pt")
        if os.path.exists(out_path) and not overwrite:
            print(f"  Already exists, skipping: {out_path}")
            continue
        root = os.path.join(IMAGENETD_ROOT, split)
        print(f"\n  {dataset_name}  ({root})")
        ds     = ImageFolder(root=root, transform=transform)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
        layer_embs, sample_ids = extract(model, loader, device, buffers, layer_keys)
        save_embeddings(layer_embs, sample_ids, out_path, "resnet50", training, dataset_name)


def run_imagenetc(model, arch_key, training, device, buffers, layer_keys,
                  batch_size, num_workers, corruptions, severities, overwrite=False):
    print("\n=== ImageNet-C ===")
    for corruption in corruptions:
        for severity in severities:
            dataset_name = f"imagenetc_{corruption}_s{severity}"
            out_path = os.path.join(OUT_DIR,
                                    f"reference_embeddings_{arch_key}_{dataset_name}.pt")
            if os.path.exists(out_path) and not overwrite:
                print(f"  Already exists, skipping: {out_path}")
                continue
            root = os.path.join(IMAGENETC_ROOT, corruption, str(severity))
            if not os.path.isdir(root):
                print(f"  WARNING: {root} not found, skipping")
                continue
            print(f"\n  {dataset_name}  ({root})")
            ds     = ImageFolder(root=root, transform=transform)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=True)
            layer_embs, sample_ids = extract(model, loader, device, buffers, layer_keys)
            save_embeddings(layer_embs, sample_ids, out_path, "resnet50", training, dataset_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch",    default="resnet_dino",
                    choices=["resnet_dino", "resnet_simclr"])
    ap.add_argument("--dataset", default="imagenetd",
                    choices=["imagenetd", "imagenetc", "all"],
                    help="Which OOD datasets to extract (default: imagenetd)")
    ap.add_argument("--corruptions", nargs="+", default=IMAGENETC_CORRUPTIONS,
                    help="ImageNet-C corruption types (default: all 15)")
    ap.add_argument("--severities",  nargs="+", type=int, default=[1, 2, 3, 4, 5],
                    help="ImageNet-C severity levels (default: 1 2 3 4 5)")
    ap.add_argument("--splits", nargs="+", default=IMAGENETD_SPLITS,
                    help="ImageNet-D splits (default: background material texture)")
    ap.add_argument("--batch-size",  type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing output files")
    args = ap.parse_args()

    device = torch.device(args.device if args.device
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}  |  arch: {args.arch}  |  dataset: {args.dataset}")

    model, arch_key = load_model(args.arch)
    model = model.to(device)
    buffers, hooks, layer_keys = register_hooks(model, args.arch)
    training = args.arch.split("_")[1]
    print(f"Hook layers: {layer_keys}")

    if args.dataset in ("imagenetd", "all"):
        run_imagenetd(model, arch_key, training, device, buffers, layer_keys,
                      args.batch_size, args.num_workers, args.splits,
                      overwrite=args.overwrite)

    if args.dataset in ("imagenetc", "all"):
        run_imagenetc(model, arch_key, training, device, buffers, layer_keys,
                      args.batch_size, args.num_workers,
                      args.corruptions, args.severities,
                      overwrite=args.overwrite)

    for h in hooks:
        h.remove()
    print("\nDone.")


if __name__ == "__main__":
    main()
