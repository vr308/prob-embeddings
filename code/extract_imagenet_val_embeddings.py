"""
Extract layer embeddings for the ImageNet validation set for all three
architectures (vit_dino, resnet_dino, resnet_simclr), saving in the standard
reference_embeddings_{arch}_{dataset}.pt format.

Usage:
    conda run -n prob-emb python extract_imagenet_val_embeddings.py
    conda run -n prob-emb python extract_imagenet_val_embeddings.py --arch vit_dino
    conda run -n prob-emb python extract_imagenet_val_embeddings.py --max-images 5000
"""
import argparse, os, sys
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

VAL_DIR = "/ewsc/ewsc/repu/data/imagenet/val"
OUT_DIR = "/ewsc/ewsc/repu"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ── ViT-DINO ────────────────────────────────────────────────────────────────

def extract_vit(device, max_images, batch_size, num_workers):
    print("\n=== ViT-DINO ===")
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits8", pretrained=True)
    model.eval().to(device)

    buffers, hooks = {}, []
    for i in range(10):
        def make_hook(key):
            def hook(m, inp, out): buffers[key] = out[:, 0, :].detach().cpu()
            return hook
        h = model.blocks[i].register_forward_hook(make_hook(f"l{i+1}"))
        hooks.append(h)

    ds = ImageFolder(root=VAL_DIR, transform=transform)
    if max_images and max_images < len(ds):
        import random; idx = random.sample(range(len(ds)), max_images)
        ds = Subset(ds, sorted(idx))

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    layer_embs  = {f"l{i+1}": [] for i in range(10)}
    sample_ids  = []

    with torch.no_grad():
        for i, (imgs, _) in enumerate(tqdm(loader, desc="vit_dino val")):
            model(imgs.to(device))
            for k in layer_embs:
                layer_embs[k].append(buffers[k].clone())
            start = i * batch_size
            end   = start + imgs.shape[0]
            sample_ids.extend([f"val_{j}" for j in range(start, end)])

    for h in hooks: h.remove()

    layer_embs = {k: torch.cat(v) for k, v in layer_embs.items()}
    out_path = os.path.join(OUT_DIR, "reference_embeddings_vit_dino_imagenet_val.pt")
    torch.save({
        "layer_embeddings": layer_embs,
        "final_embeddings": layer_embs["l10"],
        "sample_ids": sample_ids,
        "metadata": {"arch": "vit", "training": "dino",
                     "n_references": len(sample_ids),
                     "hook_layers": list(layer_embs.keys()),
                     "label_classes": None},
    }, out_path)
    n = len(sample_ids)
    print(f"  Saved {n} samples → {out_path}")
    del model


# ── ResNet (shared logic for dino + simclr) ─────────────────────────────────

RESNET_HOOKS = {
    "resnet_dino": [
        ("layer1", -1, "l1"),
        ("layer2", -1, "l2"),
        ("layer3", -1, "l3"),
        ("layer4", -1, "l4"),
    ],
    "resnet_simclr": [
        ("layer2",  3, "l23"),
        ("layer3",  2, "l32"),
        ("layer3",  5, "l35"),
        ("layer4",  2, "l42"),
    ],
}


def load_resnet(arch):
    if arch == "resnet_dino":
        model = torch.hub.load("facebookresearch/dino:main",
                               "dino_resnet50", pretrained=True)
        arch_key = "resnet50_dino"
    else:
        url = ("https://huggingface.co/lightly-ai/simclrv1-imagenet1k-resnet50-1x"
               "/resolve/main/resnet50-1x.pth")
        import torchvision.models as tvm
        model = tvm.resnet50(pretrained=False)
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        model.load_state_dict(state, strict=False)
        arch_key = "resnet50_simclr"
    model.eval()
    return model, arch_key


def extract_resnet(arch, device, max_images, batch_size, num_workers):
    print(f"\n=== {arch} ===")
    model, arch_key = load_resnet(arch)
    model.to(device)

    hook_specs = RESNET_HOOKS[arch]
    buffers, hooks = {}, []
    for stage_name, block_idx, label in hook_specs:
        stage = getattr(model, stage_name)
        block = stage[block_idx]
        def make_hook(key):
            def hook(m, inp, out):
                # Global average pool spatial dims → (B, C)
                buffers[key] = out.mean(dim=[2, 3]).detach().cpu()
            return hook
        h = block.register_forward_hook(make_hook(label))
        hooks.append(h)

    ds = ImageFolder(root=VAL_DIR, transform=transform)
    if max_images and max_images < len(ds):
        import random; idx = random.sample(range(len(ds)), max_images)
        ds = Subset(ds, sorted(idx))

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    layer_names = [spec[2] for spec in hook_specs]
    layer_embs  = {l: [] for l in layer_names}
    sample_ids  = []

    with torch.no_grad():
        for i, (imgs, _) in enumerate(tqdm(loader, desc=f"{arch} val")):
            model(imgs.to(device))
            for l in layer_names:
                layer_embs[l].append(buffers[l].clone())
            start = i * batch_size
            end   = start + imgs.shape[0]
            sample_ids.extend([f"val_{j}" for j in range(start, end)])

    for h in hooks: h.remove()

    layer_embs = {k: torch.cat(v) for k, v in layer_embs.items()}
    out_path = os.path.join(OUT_DIR, f"reference_embeddings_{arch_key}_imagenet_val.pt")
    torch.save({
        "layer_embeddings": layer_embs,
        "final_embeddings": layer_embs[layer_names[-1]],
        "sample_ids": sample_ids,
        "metadata": {"arch": arch, "n_references": len(sample_ids),
                     "hook_layers": layer_names, "label_classes": None},
    }, out_path)
    print(f"  Saved {len(sample_ids)} samples → {out_path}")
    del model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="all",
                    choices=["all", "vit_dino", "resnet_dino", "resnet_simclr"])
    ap.add_argument("--max-images", type=int, default=None,
                    help="Subsample val set (default: all 50k)")
    ap.add_argument("--batch-size",  type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device",      default=None)
    args = ap.parse_args()

    device = torch.device(args.device if args.device
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}  |  val dir: {VAL_DIR}")

    archs = (["vit_dino", "resnet_dino", "resnet_simclr"]
             if args.arch == "all" else [args.arch])

    for arch in archs:
        if arch == "vit_dino":
            extract_vit(device, args.max_images, args.batch_size, args.num_workers)
        else:
            extract_resnet(arch, device, args.max_images, args.batch_size, args.num_workers)

    print("\nDone.")


if __name__ == "__main__":
    main()
