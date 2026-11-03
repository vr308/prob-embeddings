"""
Extract layer embeddings with the exact protocol used for the GPLVM training
embeddings (Sana's SSL_uncertainty repo), verified to reproduce her stored files:

  vit_dino       dino_vits16, l{n} = CLS token of blocks[n], n = 1..10
  resnet_simclr  torchvision resnet50 + SimCLR weights (checkpoint["state_dict"]),
                 hooks on layer2[3]/layer3[2]/layer3[5]/layer4[2] .bn3, global-avg-pooled
  resnet_dino    torch.hub dino_resnet50, l1..l4 = .bn3 of the LAST block of each stage
                 (layer1[2]/layer2[3]/layer3[5]/layer4[2]), global-avg-pooled; verified
                 against Sana's reference_embeddings_resnet50_dino_test.pt (cosine 1.0000).
                 final_embeddings = network output (2048-d pooled feature).
  transforms     ImageNet-val / ImageNet-D: bicubic Resize(256) + CenterCrop(224) + ToTensor
                 ImageNet-C (already 224x224):  ToTensor
                 No mean/std normalisation.

Usage:
    python extract_sana_protocol.py --arch vit_dino --datasets imagenet_val
    python extract_sana_protocol.py --arch resnet_simclr --datasets imagenetc --corruptions fog snow
"""

import argparse
import os

import torch
import torchvision.models as tvm
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

DATA_DIR = "/ewsc/ewsc/repu/data"
OUT_DIR  = "/ewsc/ewsc/repu/embeddings_sana_protocol"
SIMCLR_URL = ("https://huggingface.co/lightly-ai/simclrv1-imagenet1k-resnet50-1x"
              "/resolve/main/resnet50-1x.pth")
ARCH_KEY = {"vit_dino": "vit_dino", "resnet_simclr": "resnet50_simclr",
            "resnet_dino": "resnet50_dino"}

CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform", "fog", "frost",
    "gaussian_noise", "glass_blur", "impulse_noise", "jpeg_compression",
    "motion_blur", "pixelate", "shot_noise", "snow", "zoom_blur",
]
SEVERITIES = [1, 3, 5]

RESIZE_CROP = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                         T.CenterCrop(224), T.ToTensor()])
TENSOR_ONLY = T.ToTensor()

SIMCLR_HOOKS = {"l23": ("layer2", 3), "l32": ("layer3", 2),
                "l35": ("layer3", 5), "l42": ("layer4", 2)}
DINO_RESNET_HOOKS = {"l1": ("layer1", 2), "l2": ("layer2", 3),
                     "l3": ("layer3", 5), "l4": ("layer4", 2)}
# Archs whose final_embeddings is the network output; the others keep the
# original behaviour (last hooked layer) so existing files stay reproducible.
FINAL_FROM_OUTPUT = {"resnet_dino"}


def load_model(arch):
    feats = {}
    if arch == "vit_dino":
        net = torch.hub.load("facebookresearch/dino:main", "dino_vits16", pretrained=True)
        layers = [f"l{n}" for n in range(1, 11)]
        for n in range(1, 11):
            net.blocks[n].register_forward_hook(
                lambda m, i, o, k=f"l{n}": feats.__setitem__(k, o[:, 0, :].float().cpu()))
    elif arch == "resnet_dino":
        net = torch.hub.load("facebookresearch/dino:main", "dino_resnet50")
        layers = list(DINO_RESNET_HOOKS)
        for k, (stage, blk) in DINO_RESNET_HOOKS.items():
            getattr(net, stage)[blk].bn3.register_forward_hook(
                lambda m, i, o, k=k: feats.__setitem__(k, o.mean(dim=[2, 3]).float().cpu()))
    else:
        net = tvm.resnet50(weights=None)
        state = torch.hub.load_state_dict_from_url(SIMCLR_URL, map_location="cpu")["state_dict"]
        net.load_state_dict(state)
        net.fc = torch.nn.Identity()
        layers = list(SIMCLR_HOOKS)
        for k, (stage, blk) in SIMCLR_HOOKS.items():
            getattr(net, stage)[blk].bn3.register_forward_hook(
                lambda m, i, o, k=k: feats.__setitem__(k, o.mean(dim=[2, 3]).float().cpu()))
    return net.eval(), feats, layers


def dataset_list(names, corruptions):
    out = []
    if "imagenet_val" in names:
        out.append(("imagenet_val", f"{DATA_DIR}/imagenet/val", RESIZE_CROP))
    if "imagenetd" in names:
        for sub in ["background", "material", "texture"]:
            out.append((f"imagenetd_{sub}", f"{DATA_DIR}/ImageNet-D/{sub}", RESIZE_CROP))
    if "imagenetc" in names:
        for c in corruptions:
            for s in SEVERITIES:
                out.append((f"imagenetc_{c}_s{s}", f"{DATA_DIR}/ImageNet-C/{c}/{s}", TENSOR_ONLY))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCH_KEY))
    ap.add_argument("--datasets", nargs="+", default=["imagenet_val", "imagenetc"],
                    choices=["imagenet_val", "imagenetc", "imagenetd"])
    ap.add_argument("--corruptions", nargs="+", default=CORRUPTIONS)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=12)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    net, feats, layers = load_model(args.arch)
    net.to(device)

    for name, root, tf in dataset_list(args.datasets, args.corruptions):
        out_path = os.path.join(OUT_DIR, f"reference_embeddings_{ARCH_KEY[args.arch]}_{name}.pt")
        if os.path.exists(out_path):
            print(f"skip (exists): {out_path}", flush=True)
            continue
        ds = ImageFolder(root, transform=tf)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        acc = {l: [] for l in layers}
        finals = []
        for x, _ in tqdm(loader, desc=name, mininterval=30):
            out = net(x.to(device, non_blocking=True))
            for l in layers:
                acc[l].append(feats[l])
            finals.append(out.float().cpu())
        emb = {l: torch.cat(v) for l, v in acc.items()}
        torch.save({
            "layer_embeddings": emb,
            "final_embeddings": torch.cat(finals) if args.arch in FINAL_FROM_OUTPUT else emb[layers[-1]],
            "sample_ids": [p for p, _ in ds.samples],
            "metadata": {"arch": args.arch, "dataset": name, "n_references": len(ds),
                         "hook_layers": layers, "protocol": "sana_ssl_uncertainty"},
        }, out_path + ".tmp")
        os.replace(out_path + ".tmp", out_path)
        print(f"saved {name}: n={len(ds)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
