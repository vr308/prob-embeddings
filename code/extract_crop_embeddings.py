"""
Save per-layer embeddings of whole images and their top/bottom halves (same
transforms and hooks as crop_scores_all.py) for VisAlign and an ImageNet-val
subsample, so any trajectory model can score the crops.

Output: /ewsc/ewsc/repu/trajectory_gaussian/crop_embeddings_{arch}.pt
  {"items": [(dataset, path, label)], "layer_names": [...],
   "whole"/"top"/"bot": {layer: (N, D_l) float32}}

    python extract_crop_embeddings.py --arch vit_dino
"""
import argparse
import os
import random
import sys

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

sys.path.insert(0, os.path.dirname(__file__))
from crop_scores_all import CropDataset, load_backbone, DATA_DIR, VISALIGN_META
from extract_sana_protocol import load_model as load_protocol_model
from load_data import get_arch_manifest, get_layer_names

OUT_DIR = "/ewsc/ewsc/repu/trajectory_gaussian"


def build_items(n_val, seed):
    val = ImageFolder(f"{DATA_DIR}/imagenet/val")
    idx = sorted(random.Random(seed).sample(range(len(val.samples)), n_val))
    items = [("imagenet_val", val.samples[j][0], 0) for j in idx]
    meta = torch.load(VISALIGN_META, map_location="cpu", weights_only=False)
    for sid, lab in zip(meta["sample_ids"], meta["labels"].tolist()):
        p = sid.replace("/data/stonekab/repu/datasets/visalign", f"{DATA_DIR}/visalign")
        if os.path.exists(p):
            items.append(("visalign", p, int(lab)))
    return items


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["vit_dino", "resnet_simclr", "resnet_dino"])
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = os.path.join(OUT_DIR, f"crop_embeddings_{args.arch}.pt")
    if os.path.exists(out):
        raise FileExistsError(out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer_names = get_layer_names(get_arch_manifest(args.arch)["train"])
    if args.arch == "resnet_dino":
        # Verified ResNet-DINO hooks (bn3 of the last block per stage) live in
        # extract_sana_protocol.py; crop_scores_all.py only knows ViT/SimCLR.
        net, feats, _ = load_protocol_model(args.arch)
        net = net.to(device)
    else:
        net, feats = load_backbone(args.arch, layer_names, device)
    items = build_items(args.n_val, args.seed)
    print(f"{args.arch}: {sum(d == 'visalign' for d, _, _ in items)} VisAlign, "
          f"{sum(d == 'imagenet_val' for d, _, _ in items)} val", flush=True)

    store = {k: {l: [] for l in layer_names} for k in ("whole", "top", "bot")}
    order = []
    loader = DataLoader(CropDataset(items), batch_size=64, num_workers=8)
    for xw, xt, xb, idx in loader:
        for key, x in (("whole", xw), ("top", xt), ("bot", xb)):
            net(x.to(device))
            for l in layer_names:
                store[key][l].append(feats[l].float().cpu())
        order += idx.tolist()
    torch.save({"items": [items[i] for i in order], "layer_names": layer_names,
                **{k: {l: torch.cat(v) for l, v in d.items()} for k, d in store.items()}}, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
