"""
Per-layer embeddings of 8 parts of each image (top, bot, left, right halves and
the tl, tr, bl, br quadrants) for VisAlign, the same 2,000-image ImageNet-val
subsample as extract_crop_embeddings.py (seed 0), and 500 images from each
ImageNet-D split (a shift control). Each part is resized to 224x224 (bicubic,
no Normalize), as for the half crops.

Output: /ewsc/ewsc/repu/trajectory_gaussian/multicrop/multicrop_embeddings_{arch}.pt
  {"items": [(dataset, path, label)], "layer_names": [...], "parts": PARTS,
   part: {layer: (N, D_l) float32}}

    python extract_multicrop_embeddings.py --arch vit_dino
"""
import argparse
import os
import random
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

sys.path.insert(0, os.path.dirname(__file__))
from crop_scores_all import HALF_TF, DATA_DIR
from extract_crop_embeddings import build_items
from extract_sana_protocol import load_model
from load_data import get_arch_manifest, get_layer_names

OUT_DIR = "/ewsc/ewsc/repu/trajectory_gaussian/multicrop"
PARTS = ("top", "bot", "left", "right", "tl", "tr", "bl", "br")
N_D = 500


def boxes(w, h):
    w2, h2 = w // 2, h // 2
    return {"top": (0, 0, w, h2), "bot": (0, h2, w, h), "left": (0, 0, w2, h), "right": (w2, 0, w, h),
            "tl": (0, 0, w2, h2), "tr": (w2, 0, w, h2), "bl": (0, h2, w2, h), "br": (w2, h2, w, h)}


class MultiCropDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img = Image.open(self.items[i][1]).convert("RGB")
        b = boxes(*img.size)
        return torch.stack([HALF_TF(img.crop(b[p])) for p in PARTS]), i


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["vit_dino", "resnet_simclr", "resnet_dino"])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"multicrop_embeddings_{args.arch}.pt")
    if os.path.exists(out):
        raise FileExistsError(out)

    layer_names = get_layer_names(get_arch_manifest(args.arch)["train"])
    net, feats, layers = load_model(args.arch)
    assert list(layers) == list(layer_names), (layers, layer_names)
    net = net.cuda()

    items = build_items(2000, 0)
    for sub in ("background", "material", "texture"):
        s = ImageFolder(f"{DATA_DIR}/ImageNet-D/{sub}").samples
        idx = sorted(random.Random(0).sample(range(len(s)), min(N_D, len(s))))
        items += [(f"imagenetd_{sub}", s[j][0], 1) for j in idx]
    print(f"{args.arch}: {len(items)} images x {len(PARTS)} parts", flush=True)

    store = {p: {l: [] for l in layer_names} for p in PARTS}
    order = []
    for x, idx in DataLoader(MultiCropDataset(items), batch_size=32, num_workers=8):
        B = x.shape[0]
        net(x.flatten(0, 1).cuda())                     # (B*8, 3, 224, 224), part-major within image
        for l in layer_names:
            f = feats[l].float().cpu().view(B, len(PARTS), -1)
            for j, p in enumerate(PARTS):
                store[p][l].append(f[:, j])
        order += idx.tolist()
    torch.save({"items": [items[i] for i in order], "layer_names": layer_names, "parts": PARTS,
                **{p: {l: torch.cat(v) for l, v in d.items()} for p, d in store.items()}}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
