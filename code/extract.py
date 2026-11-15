"""
Extract per-layer embeddings with the RepU protocol (Sana's SSL_uncertainty setup).

Encoders and layers:
  vit_dino       dino_vits16; l{n} = CLS token after blocks[n], n = 1..10
  resnet_simclr  torchvision resnet50 + SimCLR weights; bn3 of layer2[3], layer3[2],
                 layer3[5], layer4[2] (l23, l32, l35, l42), global-average-pooled
  resnet_dino    dino_resnet50; bn3 of the last block of each stage
                 (layer1[2], layer2[3], layer3[5], layer4[2] = l1..l4), global-average-pooled
  vit_aim        AIMv2-L/14 (aim.v2 load_pretrained); l{n} = mean over tokens after trunk.blocks[n],
                 n = 1..22; verified against Sana's reference_embeddings_vit_aim_random.pt (cosine 1.0000)
Transforms: bicubic Resize(256) + CenterCrop(224), no Normalize;
            ImageNet-C is already 224 x 224 (ToTensor only).
final_embeddings is always the network output.

Whole images (val / ImageNet-D / ImageNet-C), one file per dataset in --out-dir:
    python extract.py --arch vit_dino --datasets imagenet_val imagenetd imagenetc --out-dir DIR
Reference set (first n images of one of Sana's json files in /ewsc/ewsc/repu/reference_sets):
    python extract.py --arch vit_dino --ref-json .../imagenet_train_random_5000_seed2025.json --out-dir DIR
Quadrants of the reference set (add --quadrants to the line above).
Quadrants (each quadrant resized to 224 x 224) of VisAlign, 2,000 val images (seed 0)
and 500 images per ImageNet-D split, one file:
    python extract.py --arch vit_dino --quadrants --out-dir /ewsc/ewsc/repu/trajectory_gaussian/multicrop
All ImageNet-D (--imagenetd-full) or all ImageNet val (--imagenet-val-full) images, quadrants (one file):
    python extract.py --arch vit_dino --quadrants --imagenetd-full --out-dir /ewsc/ewsc/repu/trajectory_gaussian/multicrop
"""
import argparse
import json
import os
import random

import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from repu.data import DATA_DIR, ENCODERS, IMAGENETC_CORRUPTIONS, IMAGENETD_SPLITS, SEVERITIES
from repu.quadrant import QUADRANTS, crop_boxes

SIMCLR_URL = ("https://huggingface.co/lightly-ai/simclrv1-imagenet1k-resnet50-1x"
              "/resolve/main/resnet50-1x.pth")
SIMCLR_HOOKS = {"l23": ("layer2", 3), "l32": ("layer3", 2), "l35": ("layer3", 5), "l42": ("layer4", 2)}
DINO_RESNET_HOOKS = {"l1": ("layer1", 2), "l2": ("layer2", 3), "l3": ("layer3", 5), "l4": ("layer4", 2)}
AIM_LAYERS = [f"l{i}" for i in range(1, 23)]
BICUBIC = T.InterpolationMode.BICUBIC
N_QUAD_VAL, N_QUAD_D = 2000, 500


def transforms(arch=None):
    """(whole image, already-224 image, quadrant) transforms."""
    return (T.Compose([T.Resize(256, interpolation=BICUBIC), T.CenterCrop(224), T.ToTensor()]),
            T.ToTensor(),
            T.Compose([T.Resize((224, 224), interpolation=BICUBIC), T.ToTensor()]))


class AIMv2(torch.nn.Module):
    """AIMv2-L/14 via the official aim loader (as in Sana's code); l{n} = mean over tokens after trunk.blocks[n]."""
    def __init__(self, feats):
        super().__init__()
        from aim.v2.utils import load_pretrained
        self.net = load_pretrained("aimv2-large-patch14-224", backend="torch")
        for n in range(1, 23):
            self.net.trunk.blocks[n].register_forward_hook(
                lambda m, i, o, k=f"l{n}": feats.__setitem__(k, o.mean(1).float().cpu()))

    def forward(self, x):
        out = self.net(x)
        out = out[0] if isinstance(out, tuple) else out
        return out.mean(1) if out.dim() == 3 else out


def load_model(arch):
    """(network, feats dict filled on every forward, layer names)."""
    feats = {}
    if arch == "vit_aim":
        return AIMv2(feats).eval(), feats, AIM_LAYERS
    if arch == "vit_dino":
        net = torch.hub.load("facebookresearch/dino:main", "dino_vits16", pretrained=True)
        for n in range(1, 11):
            net.blocks[n].register_forward_hook(
                lambda m, i, o, k=f"l{n}": feats.__setitem__(k, o[:, 0, :].float().cpu()))
        return net.eval(), feats, [f"l{n}" for n in range(1, 11)]
    if arch == "resnet_dino":
        net, hooks = torch.hub.load("facebookresearch/dino:main", "dino_resnet50"), DINO_RESNET_HOOKS
    else:
        net, hooks = tvm.resnet50(weights=None), SIMCLR_HOOKS
        net.load_state_dict(torch.hub.load_state_dict_from_url(SIMCLR_URL, map_location="cpu")["state_dict"])
        net.fc = torch.nn.Identity()
    for k, (stage, blk) in hooks.items():
        getattr(net, stage)[blk].bn3.register_forward_hook(
            lambda m, i, o, k=k: feats.__setitem__(k, o.mean(dim=[2, 3]).float().cpu()))
    return net.eval(), feats, list(hooks)


class PartsDataset(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img = Image.open(self.items[i][1]).convert("RGB")
        box = crop_boxes(*img.size)
        return torch.stack([self.tf(img.crop(box[p])) for p in QUADRANTS]), i


def quadrant_items():
    """(dataset, path, label): 2,000 val images, VisAlign, 500 per ImageNet-D split (all seed 0)."""
    val = ImageFolder(f"{DATA_DIR}/imagenet/val").samples
    items = [("imagenet_val", val[j][0], 0)
             for j in sorted(random.Random(0).sample(range(len(val)), N_QUAD_VAL))]
    meta = torch.load(ENCODERS["vit_dino"]["visalign"], map_location="cpu", weights_only=False)
    for sid, lab in zip(meta["sample_ids"], meta["labels"].tolist()):
        p = sid.replace("/data/stonekab/repu/datasets/visalign", f"{DATA_DIR}/visalign")
        if os.path.exists(p):
            items.append(("visalign", p, int(lab)))
    for sub in IMAGENETD_SPLITS:
        s = ImageFolder(f"{DATA_DIR}/ImageNet-D/{sub}").samples
        items += [(f"imagenetd_{sub}", s[j][0], 1)
                  for j in sorted(random.Random(0).sample(range(len(s)), min(N_QUAD_D, len(s))))]
    return items


def ref_tag(ref_json, n, start=0):
    tag = os.path.basename(ref_json).replace("imagenet_train_", "").replace(".json", "")
    return tag + (f"_from{start}" if start else "") + f"_n{n}"


@torch.no_grad()
def extract_quadrants(arch, net, feats, layers, items, out):
    if os.path.exists(out):
        raise FileExistsError(out)
    store = {p: {l: [] for l in layers} for p in QUADRANTS}
    order = []
    for x, idx in DataLoader(PartsDataset(items, transforms(arch)[2]), batch_size=32, num_workers=8):
        B = x.shape[0]
        net(x.flatten(0, 1).cuda())
        for l in layers:
            f = feats[l].view(B, len(QUADRANTS), -1)
            for j, p in enumerate(QUADRANTS):
                store[p][l].append(f[:, j])
        order += idx.tolist()
    torch.save({"items": [items[i] for i in order], "layer_names": layers, "parts": QUADRANTS,
                **{p: {l: torch.cat(v) for l, v in d.items()} for p, d in store.items()}}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"Saved {out} ({len(items)} images)", flush=True)


class PathsDataset(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), i


@torch.no_grad()
def extract_reference(arch, net, feats, layers, ref_json, n, out_dir):
    """Whole-image embeddings of the first n images of one of Sana's reference-set json files."""
    out = os.path.join(out_dir, f"reference_embeddings_{ENCODERS[arch]['key']}_ref_{ref_tag(ref_json, n)}.pt")
    if os.path.exists(out):
        raise FileExistsError(out)
    paths = json.load(open(ref_json))["paths"][:n]
    acc, finals = {l: [] for l in layers}, []
    for x, _ in DataLoader(PathsDataset(paths, transforms(arch)[0]), batch_size=128, num_workers=12):
        finals.append(net(x.cuda()).float().cpu())
        for l in layers:
            acc[l].append(feats[l])
    torch.save({"layer_embeddings": {l: torch.cat(v) for l, v in acc.items()},
                "final_embeddings": torch.cat(finals), "sample_ids": paths,
                "metadata": {"arch": arch, "reference_set": ref_json, "n": n, "hook_layers": layers}},
               out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"Saved {out} ({len(paths)} images)", flush=True)


@torch.no_grad()
def extract_whole(arch, net, feats, layers, datasets, out_dir):
    whole_tf, c_tf, _ = transforms(arch)
    sets = []
    if "imagenet_val" in datasets:
        sets.append(("imagenet_val", f"{DATA_DIR}/imagenet/val", whole_tf))
    if "imagenetd" in datasets:
        sets += [(f"imagenetd_{s}", f"{DATA_DIR}/ImageNet-D/{s}", whole_tf) for s in IMAGENETD_SPLITS]
    if "imagenetc" in datasets:
        sets += [(f"imagenetc_{c}_s{s}", f"{DATA_DIR}/ImageNet-C/{c}/{s}", c_tf)
                 for c in IMAGENETC_CORRUPTIONS for s in SEVERITIES]
    for name, root, tf in sets:
        out = os.path.join(out_dir, f"reference_embeddings_{ENCODERS[arch]['key']}_{name}.pt")
        if os.path.exists(out):
            print(f"skip (exists): {out}", flush=True)
            continue
        ds = ImageFolder(root, transform=tf)
        acc, finals = {l: [] for l in layers}, []
        for x, _ in DataLoader(ds, batch_size=256, num_workers=12, pin_memory=True):
            finals.append(net(x.cuda(non_blocking=True)).float().cpu())
            for l in layers:
                acc[l].append(feats[l])
        torch.save({"layer_embeddings": {l: torch.cat(v) for l, v in acc.items()},
                    "final_embeddings": torch.cat(finals),
                    "sample_ids": [p for p, _ in ds.samples],
                    "metadata": {"arch": arch, "dataset": name, "hook_layers": layers}}, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(f"saved {name}: n={len(ds)} -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ENCODERS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=[], choices=["imagenet_val", "imagenetd", "imagenetc"])
    ap.add_argument("--quadrants", action="store_true")
    ap.add_argument("--imagenetd-full", action="store_true",
                    help="with --quadrants: embed quadrants of all ImageNet-D images (one file)")
    ap.add_argument("--imagenet-val-full", action="store_true",
                    help="with --quadrants: embed quadrants of all 50,000 ImageNet val images (one file)")
    ap.add_argument("--ref-json", default=None, help="one of Sana's reference-set json files")
    ap.add_argument("--n-ref", type=int, default=1000, help="use n images of --ref-json")
    ap.add_argument("--ref-start", type=int, default=0, help="index of the first image used (default 0)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    net, feats, layers = load_model(args.arch)
    net = net.cuda()
    if args.ref_json and args.quadrants:
        paths = json.load(open(args.ref_json))["paths"][args.ref_start:args.ref_start + args.n_ref]
        items = [("imagenet_ref", p, 0) for p in paths]
        tag = ref_tag(args.ref_json, args.n_ref, args.ref_start)
        out = os.path.join(args.out_dir, f"quadrant_embeddings_{args.arch}_ref_{tag}.pt")
        extract_quadrants(args.arch, net, feats, layers, items, out)
    elif args.ref_json:
        extract_reference(args.arch, net, feats, layers, args.ref_json, args.n_ref, args.out_dir)
    elif args.quadrants and args.imagenet_val_full:
        items = [("imagenet_val", p, 0) for p, _ in ImageFolder(f"{DATA_DIR}/imagenet/val").samples]
        out = os.path.join(args.out_dir, f"quadrant_embeddings_{args.arch}_imagenet_val_full.pt")
        extract_quadrants(args.arch, net, feats, layers, items, out)
    elif args.quadrants and args.imagenetd_full:
        items = [(f"imagenetd_{s}", p, 1) for s in IMAGENETD_SPLITS
                 for p, _ in ImageFolder(f"{DATA_DIR}/ImageNet-D/{s}").samples]
        out = os.path.join(args.out_dir, f"quadrant_embeddings_{args.arch}_imagenetd_full.pt")
        extract_quadrants(args.arch, net, feats, layers, items, out)
    elif args.quadrants:
        out = os.path.join(args.out_dir, f"quadrant_embeddings_{args.arch}.pt")
        extract_quadrants(args.arch, net, feats, layers, quadrant_items(), out)
    if args.datasets:
        extract_whole(args.arch, net, feats, layers, args.datasets, args.out_dir)


if __name__ == "__main__":
    main()
