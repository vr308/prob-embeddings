"""
Whole-image and top/bottom-crop GPLVM scores on ImageNet-val (subsample),
ImageNet-D and VisAlign, so the VisAlign crop signal can be compared on every dataset.

Output: /ewsc/ewsc/repu/uncertainty_scores/crop_scores_{arch}.csv
Columns: dataset, path, label, kl_whole, kl_top, kl_bot

Usage:
    python crop_scores_all.py --arch vit_dino
    python crop_scores_all.py --arch resnet_simclr
"""

import argparse
import csv
import math
import os
import random
import sys

import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

sys.path.insert(0, os.path.dirname(__file__))
from correlated_gplvm_run import CorrelatedGPLVM

DATA_DIR  = "/ewsc/ewsc/repu/data"
OUT_DIR   = "/ewsc/ewsc/repu/uncertainty_scores"
CKPT_DIR  = "/local_home/vrameshl/prob-emb-checkpoints"
SIMCLR_URL = ("https://huggingface.co/lightly-ai/simclrv1-imagenet1k-resnet50-1x"
              "/resolve/main/resnet50-1x.pth")

CKPTS = {
    "vit_dino":      f"{CKPT_DIR}/correlated_vit_dino_v2_ep1000.pt",
    "resnet_simclr": f"{CKPT_DIR}/correlated_resnet_simclr_v3_ep1000.pt",
}
SIMCLR_TRAIN_EMB = "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr.pt"
VISALIGN_META    = "/ewsc/ewsc/repu/reference_embeddings_vit_dino_visalign.pt"

# Must match the pipeline that produced the GPLVM training embeddings (Sana's SSL_uncertainty):
# bicubic resize, no mean/std normalisation.
BICUBIC  = T.InterpolationMode.BICUBIC
WHOLE_TF = T.Compose([T.Resize(256, interpolation=BICUBIC), T.CenterCrop(224), T.ToTensor()])
HALF_TF  = T.Compose([T.Resize((224, 224), interpolation=BICUBIC), T.ToTensor()])

RESNET_HOOKS = {"l23": ("layer2", 3), "l32": ("layer3", 2),
                "l35": ("layer3", 5), "l42": ("layer4", 2)}


class CropDataset(Dataset):
    def __init__(self, items):
        self.items = items   # list of (dataset, path, label)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, path, _ = self.items[i]
        img = Image.open(path).convert("RGB")
        w, h = img.size
        top = img.crop((0, 0, w, h // 2))
        bot = img.crop((0, h // 2, w, h))
        return WHOLE_TF(img), HALF_TF(top), HALF_TF(bot), i


def build_items(n_val, seed):
    items = []
    val = ImageFolder(f"{DATA_DIR}/imagenet/val")
    idx = sorted(random.Random(seed).sample(range(len(val.samples)), n_val))
    items += [("imagenet_val", val.samples[j][0], 0) for j in idx]
    for sub in ["background", "material", "texture"]:
        ds = ImageFolder(f"{DATA_DIR}/ImageNet-D/{sub}")
        items += [(f"imagenetd_{sub}", p, 1) for p, _ in ds.samples]
    meta = torch.load(VISALIGN_META, map_location="cpu", weights_only=False)
    for sid, lab in zip(meta["sample_ids"], meta["labels"].tolist()):
        p = sid.replace("/data/stonekab/repu/datasets/visalign", f"{DATA_DIR}/visalign")
        if os.path.exists(p):
            items.append(("visalign", p, int(lab)))
    return items


def load_gplvm(ckpt, device):
    hp = ckpt["hparams"]
    L, D = ckpt["Y_mean"].shape
    model = CorrelatedGPLVM(
        n=1, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L, hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "mlp"),
        n_heads=hp.get("n_heads", 4), n_attn_layers=hp.get("n_attn_layers", 2),
        log_sigma_min=math.log(hp.get("sigma_min", 0.3)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def load_backbone(arch, layer_names, device):
    feats = {}
    if arch == "vit_dino":
        net = torch.hub.load("facebookresearch/dino:main", "dino_vits16", pretrained=True)
        for i, blk in enumerate(net.blocks):
            name = f"l{i}"
            if name in layer_names:
                blk.register_forward_hook(
                    lambda m, inp, out, name=name: feats.__setitem__(name, out[:, 0, :]))
    else:
        net = tvm.resnet50(weights=None)
        state = torch.hub.load_state_dict_from_url(SIMCLR_URL, map_location="cpu")["state_dict"]
        net.load_state_dict(state)
        net.fc = torch.nn.Identity()
        for name in layer_names:
            stage, blk = RESNET_HOOKS[name]
            getattr(net, stage)[blk].bn3.register_forward_hook(
                lambda m, inp, out, name=name: feats.__setitem__(name, out.mean(dim=[2, 3])))
    return net.eval().to(device), feats


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(CKPTS))
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPTS[args.arch], map_location="cpu", weights_only=False)
    layer_names = ckpt["layer_names"]
    Y_mean, Y_std = ckpt["Y_mean"].to(device), ckpt["Y_std"].to(device)
    gplvm = load_gplvm(ckpt, device)
    K_inv = torch.linalg.inv(gplvm.prior.kernel_matrix())

    proj = None
    if ckpt.get("proj_Vs") is not None:
        train = torch.load(SIMCLR_TRAIN_EMB, map_location="cpu", weights_only=False)
        proj = [(train["layer_embeddings"][l].float().mean(dim=0).to(device), P.float().to(device))
                for l, P in zip(layer_names, ckpt["proj_Vs"])]
        del train

    net, feats = load_backbone(args.arch, layer_names, device)

    def score(x):
        net(x.to(device, non_blocking=True))
        layers = [feats[l].float() for l in layer_names]
        if proj is not None:
            layers = [(f - m) @ P for f, (m, P) in zip(layers, proj)]
        Y = (torch.stack(layers, dim=1) - Y_mean) / Y_std
        _, mu, _ = gplvm.encoder(Y)
        mu_p = mu.permute(0, 2, 1)
        return (0.5 * (mu_p @ K_inv * mu_p).sum(dim=(1, 2))).cpu()

    items = build_items(args.n_val, args.seed)
    counts = {}
    for d, _, _ in items:
        counts[d] = counts.get(d, 0) + 1
    print(f"arch={args.arch}  items={counts}", flush=True)

    loader = DataLoader(CropDataset(items), batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=True)
    out_path = os.path.join(OUT_DIR, f"crop_scores_{args.arch}.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "path", "label", "kl_whole", "kl_top", "kl_bot"])
        for b, (xw, xt, xb, idx) in enumerate(loader):
            sw, st, sb = score(xw), score(xt), score(xb)
            for k, i in enumerate(idx.tolist()):
                d, p, lab = items[i]
                w.writerow([d, p, lab, f"{sw[k]:.6f}", f"{st[k]:.6f}", f"{sb[k]:.6f}"])
            if b % 20 == 0:
                print(f"  batch {b}/{len(loader)}", flush=True)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
