"""
Extract only the network's final embedding (its forward output) for the baselines
(L2 norm, feature variance, log-likelihood), using the same models and transforms
as extract_sana_protocol.py.

The protocol files in embeddings_sana_protocol/ store the last *hooked layer* as
final_embeddings for vit_dino and resnet_simclr, which is not what the baselines
use. ViT-DINO's output is the normalised CLS token; ResNet's is the pooled 2048-d
feature (fc = Identity).

Output: /ewsc/ewsc/repu/embeddings_final_output/final_{arch_key}_{dataset}.pt
        {"final_embeddings": (N, D), "sample_ids": [...]}

    python extract_final_outputs.py --arch vit_dino --datasets imagenet_val imagenetd imagenetc
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

sys.path.insert(0, os.path.dirname(__file__))
from extract_sana_protocol import load_model, dataset_list, ARCH_KEY, CORRUPTIONS

OUT_DIR = "/ewsc/ewsc/repu/embeddings_final_output"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["vit_dino", "resnet_simclr"])
    ap.add_argument("--datasets", nargs="+", default=["imagenet_val", "imagenetd", "imagenetc"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    net, _, _ = load_model(args.arch)
    net.to(device).eval()

    for name, root, tf in dataset_list(args.datasets, CORRUPTIONS):
        out = os.path.join(OUT_DIR, f"final_{ARCH_KEY[args.arch]}_{name}.pt")
        if os.path.exists(out):
            print(f"skip (exists): {name}", flush=True)
            continue
        ds = ImageFolder(root, transform=tf)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        outs = [net(x.to(device, non_blocking=True)).float().cpu() for x, _ in loader]
        torch.save({"final_embeddings": torch.cat(outs), "sample_ids": [p for p, _ in ds.samples]},
                   out + ".tmp")
        os.replace(out + ".tmp", out)
        print(f"saved {name}: n={len(ds)}", flush=True)


if __name__ == "__main__":
    main()
