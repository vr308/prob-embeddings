"""
RepU-paper baselines on the FINAL embedding, reimplemented from
SSL_uncertainty/baselines.py so they can be scored on ImageNet-C as well:

  ll    -log N(e; mu, Sigma + 1e-3 I), Gaussian fitted on the 1k reference
        final embeddings (unbiased covariance), as in baselines.py "ll"
  norm  L2 norm of e (higher norm = lower uncertainty, so score = -norm)
  fv    variance of the entries of e

AUROC of each shifted set vs ImageNet val. Writes only to a new file.

    python final_embedding_baselines.py --arch vit_dino
"""
import argparse
import csv
import os
import sys

import torch
from torch.distributions import MultivariateNormal

sys.path.insert(0, os.path.dirname(__file__))
from export_kl_scores import _build_datasets
from load_data import get_arch_manifest
from summarise_kl_scores import auroc

EMB_DIR = "/ewsc/ewsc/repu/embeddings_sana_protocol"
OUT_DIR = "/ewsc/ewsc/repu/trajectory_gaussian"
ARCH_FILE_KEY = {"resnet_simclr": "resnet50_simclr", "vit_dino": "vit_dino"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=list(ARCH_FILE_KEY))
    args = p.parse_args()
    out_path = os.path.join(OUT_DIR, f"final_baselines_{args.arch}.csv")
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; refusing to overwrite")

    ref = torch.load(get_arch_manifest(args.arch)["train"], map_location="cpu",
                     weights_only=False)["final_embeddings"].double()
    mu = ref.mean(0)
    X = ref - mu
    sigma = X.T @ X / (len(ref) - 1) + 1e-3 * torch.eye(ref.shape[1], dtype=torch.float64)
    dist = MultivariateNormal(mu, sigma)

    def score(e):
        e = e.double()
        return {"ll": (-dist.log_prob(e)).numpy(),
                "norm": (-e.norm(dim=1)).numpy(),
                "fv": e.var(dim=1, unbiased=False).numpy()}

    scores = {}
    for label, path in _build_datasets(ARCH_FILE_KEY[args.arch], EMB_DIR):
        if os.path.exists(path):
            e = torch.load(path, map_location="cpu", weights_only=False)["final_embeddings"]
            scores[label] = score(e)
            print(f"  scored {label}", flush=True)

    id_s = scores.pop("imagenet_val")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "ll", "norm", "fv"])
        for ds, d in scores.items():
            w.writerow([ds] + [f"{auroc(d[m], id_s[m]):.4f}" for m in ("ll", "norm", "fv")])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
