"""
RepU-paper baselines (as in SSL_uncertainty/baselines.py) on ImageNet-D and
ImageNet-C, from stored final embeddings:
  L2 Norm           score = ||e||
  Feature Variance  score = var(e) over its entries
  Log-Likelihood    score = -log N(e; mu, Sigma + 1e-3 I), fitted on the 1k reference
                    set's final embeddings (Sana's reference files)
AUROC of each set against ImageNet val. Prints one line per set:
    BASE imagenetc_fog_s3 norm=0.512 fv=0.508 ll=0.601

Sources of final embeddings (all are the network output):
  vit_aim       Sana's mean-pooled files in /ewsc/ewsc/repu
  resnet_dino   embeddings_sana_protocol/ (stores the true output for this arch)
  vit_dino, resnet_simclr  embeddings_final_output/ (extract_final_outputs.py)

Output: uncertainty_scores_v3/baselines/baselines_{arch}.csv  (dataset, method, auroc)
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys

import numpy as np
import torch
from torch.distributions import MultivariateNormal

sys.path.insert(0, os.path.dirname(__file__))
from export_kl_scores import IMAGENETC_CORRUPTIONS, SEVERITIES
from summarise_kl_scores import auroc

R = "/ewsc/ewsc/repu"
SOURCES = {
    "vit_aim": (f"{R}/reference_embeddings_vit_aim_imagenet.pt",
                lambda d: f"{R}/reference_embeddings_vit_aim_{d}.pt"),
    "resnet_dino": (f"{R}/reference_embeddings_resnet50_dino.pt",
                    lambda d: f"{R}/embeddings_sana_protocol/reference_embeddings_resnet50_dino_{d}.pt"),
    "vit_dino": (f"{R}/reference_embeddings_vit_dino_imagenet.pt",
                 lambda d: f"{R}/embeddings_final_output/final_vit_dino_{d}.pt"),
    "resnet_simclr": (f"{R}/reference_embeddings_resnet50_simclr.pt",
                      lambda d: f"{R}/embeddings_final_output/final_resnet50_simclr_{d}.pt"),
}
OUT_DIR = f"{R}/uncertainty_scores_v3/baselines"
STATE = {}


def final(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["final_embeddings"].double()


def scores(e):
    return {"norm": e.norm(dim=1).numpy(),
            "fv": e.var(dim=1, unbiased=False).numpy(),
            "ll": (-STATE["dist"].log_prob(e)).numpy()}


def job(name):
    s = scores(final(STATE["path"](name)))
    return name, {k: auroc(s[k], STATE["val"][k]) for k in s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(SOURCES))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = os.path.join(OUT_DIR, f"baselines_{args.arch}.csv")
    if os.path.exists(out):
        raise FileExistsError(out)
    ref_path, path = SOURCES[args.arch]
    ref = final(ref_path)
    mu = ref.mean(0)
    X = ref - mu
    sigma = X.T @ X / (len(ref) - 1) + 1e-3 * torch.eye(ref.shape[1], dtype=torch.float64)
    STATE.update(dist=MultivariateNormal(mu, sigma), path=path)
    STATE["val"] = scores(final(path("imagenet_val")))

    names = ([f"imagenetd_{s}" for s in ("background", "material", "texture")]
             + [f"imagenetc_{c}_s{s}" for c in IMAGENETC_CORRUPTIONS for s in SEVERITIES])
    names = [n for n in names if os.path.exists(path(n))]
    print(f"START {args.arch}: {len(names)} sets", flush=True)
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for name, a in pool.imap_unordered(job, names):
            rows += [(name, m, a[m]) for m in ("norm", "fv", "ll")]
            print(f"BASE {args.arch} {name} norm={a['norm']:.3f} fv={a['fv']:.3f} ll={a['ll']:.3f}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "auroc"])
        w.writerows(sorted((n, m, f"{a:.4f}") for n, m, a in rows))
    print(f"FINISHED {args.arch}: saved {out}", flush=True)


if __name__ == "__main__":
    main()
