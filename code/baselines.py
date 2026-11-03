"""
RepU-paper baselines (as in SSL_uncertainty/baselines.py) on ImageNet-D and ImageNet-C,
from each encoder's final embedding e (the network output):
  norm  score = ||e||
  fv    score = variance of the entries of e
  ll    score = -log N(e; mu, Sigma + 1e-3 I), Gaussian fitted on the reference set's final embeddings
AUROC of each set against ImageNet val.

Output: {out-dir}/baselines_{arch}.csv  (dataset, method, auroc); never overwritten.

    python baselines.py --arch resnet_dino --out-dir /ewsc/ewsc/repu/uncertainty_scores_v4/baselines
"""
import argparse
import csv
import multiprocessing as mp
import os

import torch
from torch.distributions import MultivariateNormal

from repu.data import DATASETS, ENCODERS, R, auroc, emb_path

# The protocol files of vit_dino and resnet_simclr store the last hooked layer as
# final_embeddings, so their network outputs were extracted separately.
FINAL_OUTPUT_DIR = f"{R}/embeddings_final_output"
STATE = {}


def final_path(arch, dataset):
    if arch in ("vit_dino", "resnet_simclr"):
        return f"{FINAL_OUTPUT_DIR}/final_{ENCODERS[arch]['key']}_{dataset}.pt"
    return emb_path(arch, dataset)


def final(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["final_embeddings"].double()


def scores(e):
    return {"norm": e.norm(dim=1).numpy(),
            "fv": e.var(dim=1, unbiased=False).numpy(),
            "ll": (-STATE["dist"].log_prob(e)).numpy()}


def job(name):
    s = scores(final(final_path(STATE["arch"], name)))
    return name, {k: auroc(s[k], STATE["val"][k]) for k in s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ENCODERS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = os.path.join(args.out_dir, f"baselines_{args.arch}.csv")
    if os.path.exists(out):
        raise FileExistsError(out)

    ref = final(ENCODERS[args.arch]["ref"])
    mu = ref.mean(0)
    X = ref - mu
    sigma = X.T @ X / (len(ref) - 1) + 1e-3 * torch.eye(ref.shape[1], dtype=torch.float64)
    STATE.update(arch=args.arch, dist=MultivariateNormal(mu, sigma))
    STATE["val"] = scores(final(final_path(args.arch, "imagenet_val")))

    names = [d for d in DATASETS[1:] if os.path.exists(final_path(args.arch, d))]
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for name, a in pool.imap_unordered(job, names):
            rows += [(name, m, a[m]) for m in ("norm", "fv", "ll")]
            print(f"{args.arch} {name:<34} norm={a['norm']:.3f} fv={a['fv']:.3f} ll={a['ll']:.3f}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "auroc"])
        w.writerows(sorted((n, m, f"{a:.4f}") for n, m, a in rows))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
