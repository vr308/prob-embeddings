"""
Fit RepU on the reference set and score ImageNet val, ImageNet-D and ImageNet-C.

Outputs (in --out-dir; existing files are never overwritten):
  scores_{arch}.csv   dataset, sample_idx, score
                      (sample_idx = row of the dataset's embedding file, i.e. sorted ImageFolder order)
  summary_{arch}.csv  dataset, n_samples, mean_score, std_score, auroc, auroc_std
                      (auroc = P(score on the set > score on ImageNet val), Mann-Whitney;
                       auroc_std from 200 bootstrap resamples; both blank for val)
Higher score = more uncertain.

    python score.py --arch vit_aim --out-dir /ewsc/ewsc/repu/uncertainty_scores_v4 \
        --ref /ewsc/ewsc/repu/reference_embeddings_vit_aim_random.pt --n-ref 1000
"""
import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from repu.data import DATASETS, ENCODERS, auroc, auroc_bootstrap, emb_path, layer_names, load_layers
from repu.model import RepU

STATE = {}


def score_set(name):
    s = STATE["model"].score(load_layers(emb_path(STATE["arch"], name), STATE["layers"]))
    if name == "imagenet_val":
        return name, s, None, None
    return name, s, auroc(s, STATE["val"]), auroc_bootstrap(s, STATE["val"])[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ENCODERS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref", default=None, help="reference-set embedding file (default: ENCODERS[arch]['ref'])")
    ap.add_argument("--n-ref", type=int, default=None, help="fit on the first n reference images only")
    ap.add_argument("--q", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out_scores = os.path.join(args.out_dir, f"scores_{args.arch}.csv")
    out_summary = os.path.join(args.out_dir, f"summary_{args.arch}.csv")
    for p in (out_scores, out_summary):
        if os.path.exists(p):
            raise FileExistsError(p)

    ref = args.ref or ENCODERS[args.arch]["ref"]
    names = layer_names(ref)
    STATE.update(arch=args.arch, layers=names, model=RepU(load_layers(ref, names, slice(args.n_ref)), q=args.q))
    print(f"{args.arch}: fitted on {ref} (first {args.n_ref or 'all'} images, layers {names}, Q={args.q})", flush=True)

    sets = [d for d in DATASETS if os.path.exists(emb_path(args.arch, d))]
    STATE["val"] = score_set("imagenet_val")[1]
    results = {"imagenet_val": (STATE["val"], None, None)}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for name, s, a, sd in pool.imap_unordered(score_set, sets[1:]):
            results[name] = (s, a, sd)
            print(f"  {name:<34} n={len(s):>6}  auroc={a:.4f} ± {sd:.4f}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    pd.concat([pd.DataFrame({"dataset": d, "sample_idx": np.arange(len(results[d][0])), "score": results[d][0]})
               for d in sets]).to_csv(out_scores, index=False, float_format="%.6f")
    pd.DataFrame([{"dataset": d, "n_samples": len(results[d][0]),
                   "mean_score": f"{results[d][0].mean():.4f}", "std_score": f"{results[d][0].std():.4f}",
                   "auroc": "" if results[d][1] is None else f"{results[d][1]:.4f}",
                   "auroc_std": "" if results[d][2] is None else f"{results[d][2]:.4f}"}
                  for d in sets]).to_csv(out_summary, index=False)
    print(f"Saved {out_scores}\nSaved {out_summary}")


if __name__ == "__main__":
    main()
