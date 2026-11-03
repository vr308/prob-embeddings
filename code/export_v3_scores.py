"""
Export per-image uncertainty scores and summaries for the current method
(GCCA alignment + matrix-normal / ICM over depth, Q = 10) in the same format as
uncertainty_scores/kl_scores_* and kl_summary_*.

Output folder: /ewsc/ewsc/repu/uncertainty_scores_v3/
  scores_{arch}.csv   dataset, sample_idx, score
                      (sample_idx = row order of the matching embedding file in
                       embeddings_sana_protocol/, i.e. sorted ImageFolder order)
  summary_{arch}.csv  dataset, n_samples, mean_score, std_score, auroc
                      (auroc = P(score_dataset > score_imagenet_val); blank for val)
Higher score = more uncertain.

    python export_v3_scores.py --arch vit_dino
    # AIMv2: Sana's refreshed files live in /ewsc/ewsc/repu, not embeddings_sana_protocol
    python export_v3_scores.py --arch vit_aim --emb-dir /ewsc/ewsc/repu \
        --train-path /ewsc/ewsc/repu/reference_embeddings_vit_aim_imagenet.pt \
        --only imagenet_val imagenetd
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from trajectory_gaussian_scores import load_layers, mn_score, EMB_DIR, ARCH_FILE_KEY
from export_kl_scores import _build_datasets
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

OUT_DIR = "/ewsc/ewsc/repu/uncertainty_scores_v3"
Q = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCH_FILE_KEY))
    ap.add_argument("--emb-dir", default=EMB_DIR, help="folder holding the test embeddings")
    ap.add_argument("--train-path", default=None,
                    help="reference-set file (default: the arch's manifest entry)")
    ap.add_argument("--only", nargs="+", default=None,
                    help="score only datasets whose name starts with one of these prefixes")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    score_path = os.path.join(OUT_DIR, f"scores_{args.arch}.csv")
    summary_path = os.path.join(OUT_DIR, f"summary_{args.arch}.csv")
    for p in (score_path, summary_path):
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists; refusing to overwrite")

    tp = args.train_path or get_arch_manifest(args.arch)["train"]
    ln = get_layer_names(tp)
    train = load_layers(tp, ln)
    means = [t.mean(0) for t in train]
    al = Aligner("gcca", [t - m for t, m in zip(train, means)], Q)
    K, S = fit_mn(al([t - m for t, m in zip(train, means)]))
    print(f"{args.arch}: layers={ln}  Q={Q}", flush=True)

    scores = {}
    with open(score_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "sample_idx", "score"])
        for label, path in _build_datasets(ARCH_FILE_KEY[args.arch], args.emb_dir):
            if args.only and not label.startswith(tuple(args.only)):
                continue
            if not os.path.exists(path):
                print(f"  [skip] {label} — file not found", flush=True)
                continue
            s = mn_score(al([t - m for t, m in zip(load_layers(path, ln), means)]), K, S)
            scores[label] = s
            w.writerows([label, i, f"{v:.6f}"] for i, v in enumerate(s))
            print(f"  {label:<36} n={len(s):>6}  mean={s.mean():.3f}", flush=True)

    id_s = scores["imagenet_val"]
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n_samples", "mean_score", "std_score", "auroc"])
        for ds, s in scores.items():
            auc = "" if ds == "imagenet_val" else f"{auroc(s, id_s):.4f}"
            w.writerow([ds, len(s), f"{s.mean():.4f}", f"{s.std():.4f}", auc])
    print(f"Saved {score_path}\nSaved {summary_path}")


if __name__ == "__main__":
    main()
