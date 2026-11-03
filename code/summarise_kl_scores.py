"""
Summarise per-image KL score CSVs into one summary file per architecture.

Output: kl_summary_{arch}.csv
Columns: dataset, n_samples, mean_kl, std_kl, auroc
  - auroc = P(KL_dataset > KL_imagenet_val) via Mann-Whitney
  - imagenet_val rows are included with auroc = NaN (it's the ID baseline)

Usage:
    python summarise_kl_scores.py --arch vit_dino
    python summarise_kl_scores.py --arch all
"""

import argparse
import csv
import os
import numpy as np
from collections import defaultdict
from scipy.stats import mannwhitneyu

ARCHS    = ["resnet_dino", "resnet_simclr", "vit_dino", "vit_aim"]
SCORE_DIR = "/ewsc/ewsc/repu/uncertainty_scores"

# Per-arch VisAlign AUROC (from visalign_crop_disagreement.py runs).
# Keyed by arch; values are (kl_whole_auroc, disagree_auroc) or None.
# Earlier crop-disagreement runs used a backbone pipeline that did not match the
# GPLVM training embeddings, so no VisAlign AUROCs are currently valid.
VISALIGN_AUROC = {
    "vit_dino":      None,
    "vit_aim":       None,
    "resnet_dino":   None,
    "resnet_simclr": None,
}


def load_scores(arch):
    path = os.path.join(SCORE_DIR, f"kl_scores_{arch}.csv")
    scores = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            scores[row["dataset"]].append(float(row["kl"]))
    return {k: np.array(v) for k, v in scores.items()}


def auroc(ood, id_):
    u, _ = mannwhitneyu(ood, id_, alternative="greater")
    return float(u) / (len(ood) * len(id_))


def summarise(arch):
    print(f"Loading {arch}...", flush=True)
    scores = load_scores(arch)

    if "imagenet_val" not in scores:
        print(f"  [skip] no imagenet_val rows found in {arch} CSV")
        return

    id_arr = scores["imagenet_val"]
    datasets = sorted(scores.keys())

    out_path = os.path.join(SCORE_DIR, f"kl_summary_{arch}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "n_samples", "mean_kl", "std_kl", "auroc"])

        for ds in datasets:
            arr = scores[ds]
            if ds == "imagenet_val":
                auc = ""   # ID baseline — no AUROC against itself
            else:
                auc = f"{auroc(arr, id_arr):.4f}"
            writer.writerow([ds, len(arr), f"{arr.mean():.4f}", f"{arr.std():.4f}", auc])
            print(f"  {ds:<40} n={len(arr):>6}  mean={arr.mean():.2f}  auroc={auc}", flush=True)

        # Append VisAlign rows from standalone script results
        va = VISALIGN_AUROC.get(arch)
        if va is not None:
            whole_auc, disagree_auc = va
            writer.writerow(["visalign_whole",    "", "", "", f"{whole_auc:.4f}"])
            writer.writerow(["visalign_disagree", "", "", "", f"{disagree_auc:.4f}"])
            print(f"  {'visalign_whole':<40} auroc={whole_auc:.4f}", flush=True)
            print(f"  {'visalign_disagree':<40} auroc={disagree_auc:.4f}", flush=True)

    print(f"Saved: {out_path}\n")


def main():
    global SCORE_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="all",
                        choices=ARCHS + ["all"])
    parser.add_argument("--score-dir", default=SCORE_DIR)
    args = parser.parse_args()
    SCORE_DIR = args.score_dir

    targets = ARCHS if args.arch == "all" else [args.arch]
    for arch in targets:
        csv_path = os.path.join(SCORE_DIR, f"kl_scores_{arch}.csv")
        if not os.path.exists(csv_path):
            print(f"[skip] {csv_path} not found")
            continue
        summarise(arch)


if __name__ == "__main__":
    main()
