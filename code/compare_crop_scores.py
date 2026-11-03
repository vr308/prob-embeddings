"""
AUROC of whole-image vs crop-based signals, alongside the existing exported scores.

ImageNet-D rows: OOD = that split, ID = imagenet_val subsample.
VisAlign row:    OOD = chimeric (label 1), ID = normal (label 0).

Usage:
    python compare_crop_scores.py --arch vit_dino
"""

import argparse
import csv
import os

import numpy as np
from scipy.stats import mannwhitneyu

SCORE_DIR = "/ewsc/ewsc/repu/uncertainty_scores"
DATASETS  = ["imagenetd_background", "imagenetd_material", "imagenetd_texture", "visalign"]


def auroc(ood, id_):
    u, _ = mannwhitneyu(ood, id_, alternative="greater")
    return float(u) / (len(ood) * len(id_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(SCORE_DIR, f"crop_scores_{args.arch}.csv"))))
    existing = {r["dataset"]: r["auroc"] for r in
                csv.DictReader(open(os.path.join(SCORE_DIR, f"kl_summary_{args.arch}.csv")))}
    existing["visalign"] = existing.get("visalign_disagree", "")

    def signals(sub):
        w = np.array([float(r["kl_whole"]) for r in sub])
        t = np.array([float(r["kl_top"]) for r in sub])
        b = np.array([float(r["kl_bot"]) for r in sub])
        return {"whole": w, "crop_mean": (t + b) / 2, "crop_max": np.maximum(t, b),
                "abs_diff": np.abs(t - b)}

    val = signals([r for r in rows if r["dataset"] == "imagenet_val"])
    names = ["whole", "crop_mean", "crop_max", "abs_diff"]
    out_path = os.path.join(SCORE_DIR, f"crop_summary_{args.arch}.csv")
    with open(out_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "n_ood", "n_id", "existing_auroc"] + [f"auroc_{n}" for n in names])
        print(f"{'dataset':<22}{'existing':>9}" + "".join(f"{n:>11}" for n in names))
        for ds in DATASETS:
            sub = [r for r in rows if r["dataset"] == ds]
            if ds == "visalign":
                ood = signals([r for r in sub if r["label"] == "1"])
                id_ = signals([r for r in sub if r["label"] == "0"])
            else:
                ood, id_ = signals(sub), val
            aucs = [auroc(ood[n], id_[n]) for n in names]
            n_ood, n_id = len(ood["whole"]), len(id_["whole"])
            wr.writerow([ds, n_ood, n_id, existing.get(ds, "")] + [f"{a:.4f}" for a in aucs])
            ex = existing.get(ds, "")
            ex = f"{float(ex):.3f}" if ex else "-"
            print(f"{ds:<22}{ex:>9}" + "".join(f"{a:>11.3f}" for a in aucs))
    print(f"ID val (n={len(val['whole'])}): whole {val['whole'].mean():.2f}±{val['whole'].std():.2f}  "
          f"|top-bot| {val['abs_diff'].mean():.2f}±{val['abs_diff'].std():.2f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
