"""
Per-dataset AUROC for the main method (GCCA alignment + matrix-normal / ICM over
depth) at fixed Q, for every ImageNet-D split and every ImageNet-C corruption x
severity, against ImageNet val. Writes per_set_{arch}.csv (new file only).

    python final_method_per_set.py --arch resnet_dino
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from trajectory_gaussian_scores import load_layers, mn_score, EMB_DIR, ARCH_FILE_KEY
from export_kl_scores import _build_datasets
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

OUT_DIR = "/ewsc/ewsc/repu/trajectory_gaussian"
QS = [10, 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCH_FILE_KEY))
    args = ap.parse_args()
    out = os.path.join(OUT_DIR, f"per_set_{args.arch}.csv")
    if os.path.exists(out):
        raise FileExistsError(out)

    tp = get_arch_manifest(args.arch)["train"]
    ln = get_layer_names(tp)
    train = load_layers(tp, ln)
    means = [t.mean(0) for t in train]
    cen = [t - m for t, m in zip(train, means)]
    models = {}
    for q in QS:
        al = Aligner("gcca", cen, q)
        models[f"gcca_mn_Q{q}"] = (al, *fit_mn(al(cen)))

    scores = {}
    for lab, p in _build_datasets(ARCH_FILE_KEY[args.arch], EMB_DIR):
        if os.path.exists(p):
            c = [t - m for t, m in zip(load_layers(p, ln), means)]
            scores[lab] = {k: mn_score(al(c), K, S) for k, (al, K, S) in models.items()}
            print(f"  scored {lab}", flush=True)
    idv = scores.pop("imagenet_val")
    with open(out, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset"] + list(models))
        for ds, d in scores.items():
            w.writerow([ds] + [f"{auroc(d[k], idv[k]):.4f}" for k in models])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
