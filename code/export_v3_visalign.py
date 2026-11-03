"""
Export VisAlign per-image scores for the current method to uncertainty_scores_v3/.

Half-crop consistency (the VisAlign score): in the GCCA space of the main method
(Q = 10), each image's top and bottom halves give trajectories Y_top, Y_bot; the
score is the matrix-normal NLL of Y_top - Y_bot under a within-image model fitted
on 1,000 clean ImageNet-val images (same split, seed 0, as final_visalign_crops.py).

Outputs (new files only):
  visalign_scores_{arch}.csv   path, label, score_consistency
  visalign_summary.csv         arch, n_label0, n_label1, mean/std per label, auroc
"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from trajectory_gaussian_scores import load_layers, mn_score
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

OUT_DIR = "/ewsc/ewsc/repu/uncertainty_scores_v3"
ARCHS = ["vit_dino", "resnet_simclr", "resnet_dino"]
Q = 10


def main():
    summary_path = os.path.join(OUT_DIR, "visalign_summary.csv")
    if os.path.exists(summary_path):
        raise FileExistsError(summary_path)
    summary = []
    for arch in ARCHS:
        out = os.path.join(OUT_DIR, f"visalign_scores_{arch}.csv")
        if os.path.exists(out):
            raise FileExistsError(out)
        tp = get_arch_manifest(arch)["train"]
        ln = get_layer_names(tp)
        train = load_layers(tp, ln)
        means = [t.mean(0) for t in train]
        cen = [t - m for t, m in zip(train, means)]
        ce = torch.load(f"/ewsc/ewsc/repu/trajectory_gaussian/crop_embeddings_{arch}.pt",
                        map_location="cpu", weights_only=False)
        items = ce["items"]
        ds = np.array([d for d, _, _ in items])
        get = lambda k: [ce[k][l].double().numpy() - m for l, m in zip(ln, means)]
        T, B = get("top"), get("bot")
        val = np.where(ds == "imagenet_val")[0]
        np.random.default_rng(0).shuffle(val)
        fit_idx = val[:1000]

        al = Aligner("gcca", cen, Q)
        K, S = fit_mn(al(cen))
        D = al(T) - al(B)
        Kw, Sw = fit_mn(D[fit_idx])
        s_cons = mn_score(D, Kw, Sw)

        va = np.where(ds == "visalign")[0]
        lab = np.array([items[i][2] for i in va])
        with open(out, "x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "score_consistency"])
            for i in va:
                w.writerow([items[i][1], items[i][2], f"{s_cons[i]:.6f}"])
        c = s_cons[va]
        row = [arch, int((lab == 0).sum()), int((lab == 1).sum()),
               c[lab == 0].mean(), c[lab == 0].std(), c[lab == 1].mean(), c[lab == 1].std(),
               auroc(c[lab == 1], c[lab == 0])]
        summary.append(row)
        print(f"{arch}: consistency AUROC={row[7]:.3f}", flush=True)

    with open(summary_path, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "n_label0", "n_label1", "mean_consistency_label0", "std_consistency_label0",
                    "mean_consistency_label1", "std_consistency_label1",
                    "auroc_consistency"])
        w.writerows([r[:3] + [f"{x:.4f}" for x in r[3:]] for r in summary])
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
