"""
VisAlign half-crop scores for the main method, fixed settings for every backbone.

Two-level Gaussian in GCCA space (same alignment + matrix-normal as the main method):
  typicality   s_typ  = matrix-normal NLL of the whole image (between-image model)
  consistency  s_cons = matrix-normal NLL of Y_top - Y_bot under a within-image
                        model fitted on 1,000 clean ImageNet-val images
  combined     max of the two percentiles, each measured against the other
               1,000 held-out val images ("flag if either is unusual")
Reference (no model): cosine distance between the halves, averaged over layers.

AUROC on VisAlign: label 1 vs label 0. Writes visalign_final_summary.csv.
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

OUT = "/ewsc/ewsc/repu/trajectory_gaussian/visalign_final_summary.csv"
ARCHS = ["vit_dino", "resnet_simclr", "resnet_dino"]
QS = [10, 20]


def percentile_vs(ref, s):
    """Fraction of reference scores below each score (empirical CDF)."""
    ref = np.sort(ref)
    return np.searchsorted(ref, s, side="right") / len(ref)


def main():
    if os.path.exists(OUT):
        raise FileExistsError(OUT)
    rows = []
    for arch in ARCHS:
        tp = get_arch_manifest(arch)["train"]
        ln = get_layer_names(tp)
        train = load_layers(tp, ln)
        means = [t.mean(0) for t in train]
        cen = [t - m for t, m in zip(train, means)]
        ce = torch.load(f"/ewsc/ewsc/repu/trajectory_gaussian/crop_embeddings_{arch}.pt",
                        map_location="cpu", weights_only=False)
        ds = np.array([d for d, _, _ in ce["items"]])
        lab = np.array([l for _, _, l in ce["items"]])
        get = lambda k: [ce[k][l].double().numpy() - m for l, m in zip(ln, means)]
        W, T, B = get("whole"), get("top"), get("bot")
        val = np.where(ds == "imagenet_val")[0]
        np.random.default_rng(0).shuffle(val)
        fit_idx, hold_idx = val[:1000], val[1000:]
        y1 = (ds == "visalign") & (lab == 1)
        y0 = (ds == "visalign") & (lab == 0)

        cos = np.mean([1 - np.sum(t * b, 1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(b, axis=1))
                       for t, b in zip(T, B)], 0)
        rows.append((arch, "raw_cosine_halves", "", auroc(cos[y1], cos[y0])))

        for q in QS:
            al = Aligner("gcca", cen, q)
            K, S = fit_mn(al(cen))
            D = al(T) - al(B)
            Kw, Sw = fit_mn(D[fit_idx])
            s_typ = mn_score(al(W), K, S)
            s_cons = mn_score(D, Kw, Sw)
            s_comb = np.maximum(percentile_vs(s_typ[hold_idx], s_typ),
                                percentile_vs(s_cons[hold_idx], s_cons))
            for name, s in [("typicality_whole", s_typ), ("consistency_halves", s_cons),
                            ("combined_max_percentile", s_comb)]:
                rows.append((arch, name, q, auroc(s[y1], s[y0])))
        for r in rows[-7:]:
            print(f"{r[0]:<14} {r[1]:<24} Q={r[2]!s:<3} VisAlign AUROC={r[3]:.3f}", flush=True)
    with open(OUT, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "score", "Q", "visalign_auroc"])
        w.writerows([(a, n, q, f"{x:.4f}") for a, n, q, x in rows])
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
