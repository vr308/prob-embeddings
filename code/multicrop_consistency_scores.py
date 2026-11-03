"""
Multi-part consistency scores: the half-crop consistency score extended to more parts.

For a set of parts P (m parts), each image gives aligned trajectories Y_j (L x Q),
j in P (GCCA + reference means of the main method). Deviations from the image's
part mean, D_j = Y_j - mean_j Y_j, are pooled over parts and over 1,000 clean
ImageNet-val images to fit a within-image matrix-normal (K_w, Sigma_w).
  sum  = sum_j  NLL(D_j)   (overall disagreement between parts)
  max  = max_j  NLL(D_j)   (one part that disagrees with the rest)
For P = {top, bot} the sum score equals the existing half-crop score up to a
constant factor, so its AUROC reproduces visalign_final_summary.csv.
Reference (no model): mean pairwise cosine distance between parts, layer-averaged.

AUROC: VisAlign label 1 vs 0; control: each ImageNet-D split (500 images) vs the
other 1,000 held-out val images.
Output: trajectory_gaussian/multicrop/multicrop_summary.csv
"""
import csv
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from trajectory_gaussian_scores import load_layers, mn_score
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

DIR = "/ewsc/ewsc/repu/trajectory_gaussian/multicrop"
OUT = f"{DIR}/multicrop_summary.csv"
ARCHS = ["vit_dino", "resnet_simclr", "resnet_dino"]
QS = [10, 20, 50]
SETS = {"tb": ("top", "bot"), "lr": ("left", "right"), "halves4": ("top", "bot", "left", "right"),
        "quad": ("tl", "tr", "bl", "br"), "all8": ("top", "bot", "left", "right", "tl", "tr", "bl", "br")}
CONTROLS = ("background", "material", "texture")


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
        ce = torch.load(f"{DIR}/multicrop_embeddings_{arch}.pt", map_location="cpu", weights_only=False)
        ds = np.array([d for d, _, _ in ce["items"]])
        lab = np.array([l for _, _, l in ce["items"]])
        raw = {p: [ce[p][l].double().numpy() - m for l, m in zip(ln, means)] for p in ce["parts"]}
        val = np.where(ds == "imagenet_val")[0]
        np.random.default_rng(0).shuffle(val)
        fit_idx, hold_idx = val[:1000], val[1000:]
        y1 = (ds == "visalign") & (lab == 1)
        y0 = (ds == "visalign") & (lab == 0)

        def evaluate(name, q, s):
            r = [arch, name, q, auroc(s[y1], s[y0])]
            r += [auroc(s[ds == f"imagenetd_{c}"], s[hold_idx]) for c in CONTROLS]
            rows.append(r)
            print(f"{arch:<14} {name:<14} Q={q!s:<3} VisAlign {r[3]:.3f} | IN-D bg {r[4]:.3f} "
                  f"mat {r[5]:.3f} tex {r[6]:.3f}", flush=True)

        for sname, parts in SETS.items():
            cos = np.mean([np.mean([1 - np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                                    for a, b in zip(raw[p1], raw[p2])], 0)
                           for p1, p2 in itertools.combinations(parts, 2)], 0)
            evaluate(f"{sname}_cosine", "", cos)
        for q in QS:
            al = Aligner("gcca", cen, q)
            Y = {p: al(v) for p, v in raw.items()}
            for sname, parts in SETS.items():
                stack = np.stack([Y[p] for p in parts])                  # (m, N, L, Q)
                D = stack - stack.mean(0, keepdims=True)
                Kw, Sw = fit_mn(D[:, fit_idx].reshape(-1, *D.shape[2:]))
                nll = np.stack([mn_score(d, Kw, Sw) for d in D])          # (m, N)
                evaluate(f"{sname}_sum", q, nll.sum(0))
                if len(parts) > 2:
                    evaluate(f"{sname}_max", q, nll.max(0))
    with open(OUT, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "score", "Q", "visalign_auroc", "imagenetd_background_auroc",
                    "imagenetd_material_auroc", "imagenetd_texture_auroc"])
        w.writerows([r[:3] + [f"{x:.4f}" for x in r[3:]] for r in rows])
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
