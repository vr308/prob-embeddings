"""
Analogue of the paper's Figure 6: ImageNet-val images with the lowest (top row)
and highest (bottom row) current RepU scores, for each encoder. Each image shows
the supervised ViT-B/16 prediction (y-hat) and the true label (y);
labels are green when the prediction is correct and red otherwise.

Selection: K images drawn at random (fixed seed) from the TAIL_FRAC most extreme
images at each end, with at most one image per class per row.
Images are shown as the encoder sees them (Resize 256, CenterCrop 224).

Outputs: results/figures/imagenet_extremes.{pdf,png} and imagenet_extremes_selection.csv
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image

V3 = "/ewsc/ewsc/repu/uncertainty_scores_v3"
EMB = "/ewsc/ewsc/repu/embeddings_sana_protocol"
PRED = "/ewsc/ewsc/repu/paper_results/preds_vit_base_patch16_224_imagenet_val.npy"
CLASS_INDEX = "/home/unix/vrameshl/SSL_uncertainty/imagenet_class_index.json"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "figures")
ENCODERS = [("resnet_simclr", "resnet50_simclr", "ResNet-50 · SimCLR"),
            ("resnet_dino", "resnet50_dino", "ResNet-50 · DINO"),
            ("vit_dino", "vit_dino", "ViT-S/16 · DINO")]
K = 3
TAIL_FRAC = 0.01
SEED = 0
VIEW = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])

INK, MUTED = "#0b0b0b", "#52514e"
CORRECT, WRONG = "#1a7f37", "#c62828"   # label text colour: prediction right / wrong


def pick_extremes(order, wnid, k, rng):
    """k random indices from the first TAIL_FRAC of `order`, distinct classes."""
    tail = order[:int(TAIL_FRAC * len(order))]
    seen, out = set(), []
    for i in rng.permutation(tail):
        if wnid[i] not in seen:
            seen.add(wnid[i])
            out.append(i)
            if len(out) == k:
                break
    return out


def pretty(name):
    name = name.replace("_", " ")
    return name[0].upper() + name[1:]


def main():
    idx_to = {int(k): v for k, v in json.load(open(CLASS_INDEX)).items()}
    wnid_name = {w: n for w, n in idx_to.values()}
    pred = np.load(PRED)

    selections = []
    for arch, key, title in ENCODERS:
        ids = torch.load(f"{EMB}/reference_embeddings_{key}_imagenet_val.pt",
                         map_location="cpu", weights_only=False)["sample_ids"]
        wnid = np.array([s.split("/")[-2] for s in ids])
        df = pd.read_csv(f"{V3}/scores_{arch}.csv")
        s = df.loc[df.dataset == "imagenet_val", "score"].values
        assert len(s) == len(ids) == len(pred)
        order = np.argsort(s)
        rng = np.random.default_rng(SEED)
        for row, idxs in (("lowest", pick_extremes(order, wnid, K, rng)),
                          ("highest", pick_extremes(order[::-1], wnid, K, rng))):
            for i in idxs:
                selections.append(dict(arch=arch, title=title, row=row, path=ids[i], score=s[i],
                                       true=pretty(wnid_name[wnid[i]]),
                                       pred=pretty(idx_to[int(pred[i])][1])))

    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    n_cols = K * len(ENCODERS)
    fig = plt.figure(figsize=(6.75, 2.55))
    gs = fig.add_gridspec(2, n_cols + len(ENCODERS) - 1 + 1,
                          width_ratios=[0.55] + sum([[1] * K + [0.12] for _ in ENCODERS], [])[:-1],
                          left=0.01, right=0.995, top=0.84, bottom=0.02, hspace=0.50, wspace=0.06)
    col_of = []
    c = 1
    for _ in ENCODERS:
        col_of.append(list(range(c, c + K)))
        c += K + 1

    for r, (row, label) in enumerate((("lowest", "Lowest\nRepU score"), ("highest", "Highest\nRepU score"))):
        ax = fig.add_subplot(gs[r, 0])
        ax.axis("off")
        ax.text(1.0, 0.5, label, ha="right", va="center", fontsize=7.5, color=INK,
                transform=ax.transAxes)
        for e, (arch, _, title) in enumerate(ENCODERS):
            items = [d for d in selections if d["arch"] == arch and d["row"] == row]
            for j, d in enumerate(items):
                ax = fig.add_subplot(gs[r, col_of[e][j]])
                ax.imshow(VIEW(Image.open(d["path"]).convert("RGB")))
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():   # frame, so near-white images stay visible
                    sp.set_edgecolor("#c9c8c4")
                    sp.set_linewidth(0.5)
                colour = CORRECT if d["pred"] == d["true"] else WRONG
                ax.set_title(f"$\\hat{{y}}$: {d['pred']}\n$y$: {d['true']}", fontsize=5.2,
                             color=colour, pad=2, linespacing=1.15)
            if r == 0:
                first = fig.add_subplot(gs[0, col_of[e][1]], label=f"title{e}")
                first.axis("off")
                first.set_title(title, fontsize=8.5, color=INK, pad=26)

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"imagenet_extremes.{ext}"), dpi=300, bbox_inches="tight")
    with open(os.path.join(OUT_DIR, "imagenet_extremes_selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selections[0]))
        w.writeheader()
        w.writerows(selections)
    print("Saved", os.path.abspath(os.path.join(OUT_DIR, "imagenet_extremes.pdf")))


if __name__ == "__main__":
    main()
