"""
Bar plot: ImageNet classes most over-represented among the 10% most uncertain
ImageNet-val images (current RepU score, uncertainty_scores_v3), one panel per encoder.

Over-representation = (fraction of the class's 50 images in the top 10%) / 0.10,
so 1x is chance. Output: results/figures/class_overrepresentation_top10.{pdf,png}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

V3 = "/ewsc/ewsc/repu/uncertainty_scores_v3"
EMB = "/ewsc/ewsc/repu/embeddings_sana_protocol"
CLASS_INDEX = "/home/unix/vrameshl/SSL_uncertainty/imagenet_class_index.json"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "figures")
ENCODERS = [("vit_dino", "vit_dino", "ViT-S/16 · DINO"),
            ("resnet_simclr", "resnet50_simclr", "ResNet-50 · SimCLR"),
            ("resnet_dino", "resnet50_dino", "ResNet-50 · DINO")]
TOP_FRAC, N_SHOW = 0.10, 12

BAR = "#2a78d6"          # single series colour
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def overrepresentation(arch, file_key):
    ids = torch.load(f"{EMB}/reference_embeddings_{file_key}_imagenet_val.pt",
                     map_location="cpu", weights_only=False)["sample_ids"]
    wnid = np.array([s.split("/")[-2] for s in ids])
    df = pd.read_csv(f"{V3}/scores_{arch}.csv")
    s = df.loc[df.dataset == "imagenet_val", "score"].values
    assert len(s) == len(wnid)
    top = s >= np.quantile(s, 1 - TOP_FRAC)
    return (pd.Series(top).groupby(wnid).mean() / TOP_FRAC).sort_values(ascending=False)


def main():
    names = {v[0]: v[1].replace("_", " ") for v in json.load(open(CLASS_INDEX)).values()}
    ratios = {a: overrepresentation(a, k) for a, k, _ in ENCODERS}
    xmax = np.ceil(max(r.iloc[0] for r in ratios.values()) + 0.5)

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.9), sharex=True)
    for ax, (arch, _, title) in zip(axes, ENCODERS):
        r = ratios[arch].iloc[:N_SHOW][::-1]
        y = np.arange(len(r))
        ax.barh(y, r.values, height=0.62, color=BAR, edgecolor="white", linewidth=0.8, zorder=2)
        ax.set_yticks(y, [names[w] for w in r.index])
        ax.axvline(1, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8, zorder=3)
        ax.set_title(title, fontsize=8.5, color=INK, pad=4)
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 0.1, 2))
        ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", length=2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].annotate("chance", xy=(1, N_SHOW - 0.4), xytext=(1.25, N_SHOW - 0.4),
                     fontsize=7, color=MUTED, va="center")
    fig.supxlabel("Over-representation among the 10% most uncertain images (× chance)",
                  fontsize=8, color=INK, y=0.04)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.05, 1, 1))

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"class_overrepresentation_top10.{ext}"),
                    dpi=300, bbox_inches="tight")
    print("Saved", os.path.abspath(os.path.join(OUT_DIR, "class_overrepresentation_top10.pdf")))


if __name__ == "__main__":
    main()
