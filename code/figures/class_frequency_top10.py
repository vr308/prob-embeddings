"""
Sana's class-difficulty figure (test_uscores.py) for the current RepU score:
for the 10% most uncertain ImageNet-val images, the 10 classes with the highest
"uncertain sample frequency" (class count in the top set / size of the top set),
shown next to their "original frequency" (class count / 50,000 = 0.001).
One panel per encoder. Scores from uncertainty_scores_v3.

Output: results/figures/class_frequency_top10.{pdf,png}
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
TOP_FRAC, N_SHOW = 0.10, 10

UNCERTAIN, ORIGINAL = "#2a78d6", "#eb6834"   # reference palette slots 1, 2
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def class_frequencies(arch, file_key):
    ids = torch.load(f"{EMB}/reference_embeddings_{file_key}_imagenet_val.pt",
                     map_location="cpu", weights_only=False)["sample_ids"]
    wnid = np.array([s.split("/")[-2] for s in ids])
    df = pd.read_csv(f"{V3}/scores_{arch}.csv")
    s = df.loc[df.dataset == "imagenet_val", "score"].values
    assert len(s) == len(wnid)
    n_top = int(TOP_FRAC * len(s))
    top = wnid[np.argsort(s)[-n_top:]]
    uncertain = pd.Series(top).value_counts() / n_top
    original = pd.Series(wnid).value_counts() / len(wnid)
    return uncertain.iloc[:N_SHOW], original


def main():
    names = {v[0]: v[1].replace("_", " ") for v in json.load(open(CLASS_INDEX)).values()}
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.6), sharey=True)
    width = 0.38
    for ax, (arch, key, title) in zip(axes, ENCODERS):
        unc, orig = class_frequencies(arch, key)
        x = np.arange(len(unc))
        ax.bar(x - width / 2, unc.values, width, color=UNCERTAIN, zorder=2,
               edgecolor="white", linewidth=0.6, label="Uncertain sample frequency")
        ax.bar(x + width / 2, orig[unc.index].values, width, color=ORIGINAL, zorder=2,
               edgecolor="white", linewidth=0.6, label="Original frequency")
        ax.set_xticks(x, [names[w] for w in unc.index], rotation=55, ha="right",
                      rotation_mode="anchor", fontsize=7)
        ax.set_title(title, fontsize=8.5, color=INK, pad=4)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.tick_params(axis="y", length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Frequency")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.95))

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"class_frequency_top10.{ext}"), dpi=300,
                    bbox_inches="tight")
    print("Saved", os.path.abspath(os.path.join(OUT_DIR, "class_frequency_top10.pdf")))


if __name__ == "__main__":
    main()
