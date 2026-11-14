"""
Combine the shift score and the quadrant score: percentile against clean ImageNet val, then max.

For every image with quadrant embeddings (VisAlign, 2,000 val images, 500 per ImageNet-D split):
  shift   RepU on the whole image (main model fitted on the random-1k reference set)
  quad    quadrant consistency (within-image model fitted on the reference set's quadrants)
The 2,000 val images are split (seed 0): 1,000 calibrate the percentiles, 1,000 are the
in-distribution comparison set for ImageNet-D.
  combined = max(percentile_shift, percentile_quad)
AUROC: VisAlign label 1 vs 0; each ImageNet-D split vs the 1,000 held-out val images.
Also reports, per set, how often each term is the larger one (which kind of uncertainty fired).

    python combine_scores.py --arch vit_dino resnet_dino
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from repu.data import DATA_DIR, ENCODERS, IMAGENETD_SPLITS, R, auroc, emb_path, layer_names, load_layers
from repu.model import RepU
from repu.quadrant import QUADRANTS, PartConsistency

QUAD = f"{R}/trajectory_gaussian/multicrop"
REF = {"vit_dino": "vit_dino", "resnet_simclr": "resnet50_simclr", "resnet_dino": "resnet50_dino", "vit_aim": "vit_aim"}
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "combined")


def whole_image_layers(arch, items, names):
    """Whole-image layer embeddings for every quadrant item, in item order."""
    sources = {"imagenet_val": emb_path(arch, "imagenet_val"), "visalign": ENCODERS[arch]["visalign"],
               **{f"imagenetd_{s}": emb_path(arch, f"imagenetd_{s}") for s in IMAGENETD_SPLITS}}
    out = [None] * len(names)
    for ds, path in sources.items():
        rows = [i for i, it in enumerate(items) if it[0] == ds]
        ids = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["sample_ids"]
        ids = [s.replace("/data/stonekab/repu/datasets/visalign", f"{DATA_DIR}/visalign") for s in ids]
        if ids[0].startswith("val_"):     # AIMv2 val file stores row ids; rows follow sorted ImageFolder order
            ids = [p for p, _ in __import__("torchvision").datasets.ImageFolder(f"{DATA_DIR}/imagenet/val").samples]
        pos = {p: k for k, p in enumerate(ids)}
        idx = np.array([pos[items[i][1]] for i in rows])
        layers = load_layers(path, names, idx)
        for j, t in enumerate(layers):
            if out[j] is None:
                out[j] = np.zeros((len(items), t.shape[1]))
            out[j][rows] = t
    return out


def percentile(cal, s):
    cal = np.sort(cal)
    return np.searchsorted(cal, s, side="right") / len(cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=["vit_dino", "resnet_dino"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for arch in args.arch:
        ref_whole = f"{R}/reference_embeddings_{REF[arch]}_random.pt"
        names = layer_names(ref_whole)
        repu = RepU(load_layers(ref_whole, names, slice(1000)))
        fe = torch.load(f"{QUAD}/quadrant_embeddings_{arch}_ref_random_5000_seed2025_n1000.pt",
                        map_location="cpu", weights_only=False)
        quad = PartConsistency(repu).fit({p: [fe[p][l].double().numpy() for l in names] for p in QUADRANTS})

        test_file = f"{QUAD}/quadrant_embeddings_{arch}.pt"
        if not os.path.exists(test_file):
            test_file = f"{QUAD}/multicrop_embeddings_{arch}.pt"
        pe = torch.load(test_file, map_location="cpu", weights_only=False)
        items = pe["items"]
        ds = np.array([d for d, _, _ in items])
        lab = np.array([l for _, _, l in items])
        s_quad = quad.score({p: [pe[p][l].double().numpy() for l in names] for p in QUADRANTS})
        s_shift = repu.score(whole_image_layers(arch, items, names))

        val = np.where(ds == "imagenet_val")[0]
        np.random.default_rng(0).shuffle(val)
        cal, hold = val[:1000], val[1000:]
        p_shift, p_quad = percentile(s_shift[cal], s_shift), percentile(s_quad[cal], s_quad)
        comb = np.maximum(p_shift, p_quad)
        scores = {"shift": s_shift, "quad": s_quad, "combined": comb}

        sets = [("visalign", (ds == "visalign") & (lab == 1), (ds == "visalign") & (lab == 0))]
        sets += [(f"imagenetd_{c}", ds == f"imagenetd_{c}", np.isin(np.arange(len(ds)), hold)) for c in IMAGENETD_SPLITS]
        for name, pos, neg in sets:
            r = dict(arch=arch, set=name, n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                     **{k: auroc(v[pos], v[neg]) for k, v in scores.items()},
                     quad_wins_pos=float((p_quad[pos] > p_shift[pos]).mean()))
            rows.append(r)
            print(f"{arch:<12} {name:<22} shift={r['shift']:.3f} quad={r['quad']:.3f} combined={r['combined']:.3f}"
                  f"   (quad term larger for {100 * r['quad_wins_pos']:.0f}% of positives)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/combined_auroc.csv", index=False, float_format="%.4f")
    print(f"Saved {OUT}/combined_auroc.csv")


if __name__ == "__main__":
    main()
