"""
Routing between the shift score and the quadrant score.

Each image gets both scores:
  shift   RepU on the whole image (main model fitted on the random-1k reference set)
  quad    quadrant consistency (within-image model fitted on the reference set's quadrants)
Each score is turned into a percentile against a calibration set: the LAST 1,000 images of
Sana's random 5k ImageNet-train file (disjoint from the first 1,000 used for fitting), scored
the same way. The larger percentile decides the type of uncertainty:
  route = shift / ambiguity if max percentile >= THRESH, else typical
  combined = max(percentile_shift, percentile_quad)    (for ranking / AUROC)

Evaluation images (those with quadrant embeddings): ImageNet val (all 50,000 if
quadrant_embeddings_{arch}_imagenet_val_full.pt exists, else 2,000), VisAlign (200),
and all ImageNet-D images if quadrant_embeddings_{arch}_imagenetd_full.pt exists
(otherwise the 500-per-split subsets). AUROC: VisAlign label 1 vs 0; each ImageNet-D split vs val.

Outputs (results/combined/): routing_auroc.csv, routing_fractions.csv (incl. mean/std of the combined score per set)

    python combine_scores.py --scores-dir /ewsc/ewsc/repu/uncertainty_scores_v5
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torchvision.datasets import ImageFolder

from repu.data import DATA_DIR, ENCODERS, IMAGENETD_SPLITS, R, auroc, auroc_bootstrap, emb_path, layer_names, load_layers
from repu.model import RepU
from repu.quadrant import QUADRANTS, PartConsistency

QUAD = f"{R}/trajectory_gaussian/multicrop"
REF_KEY = {"vit_dino": "vit_dino", "resnet_simclr": "resnet50_simclr", "resnet_dino": "resnet50_dino", "vit_aim": "vit_aim"}
TAG = "random_5000_seed2025"
FIT, CAL = slice(0, 1000), slice(4000, 5000)
THRESH = 0.9
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "combined")


def whole_image_layers(arch, items, names):
    """Whole-image layer embeddings for every quadrant item, in item order."""
    sources = {"imagenet_val": emb_path(arch, "imagenet_val"), "visalign": ENCODERS[arch]["visalign"],
               **{f"imagenetd_{s}": emb_path(arch, f"imagenetd_{s}") for s in IMAGENETD_SPLITS}}
    out = [None] * len(names)
    for ds, path in sources.items():
        rows = [i for i, it in enumerate(items) if it[0] == ds]
        ids = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["sample_ids"]
        if str(ids[0]).startswith("val_"):   # AIMv2 val file stores row ids; rows follow sorted ImageFolder order
            ids = [p for p, _ in ImageFolder(f"{DATA_DIR}/imagenet/val").samples]
        ids = [s.replace("/data/stonekab/repu/datasets", DATA_DIR) for s in ids]
        pos = {p: k for k, p in enumerate(ids)}
        layers = load_layers(path, names, np.array([pos[items[i][1]] for i in rows]))
        for j, t in enumerate(layers):
            if out[j] is None:
                out[j] = np.zeros((len(items), t.shape[1]))
            out[j][rows] = t
    return out


def percentile(cal, s):
    return np.searchsorted(np.sort(cal), s, side="right") / len(cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=list(ENCODERS))
    ap.add_argument("--scores-dir", default=None,
                    help="also write per-image routing scores and summaries here (never overwritten)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.scores_dir:
        os.makedirs(args.scores_dir, exist_ok=True)
        for a in args.arch:
            for p in (f"{args.scores_dir}/routing_scores_{a}.csv", f"{args.scores_dir}/routing_summary_auroc_{a}.csv",
                      f"{args.scores_dir}/routing_summary_fractions_{a}.csv"):
                if os.path.exists(p):
                    raise FileExistsError(p)
    auc_rows, frac_rows = [], []
    for arch in args.arch:
        ref_file = f"{R}/reference_embeddings_{REF_KEY[arch]}_random.pt"
        names = layer_names(ref_file)
        repu = RepU(load_layers(ref_file, names, FIT))
        load_parts = lambda f, keep=None: {p: [(f[p][l] if keep is None else f[p][l][keep]).double().numpy()
                                               for l in names] for p in QUADRANTS}
        fit_q = torch.load(f"{QUAD}/quadrant_embeddings_{arch}_ref_{TAG}_n1000.pt", map_location="cpu", weights_only=False)
        quad = PartConsistency(repu).fit(load_parts(fit_q))

        # calibration: held-out reference images 4001-5000, scored the same way as test images
        cal_q = torch.load(f"{QUAD}/quadrant_embeddings_{arch}_ref_{TAG}_from4000_n1000.pt",
                           map_location="cpu", weights_only=False)
        cal_ids = torch.load(ref_file, map_location="cpu", weights_only=False, mmap=True)["sample_ids"][CAL]
        assert [p for _, p, _ in cal_q["items"]] == list(cal_ids)
        cal_shift = repu.score(load_layers(ref_file, names, CAL))
        cal_quad = quad.score(load_parts(cal_q))

        test_file = f"{QUAD}/quadrant_embeddings_{arch}.pt"
        if not os.path.exists(test_file):
            test_file = f"{QUAD}/multicrop_embeddings_{arch}.pt"
        pe = torch.load(test_file, map_location="cpu", weights_only=False)
        full_d = f"{QUAD}/quadrant_embeddings_{arch}_imagenetd_full.pt"
        if os.path.exists(full_d):     # replace the 500-image ImageNet-D subsets with the full splits
            fd = torch.load(full_d, map_location="cpu", weights_only=False)
            keep = [i for i, it in enumerate(pe["items"]) if not it[0].startswith("imagenetd_")]
            pe = {"items": [pe["items"][i] for i in keep] + fd["items"],
                  **{p: {l: torch.cat([pe[p][l][keep], fd[p][l]]) for l in names} for p in QUADRANTS}}
        full_val = f"{QUAD}/quadrant_embeddings_{arch}_imagenet_val_full.pt"
        if os.path.exists(full_val):   # replace the 2,000 val images with all 50,000
            fv = torch.load(full_val, map_location="cpu", weights_only=False)
            keep = [i for i, it in enumerate(pe["items"]) if it[0] != "imagenet_val"]
            pe = {"items": [pe["items"][i] for i in keep] + fv["items"],
                  **{p: {l: torch.cat([pe[p][l][keep], fv[p][l]]) for l in names} for p in QUADRANTS}}
            del fv
        items = pe["items"]
        ds = np.array([d for d, _, _ in items])
        lab = np.array([l for _, _, l in items])
        s_shift = repu.score(whole_image_layers(arch, items, names))
        s_quad = quad.score(load_parts(pe))
        p_shift, p_quad = percentile(cal_shift, s_shift), percentile(cal_quad, s_quad)
        comb = np.maximum(p_shift, p_quad)
        route = np.where(comb < THRESH, "typical", np.where(p_shift >= p_quad, "shift", "ambiguity"))
        if args.scores_dir:
            pd.DataFrame({"dataset": ds, "path": [it[1] for it in items], "label": lab,
                          "score_shift": s_shift, "score_quad": s_quad,
                          "percentile_shift": p_shift, "percentile_quad": p_quad,
                          "score_combined": comb, "route": route}).to_csv(
                f"{args.scores_dir}/routing_scores_{arch}.csv", index=False, float_format="%.6f")

        val = ds == "imagenet_val"
        tests = [("visalign", (ds == "visalign") & (lab == 1), (ds == "visalign") & (lab == 0))]
        tests += [(f"imagenetd_{c}", ds == f"imagenetd_{c}", val) for c in IMAGENETD_SPLITS]
        for name, pos, neg in tests:
            r = dict(arch=arch, set=name, shift=auroc(s_shift[pos], s_shift[neg]),
                     quad=auroc(s_quad[pos], s_quad[neg]), combined=auroc(comb[pos], comb[neg]),
                     combined_std=auroc_bootstrap(comb[pos], comb[neg])[1])
            auc_rows.append(r)
            print(f"{arch:<14} {name:<22} AUROC shift={r['shift']:.3f} quad={r['quad']:.3f} "
                  f"combined={r['combined']:.3f} ± {r['combined_std']:.3f}", flush=True)
        groups = [("imagenet_val", val), ("visalign_real", (ds == "visalign") & (lab == 0)),
                  ("visalign_hybrid", (ds == "visalign") & (lab == 1))]
        groups += [(f"imagenetd_{c}", ds == f"imagenetd_{c}") for c in IMAGENETD_SPLITS]
        for name, m in groups:
            f = {k: float((route[m] == k).mean()) for k in ("typical", "shift", "ambiguity")}
            frac_rows.append(dict(arch=arch, set=name, n=int(m.sum()), **f,
                                  mean_combined=float(comb[m].mean()), std_combined=float(comb[m].std())))
            print(f"{arch:<14} {name:<22} typical={f['typical']:.2f} shift={f['shift']:.2f} "
                  f"ambiguity={f['ambiguity']:.2f}  combined mean={comb[m].mean():.3f} sd={comb[m].std():.3f}", flush=True)
    tag = "_".join(args.arch)
    pd.DataFrame(auc_rows).to_csv(f"{OUT}/routing_auroc_{tag}.csv", index=False, float_format="%.4f")
    pd.DataFrame(frac_rows).to_csv(f"{OUT}/routing_fractions_{tag}.csv", index=False, float_format="%.4f")
    print(f"Saved {OUT}/routing_auroc_{tag}.csv, routing_fractions_{tag}.csv")
    if args.scores_dir:
        for a in args.arch:
            pd.DataFrame([r for r in auc_rows if r["arch"] == a]).to_csv(
                f"{args.scores_dir}/routing_summary_auroc_{a}.csv", index=False, float_format="%.4f")
            pd.DataFrame([r for r in frac_rows if r["arch"] == a]).to_csv(
                f"{args.scores_dir}/routing_summary_fractions_{a}.csv", index=False, float_format="%.4f")
        print(f"Saved per-image routing scores and summaries to {args.scores_dir}")


if __name__ == "__main__":
    main()
