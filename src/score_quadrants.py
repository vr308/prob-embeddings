"""
Quadrant consistency scores (the VisAlign ambiguity term).

Needs the part embeddings from `extract.py --arch ... --quadrants` (VisAlign,
2,000 ImageNet-val images, 500 per ImageNet-D split). The GCCA space comes from
the main RepU model fitted on the reference set (--ref). The within-image model
is fitted on the reference set's quadrants (--fit-emb, from
`extract.py --ref-json ... --quadrants`), and all 2,000 val images are held out.
Without --fit-emb it falls back to fitting on 1,000 of the val images (seed 0)
and holding out the other 1,000 (how the first quadrant results were made).

Outputs (in --out-dir; never overwritten):
  quadrant_scores_{arch}.csv   path, label, score   (VisAlign only)
  quadrant_summary_{arch}.csv  set, auroc, auroc_std   (VisAlign, label 1 vs label 0)
The ImageNet-D control (each split vs the held-out val images; should stay near
or below 0.5, i.e. the term does not respond to distribution shift) is printed only.

    python score_quadrants.py --arch vit_dino --out-dir /ewsc/ewsc/repu/uncertainty_scores_v4 \
        --ref REF_WHOLE.pt --fit-emb REF_QUADRANTS.pt
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from repu.data import ENCODERS, IMAGENETD_SPLITS, auroc, auroc_bootstrap, layer_names, load_layers
from repu.model import RepU
from repu.quadrant import HALVES, QUADRANTS, PartConsistency

QUAD_DIR = "/ewsc/ewsc/repu/trajectory_gaussian/multicrop"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ENCODERS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--parts", choices=["quadrants", "halves"], default="quadrants")
    ap.add_argument("--emb", default=None, help="part-embedding file (default: quadrant_embeddings_{arch}.pt)")
    ap.add_argument("--ref", default=None, help="whole-image reference file (default: ENCODERS[arch]['ref'])")
    ap.add_argument("--n-ref", type=int, default=None, help="fit the main model on the first n reference images only")
    ap.add_argument("--fit-emb", default=None, help="reference-set quadrant file to fit the within-image model on")
    ap.add_argument("--q", type=int, default=10)
    args = ap.parse_args()
    tag = "quadrant" if args.parts == "quadrants" else "halves"
    out_scores = os.path.join(args.out_dir, f"{tag}_scores_{args.arch}.csv")
    out_summary = os.path.join(args.out_dir, f"{tag}_summary_{args.arch}.csv")
    for p in (out_scores, out_summary):
        if os.path.exists(p):
            raise FileExistsError(p)

    ref = args.ref or ENCODERS[args.arch]["ref"]
    names = layer_names(ref)
    repu = RepU(load_layers(ref, names, slice(args.n_ref)), q=args.q)

    pe = torch.load(args.emb or f"{QUAD_DIR}/quadrant_embeddings_{args.arch}.pt",
                    map_location="cpu", weights_only=False)
    ds = np.array([d for d, _, _ in pe["items"]])
    lab = np.array([l for _, _, l in pe["items"]])
    parts = QUADRANTS if args.parts == "quadrants" else HALVES
    part_layers = {p: [pe[p][l].double().numpy() for l in names] for p in parts}

    val = np.where(ds == "imagenet_val")[0]
    if args.fit_emb:
        fe = torch.load(args.fit_emb, map_location="cpu", weights_only=False)
        hold_idx = val
        model = PartConsistency(repu, parts).fit({p: [fe[p][l].double().numpy() for l in names] for p in parts})
    else:
        np.random.default_rng(0).shuffle(val)
        fit_idx, hold_idx = val[:1000], val[1000:]
        model = PartConsistency(repu, parts).fit({p: [t[fit_idx] for t in v] for p, v in part_layers.items()})
    s = model.score(part_layers)

    rows = [("visalign", s[(ds == "visalign") & (lab == 1)], s[(ds == "visalign") & (lab == 0)])]
    rows += [(f"imagenetd_{c}", s[ds == f"imagenetd_{c}"], s[hold_idx]) for c in IMAGENETD_SPLITS]
    summary = []
    for name, pos, neg in rows:
        a, sd = auroc(pos, neg), auroc_bootstrap(pos, neg)[1]
        if name == "visalign":
            summary.append({"set": name, "auroc": f"{a:.4f}", "auroc_std": f"{sd:.4f}"})
        print(f"{args.arch} {tag}: {name:<22} auroc={a:.4f} ± {sd:.4f}", flush=True)

    keep = np.where(ds == "visalign")[0]
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame({"path": [pe["items"][i][1] for i in keep], "label": lab[keep],
                  "score": s[keep]}).to_csv(out_scores, index=False, float_format="%.6f")
    pd.DataFrame(summary).to_csv(out_summary, index=False)
    print(f"Saved {out_scores}\nSaved {out_summary}")


if __name__ == "__main__":
    main()
