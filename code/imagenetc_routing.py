"""
Routing (shift vs semantic ambiguity) on ImageNet-C, with quadrants cut from the 224 centre crop.

ImageNet-C images are stored as 224 x 224 centre crops, so for this comparison every image goes
through the same route: Resize(256, bicubic) + CenterCrop(224) (ImageNet-C files are already in this
form), cut into four 112 x 112 quadrants, each resized to 224 x 224 (bicubic), no Normalize.
  quadrant model   refitted on crop-quadrants of the reference images 1-1,000 (random 5k file)
  calibration      reference images 4,001-5,000 (shift: whole image; quad: crop-quadrants)
  comparison       all 50,000 ImageNet val images
  test             the 45 ImageNet-C sets (15 corruptions x severities 1, 3, 5)
The shift score is the usual whole-image RepU (unchanged). Quadrant embeddings are scored on the
fly and not stored. Each set is written as soon as it is done; finished sets are skipped on rerun.

Outputs in {out-dir}/{arch}/:
  routing_scores_imagenet_val.csv, routing_scores_imagenetc_{c}_s{s}.csv
      sample_idx (row of the dataset's embedding file / sorted ImageFolder order), score_shift,
      score_quad, percentile_shift, percentile_quad, score_combined, route
  routing_summary_auroc.csv      per set: shift, quad, combined AUROC vs val; combined bootstrap std
  routing_summary_fractions.csv  per set: fraction routed to typical / shift / ambiguity

    python imagenetc_routing.py --arch vit_dino --out-dir /ewsc/ewsc/repu/uncertainty_scores_v5/imagenetc
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from extract import load_model
from repu.data import (DATA_DIR, IMAGENETC_CORRUPTIONS, R, SEVERITIES, auroc, auroc_bootstrap, emb_path,
                       layer_names, load_layers)
from repu.model import RepU, fit_mn, mn_score
from repu.quadrant import QUADRANTS

REF_KEY = {"vit_dino": "vit_dino", "resnet_simclr": "resnet50_simclr", "resnet_dino": "resnet50_dino", "vit_aim": "vit_aim"}
REF_JSON = f"{R}/reference_sets/imagenet_train_random_5000_seed2025.json"
FIT, CAL = slice(0, 1000), slice(4000, 5000)
THRESH = 0.9
BICUBIC = T.InterpolationMode.BICUBIC
CENTRE = T.Compose([T.Resize(256, interpolation=BICUBIC), T.CenterCrop(224)])
PART = T.Compose([T.Resize((224, 224), interpolation=BICUBIC), T.ToTensor()])
BOX = {"tl": (0, 0, 112, 112), "tr": (112, 0, 224, 112), "bl": (0, 112, 112, 224), "br": (112, 112, 224, 224)}


class CropQuadrants(Dataset):
    """Four 112 x 112 quadrants of the 224 centre crop, each resized to 224 x 224."""
    def __init__(self, paths, already_224=False):
        self.paths, self.already_224 = paths, already_224

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if not self.already_224:
            img = CENTRE(img)
        assert img.size == (224, 224), (self.paths[i], img.size)
        return torch.stack([PART(img.crop(BOX[p])) for p in QUADRANTS])


class QuadScorer:
    def __init__(self, arch, repu, names, gpu_batch=64):
        self.net, self.feats, layers = load_model(arch)
        assert list(layers) == list(names)
        self.net = self.net.cuda().eval()
        self.repu, self.names, self.bs = repu, names, gpu_batch
        self.K = self.S = None

    @torch.no_grad()
    def deviations(self, paths, already_224=False):
        """Yields D (4, B, L, Q) per batch: quadrant trajectories minus their image mean."""
        for x in DataLoader(CropQuadrants(paths, already_224), batch_size=self.bs, num_workers=12):
            B = x.shape[0]
            self.net(x.flatten(0, 1).cuda())
            per_part = {p: [] for p in QUADRANTS}
            for l in self.names:
                f = self.feats[l].view(B, len(QUADRANTS), -1).double().numpy()
                for j, p in enumerate(QUADRANTS):
                    per_part[p].append(f[:, j])
            Y = np.stack([self.repu.trajectories(per_part[p]) for p in QUADRANTS])
            yield Y - Y.mean(0, keepdims=True)

    def fit(self, paths):
        D = np.concatenate(list(self.deviations(paths)), axis=1)
        self.K, self.S = fit_mn(D.reshape(-1, *D.shape[2:]))

    def score(self, paths, already_224=False):
        return np.concatenate([sum(mn_score(d, self.K, self.S) for d in D)
                               for D in self.deviations(paths, already_224)])


def percentile(cal, s):
    return np.searchsorted(np.sort(cal), s, side="right") / len(cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(REF_KEY))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None, help="test run: only the first n images per set")
    ap.add_argument("--corruptions", nargs="+", default=IMAGENETC_CORRUPTIONS,
                    help="only these corruptions (to split one backbone across several GPUs)")
    args = ap.parse_args()
    out = os.path.join(args.out_dir, args.arch)
    os.makedirs(out, exist_ok=True)
    lim = slice(args.limit)

    ref_file = f"{R}/reference_embeddings_{REF_KEY[args.arch]}_random.pt"
    names = layer_names(ref_file)
    repu = RepU(load_layers(ref_file, names, FIT))
    ref_paths = json.load(open(REF_JSON))["paths"]
    assert torch.load(ref_file, map_location="cpu", weights_only=False, mmap=True)["sample_ids"][:5000] == ref_paths[:5000]

    scorer = QuadScorer(args.arch, repu, names)
    scorer.fit(ref_paths[FIT][lim])
    cal_shift = repu.score(load_layers(ref_file, names, CAL))[lim]
    cal_quad = scorer.score(ref_paths[CAL][lim])
    print(f"{args.arch}: quadrant model refitted on crop-quadrants; calibration done", flush=True)

    def run_set(name, root, already_224):
        f = os.path.join(out, f"routing_scores_{name}.csv")
        if os.path.exists(f):
            return pd.read_csv(f)
        paths = [p for p, _ in ImageFolder(root).samples][lim]
        s_shift = repu.score(load_layers(emb_path(args.arch, name), names, lim))
        assert len(s_shift) == len(paths)
        s_quad = scorer.score(paths, already_224)
        p_shift, p_quad = percentile(cal_shift, s_shift), percentile(cal_quad, s_quad)
        comb = np.maximum(p_shift, p_quad)
        route = np.where(comb < THRESH, "typical", np.where(p_shift >= p_quad, "shift", "ambiguity"))
        df = pd.DataFrame({"sample_idx": np.arange(len(paths)), "score_shift": s_shift, "score_quad": s_quad,
                           "percentile_shift": p_shift, "percentile_quad": p_quad,
                           "score_combined": comb, "route": route})
        df.to_csv(f + ".tmp", index=False, float_format="%.6f")
        os.replace(f + ".tmp", f)
        return df

    val = run_set("imagenet_val", f"{DATA_DIR}/imagenet/val", False)
    def summarise(name, df):
        """Report one set, then rebuild both summaries from every per-set file on disk, so several
        processes working on different corruptions of the same backbone never overwrite each other."""
        f = {k: float((df.route == k).mean()) for k in ("typical", "shift", "ambiguity")}
        if name != "imagenet_val":
            a = {k: auroc(df[f"score_{k}"].values, val[f"score_{k}"].values) for k in ("shift", "quad", "combined")}
            print(f"{args.arch:<14} {name:<34} AUROC shift={a['shift']:.3f} quad={a['quad']:.3f} "
                  f"combined={a['combined']:.3f}   routed shift={f['shift']:.2f} ambiguity={f['ambiguity']:.2f}",
                  flush=True)
        auc_rows, frac_rows = [], []
        old = os.path.join(out, "routing_summary_auroc.csv")
        done = pd.read_csv(old).set_index("set") if os.path.exists(old) else pd.DataFrame()
        names = ["imagenet_val"] + [f"imagenetc_{c}_s{s}" for c in IMAGENETC_CORRUPTIONS for s in SEVERITIES]
        for n in names:
            p = os.path.join(out, f"routing_scores_{n}.csv")
            if not os.path.exists(p):
                continue
            d = df if n == name else pd.read_csv(p)
            frac_rows.append(dict(set=n, n=len(d), **{k: float((d.route == k).mean())
                                                      for k in ("typical", "shift", "ambiguity")}))
            if n != "imagenet_val" and n != name and n in done.index:
                auc_rows.append(dict(set=n, **done.loc[n].to_dict()))
            elif n != "imagenet_val":
                auc_rows.append(dict(set=n, n=len(d),
                                     **{k: auroc(d[f"score_{k}"].values, val[f"score_{k}"].values)
                                        for k in ("shift", "quad", "combined")},
                                     combined_std=auroc_bootstrap(d.score_combined.values, val.score_combined.values)[1]))
        for fname, rows in (("routing_summary_auroc.csv", auc_rows), ("routing_summary_fractions.csv", frac_rows)):
            tmp = os.path.join(out, f".{fname}.{os.getpid()}.tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False, float_format="%.4f")
            os.replace(tmp, os.path.join(out, fname))
        return f

    fv = summarise("imagenet_val", val)
    print(f"{args.arch:<14} imagenet_val routed typical={fv['typical']:.2f} "
          f"shift={fv['shift']:.2f} ambiguity={fv['ambiguity']:.2f}", flush=True)
    for c in args.corruptions:
        for s in SEVERITIES:
            name = f"imagenetc_{c}_s{s}"
            summarise(name, run_set(name, f"{DATA_DIR}/ImageNet-C/{c}/{s}", True))
    print(f"ALL_DONE {args.arch}", flush=True)


if __name__ == "__main__":
    main()
