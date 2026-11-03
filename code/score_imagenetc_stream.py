"""
Score all 45 ImageNet-C sets for one backbone with the v3 method (GCCA +
matrix-normal, Q = 10), in parallel, printing one line per finished set:
    DONE imagenetc_fog_s3 auroc=0.7123 n=50000 (12/45)
AUROC is against the ImageNet-val scores already in uncertainty_scores_v3/scores_{arch}.csv.
Per-set scores go to trajectory_gaussian/{arch}_imagenetc_parts/{set}.npy.

With --assemble, after all sets are done, rewrites scores_{arch}.csv and
summary_{arch}.csv in uncertainty_scores_v3 to hold val + ImageNet-D + ImageNet-C
(the existing val/D rows are kept as they are).

    python score_imagenetc_stream.py --arch vit_aim --emb-dir /ewsc/ewsc/repu \
        --train-path /ewsc/ewsc/repu/reference_embeddings_vit_aim_imagenet.pt --assemble
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner, fit_mn
from trajectory_gaussian_scores import load_layers, mn_score, ARCH_FILE_KEY
from export_kl_scores import IMAGENETC_CORRUPTIONS, SEVERITIES
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

V3 = "/ewsc/ewsc/repu/uncertainty_scores_v3"
PARTS = "/ewsc/ewsc/repu/trajectory_gaussian/{arch}_imagenetc_parts"
Q = 10
MODEL = {}


def score_set(job):
    name, path = job
    try:
        layers = load_layers(path, MODEL["ln"])
        s = mn_score(MODEL["al"]([t - m for t, m in zip(layers, MODEL["means"])]),
                     MODEL["K"], MODEL["S"])
        np.save(os.path.join(MODEL["parts"], f"{name}.npy"), s.astype(np.float64))
        return name, auroc(s, MODEL["val"]), len(s), None
    except Exception:
        return name, None, 0, traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCH_FILE_KEY))
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--train-path", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()

    tp = args.train_path or get_arch_manifest(args.arch)["train"]
    ln = get_layer_names(tp)
    train = load_layers(tp, ln)
    means = [t.mean(0) for t in train]
    cen = [t - m for t, m in zip(train, means)]
    al = Aligner("gcca", cen, Q)
    K, S = fit_mn(al(cen))
    df = pd.read_csv(os.path.join(V3, f"scores_{args.arch}.csv"))
    val = df.loc[df.dataset == "imagenet_val", "score"].values
    parts = PARTS.format(arch=args.arch)
    os.makedirs(parts, exist_ok=True)
    MODEL.update(ln=ln, means=means, al=al, K=K, S=S, val=val, parts=parts)

    key = ARCH_FILE_KEY[args.arch]
    jobs = []
    for c in IMAGENETC_CORRUPTIONS:
        for sev in SEVERITIES:
            name = f"imagenetc_{c}_s{sev}"
            if os.path.exists(os.path.join(parts, f"{name}.npy")):
                continue   # already scored in an earlier run
            jobs.append((name, os.path.join(args.emb_dir, f"reference_embeddings_{key}_{name}.pt")))
    total = len(IMAGENETC_CORRUPTIONS) * len(SEVERITIES)
    done = total - len(jobs)
    print(f"START {args.arch}: {len(jobs)} sets to score ({done} already done)", flush=True)

    with mp.get_context("fork").Pool(args.workers) as pool:
        for name, auc, n, err in pool.imap_unordered(score_set, jobs):
            done += 1
            if err:
                print(f"ERROR {name}: {err}", flush=True)
            else:
                print(f"DONE {name} auroc={auc:.4f} n={n} ({done}/{total})", flush=True)

    if args.assemble:
        missing = [f"imagenetc_{c}_s{s}" for c in IMAGENETC_CORRUPTIONS for s in SEVERITIES
                   if not os.path.exists(os.path.join(parts, f"imagenetc_{c}_s{s}.npy"))]
        if missing:
            print(f"ASSEMBLE SKIPPED: {len(missing)} sets missing", flush=True)
            return
        keep = df[~df.dataset.str.startswith("imagenetc")]
        rows = [keep]
        for c in IMAGENETC_CORRUPTIONS:
            for s in SEVERITIES:
                name = f"imagenetc_{c}_s{s}"
                sc = np.load(os.path.join(parts, f"{name}.npy"))
                rows.append(pd.DataFrame({"dataset": name, "sample_idx": np.arange(len(sc)), "score": sc}))
        full = pd.concat(rows, ignore_index=True)
        tmp_scores = os.path.join(V3, f"scores_{args.arch}.csv.tmp")
        full.to_csv(tmp_scores, index=False, float_format="%.6f")
        tmp_summary = os.path.join(V3, f"summary_{args.arch}.csv.tmp")
        with open(tmp_summary, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "n_samples", "mean_score", "std_score", "auroc"])
            for ds, g in full.groupby("dataset", sort=False):
                s = g.score.values
                a = "" if ds == "imagenet_val" else f"{auroc(s, val):.4f}"
                w.writerow([ds, len(s), f"{s.mean():.4f}", f"{s.std():.4f}", a])
        os.replace(tmp_scores, os.path.join(V3, f"scores_{args.arch}.csv"))
        os.replace(tmp_summary, os.path.join(V3, f"summary_{args.arch}.csv"))
        print(f"FINISHED: rewrote scores_{args.arch}.csv and summary_{args.arch}.csv "
              f"with val + ImageNet-D + ImageNet-C", flush=True)


if __name__ == "__main__":
    main()
