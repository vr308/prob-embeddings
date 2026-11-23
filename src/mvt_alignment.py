"""
Does RepU align with human recognition difficulty? Minimum-viewing-time data (Mayo et al., 2023).

2,356 ImageNet val images (50 classes) were each shown at 17, 50, 100, 150, 250 and 10,000 ms
to 7 people per duration (42 responses, 50-way task). Per image, following the paper:
  difficulty  number of incorrect responses over all durations (0-42)
  mvt         shortest duration at which at least half the responses are correct
              ("never" if none), as an ordinal bin
Scores: RepU v4 on the original val image, and the final-embedding LL / L2-norm baselines
(from imagenet_x_enrichment.py). Humans saw cropped versions of the same images.

Reported per encoder and score, raw and within class (score -> percentile within class):
  spearman_difficulty   Spearman(score, difficulty)
  auroc_hard_vs_easy    hard = MVT >= 10 s or never recognised, easy = MVT <= 50 ms
  mean percentile per MVT bin
Output: results/mvt/mvt_alignment.csv, results/mvt/mvt_by_bin.csv
"""
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from imagenet_x_enrichment import auroc, baseline_scores, within_class
from repu.data import ENCODERS, R, emb_path

MVT_CSV = "/local_home/vrameshl/mvt_release/flash/data_release_2023/human_responses.csv"
V4 = f"{R}/uncertainty_scores_v4"
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "mvt")
DURATIONS = [17, 50, 100, 150, 250, 10000]


def human_difficulty():
    h = pd.read_csv(MVT_CSV, usecols=["image", "image_duration", "label", "response", "objectnet"])
    h = h[~h.objectnet].assign(correct=lambda d: d.label == d.response)
    acc = h.groupby(["image", "image_duration"]).correct.mean().unstack()[DURATIONS]
    mvt = acc.apply(lambda r: next((d for d in DURATIONS if r[d] >= 0.5), np.inf), axis=1)
    difficulty = h.groupby("image").correct.apply(lambda c: int((~c).sum()))
    return pd.DataFrame({"difficulty": difficulty, "mvt": mvt, "label": h.groupby("image").label.first()})


def main():
    os.makedirs(OUT, exist_ok=True)
    hd = human_difficulty()
    names = [os.path.basename(p) for p in
             torch.load(emb_path("vit_dino", "imagenet_val"), map_location="cpu",
                        weights_only=False, mmap=True)["sample_ids"]]
    pos = {n: i for i, n in enumerate(names)}
    hd = hd[hd.index.isin(pos)]
    idx = np.array([pos[n] for n in hd.index])
    diff, mvt, cls = hd.difficulty.to_numpy(), hd.mvt.to_numpy(), hd.label.to_numpy()
    hard, easy = mvt >= 10000, mvt <= 50
    print(f"{len(hd)} images; MVT bins: {pd.Series(mvt).value_counts().sort_index().to_dict()}; "
          f"hard={hard.sum()} easy={easy.sum()}", flush=True)

    rows, bins = [], []
    for arch in ENCODERS:
        df = pd.read_csv(f"{V4}/scores_{arch}.csv")
        scores = {"repu": df.loc[df.dataset == "imagenet_val", "score"].to_numpy(), **baseline_scores(arch)}
        for name, s_all in scores.items():
            s_raw = s_all[idx]
            for mode, s in (("raw", s_raw), ("within_class", within_class(s_raw, cls))):
                rho = spearmanr(s, diff)[0]
                a = auroc(s[hard], s[easy])
                rows.append(dict(arch=arch, score=name, mode=mode, spearman_difficulty=rho,
                                 auroc_hard_vs_easy=a, n_hard=int(hard.sum()), n_easy=int(easy.sum())))
                pct = within_class(s, np.zeros(len(s)))          # global percentile of the score
                for b in DURATIONS + [np.inf]:
                    m = mvt == b
                    bins.append(dict(arch=arch, score=name, mode=mode,
                                     mvt="never" if np.isinf(b) else int(b), n=int(m.sum()),
                                     mean_percentile=pct[m].mean() if m.any() else np.nan))
                print(f"{arch:<14} {name:<5} {mode:<12} spearman(difficulty)={rho:+.3f}  "
                      f"AUROC hard vs easy={a:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/mvt_alignment.csv", index=False, float_format="%.4f")
    pd.DataFrame(bins).to_csv(f"{OUT}/mvt_by_bin.csv", index=False, float_format="%.4f")
    print(f"Saved {OUT}/mvt_alignment.csv, mvt_by_bin.csv")


if __name__ == "__main__":
    main()
