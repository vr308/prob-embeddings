"""
What does RepU align with? ImageNet-X human factor-of-variation labels on ImageNet val.

ImageNet-X (Idrissi et al., 2023) marks, for 46,110 val images, which of 16 factors make
the image differ from prototypical images of its class (multi-label). For each encoder and
each score (RepU v4; final-embedding LL and L2-norm baselines fitted on the same random-1k
reference set), we compute:
  count      Spearman(score, number of factors); mean count in the top 10% vs all
  enrichment per factor: prevalence in the top q (5/10/20%) / prevalence overall,
             95% bootstrap CI (1,000 image resamples, top set recomputed each time)
  auroc      per factor: P(score of an image with the factor > score of one without)
Each is computed on the raw score and within class (score -> percentile within its
ImageNet class), so effects are not just "this class scores high".

Outputs (results/imagenetx/): count.csv, enrichment.csv, auroc.csv
"""
import os

import numpy as np
import pandas as pd
import torch
from imagenet_x import load_annotations
from scipy.stats import rankdata, spearmanr
from torch.distributions import MultivariateNormal

from repu.data import ENCODERS, R, emb_path

FACTORS = ["pose", "background", "pattern", "color", "subcategory", "smaller", "shape",
           "multiple_objects", "partial_view", "texture", "style", "darker", "larger",
           "object_blocking", "brighter", "person_blocking"]
V4 = f"{R}/uncertainty_scores_v4"
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "imagenetx")
QS = (0.05, 0.10, 0.20)
N_BOOT = 1000
# Reference-set final embeddings (network output) for the baselines: the random 1k.
REF_FINAL = {
    "vit_dino": f"{R}/embeddings_sana_protocol/reference_embeddings_vit_dino_ref_random_5000_seed2025_n1000.pt",
    "resnet_simclr": f"{R}/embeddings_sana_protocol/reference_embeddings_resnet50_simclr_ref_random_5000_seed2025_n1000.pt",
    "resnet_dino": f"{R}/embeddings_sana_protocol/reference_embeddings_resnet50_dino_ref_random_5000_seed2025_n1000.pt",
    "vit_aim": f"{R}/reference_embeddings_vit_aim_random.pt",
}
# Val final embeddings (network output); vit_dino / resnet_simclr protocol files store the last hooked layer.
VAL_FINAL = {
    "vit_dino": f"{R}/embeddings_final_output/final_vit_dino_imagenet_val.pt",
    "resnet_simclr": f"{R}/embeddings_final_output/final_resnet50_simclr_imagenet_val.pt",
    "resnet_dino": emb_path("resnet_dino", "imagenet_val"),
    "vit_aim": emb_path("vit_aim", "imagenet_val"),
}


def final(path, n=None):
    e = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["final_embeddings"]
    return (e if n is None else e[:n]).double()


def baseline_scores(arch):
    ref = final(REF_FINAL[arch], 1000)
    mu = ref.mean(0)
    X = ref - mu
    sigma = X.T @ X / (len(ref) - 1) + 1e-3 * torch.eye(ref.shape[1], dtype=torch.float64)
    e = final(VAL_FINAL[arch])
    return {"ll": (-MultivariateNormal(mu, sigma).log_prob(e)).numpy(), "norm": e.norm(dim=1).numpy()}


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def within_class(s, cls):
    out = np.empty_like(s, dtype=float)
    for c in np.unique(cls):
        i = cls == c
        out[i] = (rankdata(s[i]) - 0.5) / i.sum()
    return out


def enrichment(s, Fm, q, rng):
    """Prevalence ratio top-q vs all for each factor, with bootstrap CI."""
    def ratio(idx):
        ss, ff = s[idx], Fm[idx]
        top = ss >= np.quantile(ss, 1 - q)
        return ff[top].mean(0) / np.maximum(ff.mean(0), 1e-12), ff[top].mean(0), ff.mean(0)
    point, p_top, p_all = ratio(np.arange(len(s)))
    boots = np.stack([ratio(rng.integers(0, len(s), len(s)))[0] for _ in range(N_BOOT)])
    return point, np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0), p_top, p_all


def main():
    os.makedirs(OUT, exist_ok=True)
    ann = load_annotations(which_factor="multi", partition="val")
    ann = ann.set_index("file_name")
    names = [os.path.basename(p) for p in
             torch.load(emb_path("vit_dino", "imagenet_val"), map_location="cpu",
                        weights_only=False, mmap=True)["sample_ids"]]
    keep = np.array([n in ann.index for n in names])
    A = ann.loc[[n for n, k in zip(names, keep) if k]]
    Fm = A[FACTORS].to_numpy().astype(float)
    cls = A["class"].to_numpy()
    count = Fm.sum(1)
    print(f"joined {keep.sum()} / {len(names)} val images", flush=True)

    rows_c, rows_e, rows_a = [], [], []
    for arch in ENCODERS:
        df = pd.read_csv(f"{V4}/scores_{arch}.csv")
        repu = df.loc[df.dataset == "imagenet_val", "score"].to_numpy()
        assert len(repu) == len(names)
        scores = {"repu": repu, **baseline_scores(arch)}
        for name, s_all in scores.items():
            s_all = s_all[keep]
            for mode, s in (("raw", s_all), ("within_class", within_class(s_all, cls))):
                rng = np.random.default_rng(0)
                top = s >= np.quantile(s, 0.9)
                rows_c.append(dict(arch=arch, score=name, mode=mode,
                                   spearman_count=spearmanr(s, count)[0],
                                   mean_count_top10=count[top].mean(), mean_count_all=count.mean()))
                for f, j in zip(FACTORS, range(len(FACTORS))):
                    rows_a.append(dict(arch=arch, score=name, mode=mode, factor=f,
                                       n_with=int(Fm[:, j].sum()),
                                       auroc=auroc(s[Fm[:, j] == 1], s[Fm[:, j] == 0])))
                for q in QS:
                    pt, lo, hi, pt_top, pt_all = enrichment(s, Fm, q, rng)
                    for j, f in enumerate(FACTORS):
                        rows_e.append(dict(arch=arch, score=name, mode=mode, top_frac=q, factor=f,
                                           prev_top=pt_top[j], prev_all=pt_all[j],
                                           ratio=pt[j], ci_lo=lo[j], ci_hi=hi[j]))
                c = rows_c[-1]
                print(f"{arch:<14} {name:<5} {mode:<12} spearman(count)={c['spearman_count']:+.3f} "
                      f"count top10={c['mean_count_top10']:.2f} vs all={c['mean_count_all']:.2f}", flush=True)
    pd.DataFrame(rows_c).to_csv(f"{OUT}/count.csv", index=False, float_format="%.4f")
    pd.DataFrame(rows_e).to_csv(f"{OUT}/enrichment.csv", index=False, float_format="%.4f")
    pd.DataFrame(rows_a).to_csv(f"{OUT}/auroc.csv", index=False, float_format="%.4f")
    print(f"Saved {OUT}/count.csv, enrichment.csv, auroc.csv")


if __name__ == "__main__":
    main()
