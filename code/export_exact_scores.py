"""
Score an exact_gplvm_run.py checkpoint with the eq. 6 uncertainty score on
ImageNet val / ImageNet-D / ImageNet-C (Sana-protocol embeddings), and write
per-image scores + an AUROC summary to a NEW directory (never touches
/ewsc/ewsc/repu/uncertainty_scores*).

If a baseline summary exists (uncertainty_scores/kl_summary_{arch}.csv, read
only), its AUROC is printed alongside for comparison.

    python export_exact_scores.py --ckpt /local_home/vrameshl/prob-emb-checkpoints/exact_vit_dino_rbf.pt
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from exact_gplvm_run import ExactCorrelatedGPLVM
from export_kl_scores import _build_datasets, kl_per_image
from load_data import get_arch_manifest
from summarise_kl_scores import auroc

EMB_DIR      = "/ewsc/ewsc/repu/embeddings_sana_protocol"
OUT_DIR      = "/ewsc/ewsc/repu/exact_gp_ablation"
BASELINE_DIR = "/ewsc/ewsc/repu/uncertainty_scores"
ARCH_FILE_KEY = {"resnet_dino": "resnet50_dino", "resnet_simclr": "resnet50_simclr",
                 "vit_dino": "vit_dino"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--emb-dir", default=EMB_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    args = p.parse_args()
    if os.path.realpath(args.out_dir).startswith(os.path.realpath(BASELINE_DIR)):
        raise ValueError("refusing to write into the baseline uncertainty_scores directory")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp, arch = ckpt["hparams"], ckpt["arch"]
    layer_names, Y_mean, Y_std = ckpt["layer_names"], ckpt["Y_mean"], ckpt["Y_std"]
    proj_Vs = ckpt.get("proj_Vs")
    L, D = Y_mean.shape

    model = ExactCorrelatedGPLVM(
        D, hp["latent_dim"], L, hp["hidden_dim"], hp["n_heads"], hp["n_attn_layers"],
        log_sigma_min=math.log(hp["sigma_min"]), decoder_kernel=hp["decoder_kernel"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tag = f"{arch}_{hp['decoder_kernel']}"
    print(f"{tag}: layers={layer_names} L={L} D={D}")

    os.makedirs(args.out_dir, exist_ok=True)
    score_path = os.path.join(args.out_dir, f"scores_{tag}.csv")
    summary_path = os.path.join(args.out_dir, f"summary_{tag}.csv")
    for path in (score_path, summary_path):
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; refusing to overwrite")

    # Centre ResNet layers with the TRAINING mean before projection (as in training).
    train_means = None
    if proj_Vs is not None:
        train = torch.load(get_arch_manifest(arch)["train"], map_location="cpu", weights_only=False)
        train_means = [train["layer_embeddings"][l].float().mean(dim=0) for l in layer_names]
        del train

    scores = {}
    with open(score_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "sample_idx", "score"])
        for label, pt_path in _build_datasets(ARCH_FILE_KEY[arch], args.emb_dir):
            if not os.path.exists(pt_path):
                print(f"  [skip] {label} — file not found")
                continue
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            layers = [payload["layer_embeddings"][l].float() for l in layer_names]
            if proj_Vs is not None:
                layers = [((t - m) @ P).float() if P is not None else (t - m).float()
                          for t, P, m in zip(layers, proj_Vs, train_means)]
            Y_norm = (torch.stack(layers, dim=1) - Y_mean) / Y_std
            s = kl_per_image(model, Y_norm)
            scores[label] = s
            writer.writerows([label, i, f"{v:.6f}"] for i, v in enumerate(s))
            print(f"  {label:<36} n={len(s):>6}  mean={s.mean():.2f}", flush=True)

    baseline = {}
    base_path = os.path.join(BASELINE_DIR, f"kl_summary_{arch}.csv")
    if os.path.exists(base_path):
        with open(base_path) as f:
            baseline = {r["dataset"]: r["auroc"] for r in csv.DictReader(f)}

    id_scores = scores["imagenet_val"]
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "n_samples", "mean_score", "std_score", "auroc",
                         "baseline_auroc"])
        for ds, arr in scores.items():
            auc = "" if ds == "imagenet_val" else f"{auroc(arr, id_scores):.4f}"
            writer.writerow([ds, len(arr), f"{arr.mean():.4f}", f"{arr.std():.4f}", auc,
                             baseline.get(ds, "")])
    print(f"Saved {score_path}\nSaved {summary_path}")


if __name__ == "__main__":
    main()
