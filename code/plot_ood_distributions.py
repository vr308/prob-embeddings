"""
Distribution plots for unsupervised OOD signals: ID (train) vs OOD.
Produces one PNG per OOD dataset group (imagenetd, imagenetc).
Each PNG is a grid: rows = signals, cols = datasets.

Usage:
    # ViT-DINO
    conda run -n prob-emb python plot_ood_distributions.py \
        --arch vit_dino --ckpt-path saved_models/correlated_vit_dino_v1.pt

    # ResNet-DINO
    conda run -n prob-emb python plot_ood_distributions.py \
        --arch resnet_dino --ckpt-path saved_models/correlated_resnet_dino_v4.pt \
        --device cuda:4
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import gpytorch
from gpytorch.likelihoods import GaussianLikelihood

sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import CorrelatedGPLVM
from load_data import (
    load_train, apply_proj, load_raw,
    get_arch_manifest, get_layer_names, ARCH_TARGET_DIM,
)
from eval_ood_signals import compute_signals, add_neighbor_consistency, rank_auc

OUTDIR = "plots"
os.makedirs(OUTDIR, exist_ok=True)

SIGNALS      = ["kl", "cross_var_mu", "gp_var", "neighbor_cons"]
SIG_LABELS   = {
    "kl":           "KL[ q(z) ∥ p(z) ]",
    "cross_var_mu": "Cross-layer Var(μ)",
    "gp_var":       "GP Predictive Variance",
    "neighbor_cons":"Neighbor Inconsistency",
}

ID_COLOR  = "#4C72B0"
OOD_COLOR = "#DD8452"


def kde_range(a, b, pad=0.05):
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    span = hi - lo or 1.0
    return lo - pad * span, hi + pad * span


def plot_panel(ax, id_scores, ood_scores, sig_label, ds_label, bw=0.3):
    lo, hi = kde_range(id_scores, ood_scores)
    xs = np.linspace(lo, hi, 500)
    try:
        ki = gaussian_kde(id_scores,  bw_method=bw)(xs)
        ko = gaussian_kde(ood_scores, bw_method=bw)(xs)
    except np.linalg.LinAlgError:
        ki = np.ones_like(xs)
        ko = np.ones_like(xs)

    auc = rank_auc(ood_scores, id_scores)

    ax.fill_between(xs, ki, alpha=0.40, color=ID_COLOR)
    ax.fill_between(xs, ko, alpha=0.40, color=OOD_COLOR)
    ax.plot(xs, ki, color=ID_COLOR,  lw=1.5, label="ID (train)")
    ax.plot(xs, ko, color=OOD_COLOR, lw=1.5, label=ds_label)
    ax.axvline(id_scores.mean(),  color=ID_COLOR,  lw=1.2, ls="--", alpha=0.8)
    ax.axvline(ood_scores.mean(), color=OOD_COLOR, lw=1.2, ls="--", alpha=0.8)
    ax.set_title(f"{ds_label}  AUROC={auc:.3f}", fontsize=9, fontweight="bold")
    ax.set_xlabel(sig_label, fontsize=8)
    ax.set_yticks([])
    ax.tick_params(labelsize=7)
    return auc


def make_figure(arch, id_sigs, ood_dict, title_prefix, out_path):
    """
    ood_dict: {display_name: {signal: np.array}}
    Rows = signals, cols = OOD datasets.
    """
    signals   = SIGNALS
    datasets  = list(ood_dict.keys())
    n_sig, n_ds = len(signals), len(datasets)

    fig, axes = plt.subplots(
        n_sig, n_ds,
        figsize=(max(3.8 * n_ds, 6), 3.2 * n_sig),
        constrained_layout=True,
        squeeze=False,
    )
    fig.suptitle(f"{title_prefix}  —  {arch}\nID (ImageNet) vs OOD distributions",
                 fontsize=12, fontweight="bold")

    for row, sig in enumerate(signals):
        id_sc = id_sigs[sig]
        for col, (dname, ood_sigs) in enumerate(ood_dict.items()):
            ax = axes[row, col]
            ood_sc = ood_sigs[sig]
            plot_panel(ax, id_sc, ood_sc, SIG_LABELS[sig], dname, bw=0.25)
            if row == 0 and col == 0:
                ax.legend(fontsize=7, framealpha=0.7)
            if col == 0:
                ax.set_ylabel(SIG_LABELS[sig], fontsize=8)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def load_ood_signals(model, likelihoods, path, layer_names, Y_mean, Y_std, proj_Vs, device, layer_indices, mu_train_cpu):
    if proj_Vs is not None:
        Y, _ = apply_proj(path, layer_names, proj_Vs)
    else:
        Y, _ = load_raw(path, layer_names)[:2]
    Y_norm = ((Y - Y_mean) / Y_std).to(device)
    sigs = compute_signals(model, likelihoods, Y_norm, layer_indices)
    add_neighbor_consistency(sigs, mu_train_cpu, layer_indices, K=10)
    return sigs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["vit_dino", "resnet_dino", "resnet_simclr"])
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default=None,
                    help="Output filename tag, e.g. v1 → plots/<arch>_v1_imagenetd.png")
    args = ap.parse_args()

    device = torch.device(args.device if args.device
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    tag = args.tag or ""
    prefix = f"{args.arch}{'_' + tag if tag else ''}"
    print(f"Device: {device}  |  arch: {args.arch}  |  ckpt: {args.ckpt_path}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    ckpt      = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    hp        = ckpt["hparams"]
    Y_mean    = ckpt["Y_mean"]
    Y_std     = ckpt["Y_std"]
    proj_Vs   = ckpt.get("proj_Vs", None)
    layer_names = ckpt.get("layer_names", None)
    target_dim  = ARCH_TARGET_DIM[args.arch]

    manifest    = get_arch_manifest(args.arch)
    train_path  = manifest["train"]
    if layer_names is None:
        layer_names = get_layer_names(train_path)

    Y_train, _, _, Y_train_norm, _ = load_train(train_path, layer_names, target_dim=target_dim)
    N, L, D = Y_train.shape
    layer_indices = list(range(L))

    model = CorrelatedGPLVM(
        n=N, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "attention"),
        n_heads=hp.get("n_heads", 4),
        n_attn_layers=hp.get("n_attn_layers", 2),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    likelihoods = [
        GaussianLikelihood(
            batch_shape=torch.Size([D]),
            noise_constraint=gpytorch.constraints.Interval(1e-4, 0.3),
        ).to(device)
        for _ in range(L)
    ]
    for i, lh in enumerate(likelihoods):
        lh.load_state_dict(ckpt["likelihood_state_dicts"][i])

    model.eval()
    for lh in likelihoods:
        lh.eval()

    # ── ID (train) signals ─────────────────────────────────────────────────────
    print("Encoding ID (train)...")
    id_sigs = compute_signals(model, likelihoods, Y_train_norm.to(device), layer_indices)
    mu_train_cpu = id_sigs["_mu_cpu"]
    add_neighbor_consistency(id_sigs, mu_train_cpu, layer_indices, K=10)

    ood_paths = manifest["ood"]

    # ── ImageNet-D plots ───────────────────────────────────────────────────────
    d_keys = [k for k in ood_paths if k.startswith("imagenetd_")]
    if d_keys:
        ood_dict = {}
        for k in d_keys:
            label = k.replace("imagenetd_", "ImageNet-D\n").capitalize()
            print(f"Encoding {k}...")
            ood_dict[label] = load_ood_signals(
                model, likelihoods, ood_paths[k],
                layer_names, Y_mean, Y_std, proj_Vs, device, layer_indices, mu_train_cpu,
            )
        out = os.path.join(OUTDIR, f"{prefix}_imagenetd.png")
        make_figure(args.arch, id_sigs, ood_dict, "ImageNet-D", out)

    # ── ImageNet-C: one plot per corruption (3 severities as columns) ──────────
    corruptions = sorted({
        k.rsplit("_s", 1)[0].replace("imagenetc_", "")
        for k in ood_paths if k.startswith("imagenetc_")
    })
    if corruptions:
        outdir_c = os.path.join(OUTDIR, f"{prefix}_imagenetc")
        os.makedirs(outdir_c, exist_ok=True)

        # Also produce a mean-per-severity summary
        severities = sorted({
            int(k.rsplit("_s", 1)[1])
            for k in ood_paths if k.startswith("imagenetc_")
        })

        # One combined figure: rows=signals, cols=severities, values averaged over corruptions
        print("Computing ImageNet-C per-severity means...")
        mean_ood: dict[int, dict[str, np.ndarray]] = {}
        for sev in severities:
            sev_keys = [k for k in ood_paths if k.startswith("imagenetc_") and k.endswith(f"_s{sev}")]
            sig_accum: dict[str, list] = {s: [] for s in SIGNALS}
            for k in sev_keys:
                print(f"  {k}...")
                sigs = load_ood_signals(
                    model, likelihoods, ood_paths[k],
                    layer_names, Y_mean, Y_std, proj_Vs, device, layer_indices, mu_train_cpu,
                )
                for s in SIGNALS:
                    sig_accum[s].append(sigs[s])
            mean_ood[sev] = {s: np.concatenate(sig_accum[s]) for s in SIGNALS}

        ood_dict_c = {f"ImageNet-C\nsev={sev}": mean_ood[sev] for sev in severities}
        out_c = os.path.join(OUTDIR, f"{prefix}_imagenetc_by_severity.png")
        make_figure(args.arch, id_sigs, ood_dict_c, "ImageNet-C (mean corruptions)", out_c)

    print("Done.")


if __name__ == "__main__":
    main()
