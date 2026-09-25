"""
Unsupervised OOD signal evaluation across all OOD datasets.

Signals (no labels used at any point):
  1. kl              : KL[ q(z_n) || p(z_n) ] summed over Q
  2. cross_var_mu    : variance of latent trajectory across layers, summed over Q
  3. gp_var          : mean GP predictive variance over selected (L, D)
  4. neighbor_cons   : cross-layer K-NN Jaccard distance (high = neighbor
                       identity shifts across layers, e.g. chimeric images)

Use --layers to restrict to a layer subset, e.g. --layers 1,2,3,4,5
Use --knn K to set the neighbourhood size (default 10)
"""
import argparse
import os
import sys
import numpy as np
import torch
import gpytorch
from gpytorch.likelihoods import GaussianLikelihood

sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import CorrelatedGPLVM, LAYER_NAMES
from load_data import (
    load_train, load_raw, load_test, apply_proj,
    get_arch_manifest, get_layer_names, ARCH_TARGET_DIM,
    TRAIN_DATA_PATH, TEST_DATA_PATH,
    OOD_IMAGENETD_BACKGROUND, OOD_IMAGENETD_MATERIAL, OOD_IMAGENETD_TEXTURE,
)

SIGNALS = ["kl", "cross_var_mu", "gp_var", "neighbor_cons"]


# ── Metric helpers ─────────────────────────────────────────────────────────────

def rank_auc(scores_ood, scores_id):
    """AUC = P(score_OOD > score_ID) via Mann-Whitney."""
    pos, neg = scores_ood[:, None], scores_id[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def spearman_corr(scores, labels):
    from scipy.stats import spearmanr
    r, _ = spearmanr(scores, labels)
    return float(r)


# ── GP / prior helpers ─────────────────────────────────────────────────────────

def se_kernel_matrix(layer_positions, log_lengthscale, device):
    pos   = torch.tensor(layer_positions, dtype=torch.float32, device=device)
    ls    = log_lengthscale.exp()
    diff2 = (pos[:, None] - pos[None, :]) ** 2
    K     = torch.exp(-0.5 * diff2 / ls ** 2)
    return K + 1e-2 * torch.eye(len(layer_positions), device=device)


def kl_per_image_subset(mu, log_sigma, K):
    """KL[ N(mu, diag(sigma^2)) || N(0, K) ] per image, summed over Q. Returns (N,)."""
    L_chol   = torch.linalg.cholesky(K)
    K_inv    = torch.cholesky_inverse(L_chol)
    log_det  = 2.0 * L_chol.diagonal().log().sum()
    B, L, Q  = mu.shape
    sigma2   = (2.0 * log_sigma).exp()
    trace    = (K_inv.diagonal()[None, :, None] * sigma2).sum(dim=(1, 2))
    mu_p     = mu.permute(0, 2, 1)
    quad     = (mu_p @ K_inv * mu_p).sum(dim=(1, 2))
    entropy  = -2.0 * log_sigma.sum(dim=(1, 2))
    return 0.5 * (trace + quad + Q * (-float(L) + log_det) + entropy)


# ── Neighbor consistency ───────────────────────────────────────────────────────

def compute_neighbor_consistency(mu_test, mu_train, layer_indices, K=10):
    """
    Cross-layer K-NN Jaccard distance (CPU tensors).

    At each layer, find the K nearest training images in latent space.
    Score = mean Jaccard distance between consecutive-layer neighbor sets.
    High score means the image's nearest neighbours change across layers —
    a signal of semantic inconsistency (e.g. chimeric composites).

    mu_test  : (N_test,  L_all, Q) CPU
    mu_train : (N_train, L_all, Q) CPU
    Returns  : (N_test,) numpy array
    """
    N_test = mu_test.shape[0]
    L_sub  = len(layer_indices)

    knn = []
    for l_idx in layer_indices:
        dists = torch.cdist(mu_test[:, l_idx, :], mu_train[:, l_idx, :])  # (N_test, N_train)
        _, idx = dists.topk(K, dim=1, largest=False)   # (N_test, K)
        knn.append(idx.numpy())

    scores = np.zeros(N_test)
    for i in range(L_sub - 1):
        AB         = np.concatenate([knn[i], knn[i + 1]], axis=1)        # (N_test, 2K)
        union_size = np.array([len(np.unique(row)) for row in AB])        # (N_test,)
        # |intersection| = 2K - |union|, Jaccard = intersection / union
        jaccard    = (2 * K - union_size) / union_size                     # (N_test,)
        scores    += (1.0 - jaccard)                                       # Jaccard distance

    scores /= max(L_sub - 1, 1)
    return scores


# ── Main computation ───────────────────────────────────────────────────────────

@torch.no_grad()
def compute_signals(model, likelihoods, Y_norm, layer_indices, K=10, chunk=256):
    """
    Compute all per-image signals for one dataset.

    Returns dict: signal_name -> (N,) numpy array.
    Special key "_mu_cpu": (N, L_all, Q) CPU tensor for neighbor consistency.
    """
    model.eval()
    for lh in likelihoods:
        lh.eval()

    N = Y_norm.shape[0]
    all_mu, all_ls = [], []

    for start in range(0, N, chunk):
        _, mu_c, ls_c = model.encoder(Y_norm[start:start + chunk])
        all_mu.append(mu_c)
        all_ls.append(ls_c)

    mu_all    = torch.cat(all_mu, dim=0)   # (N, L_all, Q) on device
    ls_all    = torch.cat(all_ls, dim=0)   # (N, L_all, Q) on device

    mu        = mu_all[:, layer_indices, :]
    log_sigma = ls_all[:, layer_indices, :]

    # 1. KL
    layer_positions = [i + 1 for i in layer_indices]
    K_sub = se_kernel_matrix(layer_positions, model.prior.log_lengthscale, mu.device)
    kl    = kl_per_image_subset(mu, log_sigma, K_sub).cpu().numpy()

    # 2. Cross-layer variance of mu
    cross_var_mu = mu.cpu().numpy().var(axis=1).sum(axis=-1)

    # 3. GP predictive variance
    gp_vars = []
    with gpytorch.settings.fast_pred_var():
        for l_idx in layer_indices:
            gp, lh = model.layer_gps[l_idx], likelihoods[l_idx]
            lvars  = []
            for start in range(0, N, chunk):
                var_l = lh(gp(mu_all[start:start + chunk, l_idx, :])).variance.t()
                lvars.append(var_l.cpu())
            gp_vars.append(torch.cat(lvars, dim=0))
    gp_var = torch.stack(gp_vars, dim=1).mean(dim=(1, 2)).numpy()

    return {
        "kl":           kl,
        "cross_var_mu": cross_var_mu,
        "gp_var":       gp_var,
        "_mu_cpu":      mu_all.cpu(),   # (N, L_all, Q) — for neighbor consistency
    }


def add_neighbor_consistency(signals, mu_train_cpu, layer_indices, K):
    """Compute neighbor_cons and add it to an existing signals dict in place."""
    signals["neighbor_cons"] = compute_neighbor_consistency(
        signals["_mu_cpu"], mu_train_cpu, layer_indices, K=K
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def print_signals(signals, id_signals, label=None):
    if label:
        print(f"\n{label}")
    print(f"  {'Signal':<20} {'ID mean':>10} {'OOD mean':>10} {'AUC':>7}")
    for sig in SIGNALS:
        auc = rank_auc(signals[sig], id_signals[sig])
        print(f"  {sig:<20} {id_signals[sig].mean():>10.4f} {signals[sig].mean():>10.4f} {auc:>7.3f}")


def print_visalign(signals, vis_labels_np):
    print(f"\nvisalign — within-dataset (n={len(vis_labels_np)}: "
          f"{int((vis_labels_np==0).sum())} ID, {int((vis_labels_np==1).sum())} OOD)")
    print(f"  {'Signal':<20} {'ID mean':>10} {'OOD mean':>10} {'AUC':>7} {'Spearman r':>12}")
    for sig in SIGNALS:
        scores   = signals[sig]
        id_mean  = scores[vis_labels_np == 0].mean()
        ood_mean = scores[vis_labels_np == 1].mean()
        auc      = rank_auc(scores[vis_labels_np == 1], scores[vis_labels_np == 0])
        r        = spearman_corr(scores, vis_labels_np)
        print(f"  {sig:<20} {id_mean:>10.4f} {ood_mean:>10.4f} {auc:>7.3f} {r:>12.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-path", default="saved_models/correlated_prob_embeddings.pt")
    ap.add_argument("--chunk",  type=int, default=256)
    ap.add_argument("--knn",    type=int, default=10,
                    help="Neighbourhood size K for neighbor_cons signal (default 10)")
    ap.add_argument("--layers", default=None,
                    help="1-indexed comma-separated layers, e.g. '1,2,3'. Default: all.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    hp   = ckpt["hparams"]

    # ── Recover arch metadata from checkpoint ─────────────────────────────────
    arch        = ckpt.get("arch")           # None for old vit_dino checkpoints
    layer_names = ckpt.get("layer_names", LAYER_NAMES)
    proj_Vs     = ckpt.get("proj_Vs")        # list of (D_l, target_dim) or None
    Y_mean      = ckpt["Y_mean"]
    Y_std       = ckpt["Y_std"]

    manifest = get_arch_manifest(arch if arch else "vit_dino")
    print(f"Arch: {arch or 'vit_dino'}  |  layers={layer_names}  |  projected={proj_Vs is not None}")

    def to_input(path):
        """Load raw embeddings from path, apply projection + z-normalisation."""
        if proj_Vs is not None:
            Y, labels = apply_proj(path, layer_names, proj_Vs)
        else:
            Y, labels = load_raw(path, layer_names)[:2]
        return (Y - Y_mean) / Y_std, labels

    # ── Load ID train set ──────────────────────────────────────────────────────
    Y_train_norm, _ = to_input(manifest["train"])
    N, L, D = Y_train_norm.shape
    print(f"ID (imagenet): N={N}, L={L}, D={D}")

    layer_indices = list(range(L)) if args.layers is None else \
                    [int(x) - 1 for x in args.layers.split(",")]
    print(f"Layers: {[i+1 for i in layer_indices]}  K={args.knn}")

    # ── Build model ────────────────────────────────────────────────────────────
    model = CorrelatedGPLVM(
        n=N, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "mlp"),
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

    # ── ID signals ────────────────────────────────────────────────────────────
    print("\nEncoding imagenet train set (ID)...")
    id_signals = compute_signals(
        model, likelihoods, Y_train_norm.to(device), layer_indices,
        K=args.knn, chunk=args.chunk
    )
    mu_train_cpu = id_signals["_mu_cpu"]
    id_signals["neighbor_cons"] = compute_neighbor_consistency(
        mu_train_cpu, mu_train_cpu, layer_indices, K=args.knn
    )

    # ── Visalign (labeled within-dataset) ─────────────────────────────────────
    Y_vis_norm, vis_labels = to_input(manifest["test"])
    vis_labels_np = vis_labels.numpy().astype(float)
    vis_signals   = compute_signals(
        model, likelihoods, Y_vis_norm.to(device), layer_indices,
        K=args.knn, chunk=args.chunk
    )
    add_neighbor_consistency(vis_signals, mu_train_cpu, layer_indices, args.knn)
    print_visalign(vis_signals, vis_labels_np)

    # ── OOD datasets (all available for this arch) ────────────────────────────
    ood_paths = manifest["ood"]
    if not ood_paths:
        print(f"\nNo OOD datasets registered for arch={arch or 'vit_dino'} yet.")
    for dataset_name, path in ood_paths.items():
        if not os.path.exists(path):
            print(f"\nSkipping {dataset_name}: {path} not found")
            continue
        Y_ood_norm, _ = to_input(path)
        ood_signals   = compute_signals(
            model, likelihoods, Y_ood_norm.to(device), layer_indices,
            K=args.knn, chunk=args.chunk
        )
        add_neighbor_consistency(ood_signals, mu_train_cpu, layer_indices, args.knn)
        print_signals(ood_signals, id_signals, label=f"{dataset_name} (n={len(Y_ood_norm)})")


if __name__ == "__main__":
    main()
