"""
Train/test variant of the Correlated-Layer GPLVM synthetic demo.

Same generative model, training objective, and hyperparameters as
`synthetic_correlated_gplvm.py` (fixed W, linear-Gaussian likelihood,
correlated SE prior over layers, KL annealing over the first 70% of
STEPS). The only change: the free per-image Z_mu / Z_log_sigma
parameters are replaced by an amortised encoder

    phi: y_{nl} (R^D) -> (mu_{nl}, log_sigma_{nl}) (R^Q each)

shared across images and layers, so the trained model can be applied to
held-out images without retraining.

Train on a subset of smooth images; evaluate the frozen encoder on
held-out smooth images (in-distribution) and abrupt images (OOD), using
the same metrics, plots, and "perfectly separable" checks as the
transductive demo.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import trange
import matplotlib.pyplot as plt

from synthetic_correlated_gplvm import (
    SEED, L, Q, D, STEPS, LR, NOISE_VAR,
    generate_data, CorrelatedPrior, BLUE, RED,
    _traj_plot, _path2d_plot,
)

SPLIT_SEED     = 1
N_SMOOTH_TRAIN = 60
N_SMOOTH_TEST  = 10
HIDDEN_DIM     = 64


# ---------------------------------------------------------------------------
# Amortised encoder + model
# ---------------------------------------------------------------------------

class AmortisedEncoder(nn.Module):
    """y_{nl} (R^D) -> (mu_{nl}, log_sigma_{nl}) (R^Q each), shared weights
    across images and layers."""

    def __init__(self, d, latent_dim, hidden=HIDDEN_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2 * latent_dim),
        )
        with torch.no_grad():
            self.net[-1].bias[latent_dim:] = -3.0   # matches Z_log_sigma init

    def forward(self, y):
        mu, log_sigma = self.net(y).split(self.latent_dim, dim=-1)
        return mu, log_sigma


class SyntheticCorrelatedGPLVMEncoder(nn.Module):
    """Same generative model as SyntheticCorrelatedGPLVM (fixed W,
    linear-Gaussian likelihood, correlated SE prior over layers), but z_{nl}
    comes from an amortised encoder instead of free per-image parameters."""

    def __init__(self, n_layers, latent_dim, d_out, W):
        super().__init__()
        self.n_layers = n_layers
        self.encoder  = AmortisedEncoder(d_out, latent_dim)
        self.prior    = CorrelatedPrior(n_layers)
        self.register_buffer("W", W)   # (D, Q) -- fixed, not learned

    def encode(self, Y):
        return self.encoder(Y)

    @staticmethod
    def sample_z(mu, log_sigma):
        return mu + log_sigma.exp() * torch.randn_like(mu)


# ---------------------------------------------------------------------------
# Training (smooth train images only)
# ---------------------------------------------------------------------------

def train(model, Y, steps=STEPS, lr=LR):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for step in trange(steps, desc="Training (smooth train only)"):
        opt.zero_grad()

        mu, log_sigma = model.encode(Y)
        z = model.sample_z(mu, log_sigma)

        y_pred = z @ model.W.t()
        recon  = 0.5 / NOISE_VAR * ((Y - y_pred) ** 2).sum()

        kl_w = min(1.0, step / (steps * 0.7))
        kl   = model.prior.kl(mu, log_sigma)
        loss = recon + kl * kl_w

        loss.backward()
        opt.step()
        losses.append(loss.item())

    return losses


@torch.no_grad()
def get_latents(model, Y):
    mu, log_sigma = model.encode(Y)
    return mu.cpu().numpy(), log_sigma.exp().cpu().numpy()


# ---------------------------------------------------------------------------
# Evaluation (held-out test images, frozen encoder)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_reconstruction(mu, W, Y, labels):
    """Held-out per-layer R^2 using the encoder mean mu, split by label."""
    y_pred = mu @ W.T   # (N, L, D)

    print("\n=== Held-out reconstruction R^2 per layer ===")
    for name, mask in [("smooth", labels == 0), ("abrupt", labels == 1)]:
        r2s = []
        for l in range(Y.shape[1]):
            y_true = Y[mask, l, :]
            y_hat  = y_pred[mask, l, :]
            ss_res = ((y_true - y_hat) ** 2).sum()
            ss_tot = ((y_true - y_true.mean(0)) ** 2).sum()
            r2s.append(1 - ss_res / ss_tot)
        print(f"  {name:>6s} (n={mask.sum():2d}) | mean R^2 = {np.mean(r2s):.4f}  "
              f"(per layer: {', '.join(f'{r:.2f}' for r in r2s)})")


@torch.no_grad()
def cross_layer_variance(mu, W, labels):
    """Cross-layer variance of mu and reconstructed Y, split by smooth / abrupt."""
    Y_pred = mu @ W.T   # (N, L, D)

    cross_var_z = mu.var(axis=1).sum(axis=-1)        # (N,) summed over Q
    cross_var_y = Y_pred.var(axis=1).mean(axis=-1)   # (N,) averaged over D

    smooth = labels == 0
    abrupt = labels == 1

    for name, cv in [("mu (sum over Q)", cross_var_z),
                      ("Y_pred (mean over D)", cross_var_y)]:
        print(f"\n=== Cross-layer variance of {name} (held-out) ===")
        print(f"  Smooth  n={smooth.sum():3d} | "
              f"mean={cv[smooth].mean():.4f}  std={cv[smooth].std():.4f}  max={cv[smooth].max():.4f}")
        print(f"  Abrupt  n={abrupt.sum():3d} | "
              f"mean={cv[abrupt].mean():.4f}  std={cv[abrupt].std():.4f}  min={cv[abrupt].min():.4f}")
        print(f"  Perfectly separable: {cv[abrupt].min() > cv[smooth].max()}")

    return cross_var_z


def _hist_log(ax, groups, xlabel, title):
    """Overlapping histograms of log10(data) with shared bins, so that groups
    spanning very different scales (e.g. smooth vs abrupt KL / cross-layer
    variance) are both visible."""
    log_vals = [np.log10(g[0]) for g in groups]
    all_vals = np.concatenate(log_vals)
    bins = np.linspace(all_vals.min(), all_vals.max(), 20)
    for (_, color, label), lv in zip(groups, log_vals):
        ax.hist(lv, bins=bins, alpha=0.6, color=color, label=label, density=True)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=8)


@torch.no_grad()
def per_image_kl(model, mu, sigma, labels):
    """Per-image KL as OOD signal -- should be higher for abrupt images."""
    mu_t        = torch.from_numpy(mu).to(model.W.device)
    log_sigma_t = torch.from_numpy(np.log(sigma)).to(model.W.device)
    kl_n        = model.prior.kl_per_image(mu_t, log_sigma_t).cpu().numpy()

    smooth = labels == 0
    abrupt = labels == 1
    print("\n=== Per-image KL (summed over L and Q, held-out) ===")
    print(f"  Smooth  n={smooth.sum():3d} | "
          f"mean={kl_n[smooth].mean():.4f}  std={kl_n[smooth].std():.4f}  max={kl_n[smooth].max():.4f}")
    print(f"  Abrupt  n={abrupt.sum():3d} | "
          f"mean={kl_n[abrupt].mean():.4f}  std={kl_n[abrupt].std():.4f}  min={kl_n[abrupt].min():.4f}")
    print(f"  Perfectly separable: {kl_n[abrupt].min() > kl_n[smooth].max()}")

    fig, ax = plt.subplots(figsize=(7, 4))
    _hist_log(
        ax,
        [(kl_n[smooth], BLUE, "smooth (test)"), (kl_n[abrupt], RED, "abrupt (test, OOD)")],
        r"Per-image KL[ q(z_n) || p(z_n) ]  ($\log_{10}$ scale)",
        "Held-out OOD signal — per-image KL: smooth vs abrupt",
    )
    ax.set_ylabel("Density")
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/per_image_kl_traintest.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/per_image_kl_traintest.png")
    return kl_n


# ---------------------------------------------------------------------------
# Plotting (held-out test images)
# ---------------------------------------------------------------------------

def plot_reconstruction(mu, W, Y, labels):
    """True vs predicted Y heatmaps for one held-out smooth and one held-out
    abrupt image."""
    y_pred_all = mu @ W.T   # (N, L, D)
    smooth_idx = int(np.where(labels == 0)[0][0])
    abrupt_idx = int(np.where(labels == 1)[0][0])

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for row, (img_idx, group) in enumerate([(smooth_idx, "smooth"),
                                             (abrupt_idx, "abrupt")]):
        Y_true_img = Y[img_idx]
        Y_pred_img = y_pred_all[img_idx]
        vlim = max(abs(Y_true_img).max(), abs(Y_pred_img).max())

        for col, (mat, title) in enumerate([
            (Y_true_img, f"True Y — {group} #{img_idx} (held-out)"),
            (Y_pred_img, f"Predicted Y — {group} #{img_idx} (held-out)"),
        ]):
            im = axes[row, col].imshow(mat, aspect="auto", cmap="coolwarm",
                                        vmin=-vlim, vmax=vlim)
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].set_xlabel("Embedding dim")
            axes[row, col].set_ylabel("Layer")
            axes[row, col].set_yticks(range(L))
            axes[row, col].set_yticklabels(range(1, L + 1), fontsize=7)
            fig.colorbar(im, ax=axes[row, col], fraction=0.04, pad=0.02)

    fig.suptitle("Held-out reconstruction: True vs Predicted Y  (W mu)", fontsize=12)
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/reconstruction_traintest.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/reconstruction_traintest.png")


def plot_latent_trajectories(Z_true, mu, labels, n_show=6):
    smooth_idx = np.where(labels == 0)[0][:n_show]
    abrupt_idx = np.where(labels == 1)[0][:n_show]
    layers     = np.arange(L)
    cmap       = plt.get_cmap("plasma")
    layer_cols = [cmap(l / (L - 1)) for l in range(L)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for row, (indices, group_label) in enumerate([
        (smooth_idx, "smooth (held-out)"),
        (abrupt_idx, "abrupt (held-out / OOD)"),
    ]):
        for col, (traj, title) in enumerate([
            (Z_true, "Ground-truth Z"),
            (mu,     "Recovered μ (frozen encoder)"),
        ]):
            ax = axes[row, col]
            for i in indices:
                xs, ys = traj[i, :, 0], traj[i, :, 1]
                for l in range(L - 1):
                    ax.plot(xs[l:l + 2], ys[l:l + 2], color=layer_cols[l], lw=1.5, alpha=0.8)
                ax.scatter(xs, ys, c=layers, cmap="plasma", s=30, zorder=3, vmin=0, vmax=L - 1)
                ax.scatter(xs[0],  ys[0],  marker="o", s=60,  color="white",
                           edgecolors="black", lw=0.8, zorder=4)
                ax.scatter(xs[-1], ys[-1], marker="*", s=100, color="black", zorder=4)
            ax.set_xlabel("dim 0")
            ax.set_ylabel("dim 1")
            ax.set_title(f"{title} — {group_label} (n={len(indices)})")

    sm = plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(1, L))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.04)
    cbar.set_label("Layer index")
    cbar.set_ticks(np.linspace(1, L, L))
    cbar.set_ticklabels([str(i) for i in range(1, L + 1)])

    fig.suptitle(
        "Held-out latent trajectories — frozen encoder applied to unseen images  "
        "(○ = layer 1,  ★ = last layer,  colour = layer)",
        fontsize=12,
    )
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/synthetic_latent_trajectories_traintest.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/synthetic_latent_trajectories_traintest.png")


def plot_results(Z_true, labels, mu, cross_var, losses):
    smooth = labels == 0
    abrupt = labels == 1

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    _traj_plot(axes[0, 0], Z_true, labels, dim=0,
               title="Ground-truth Z (dim 0) over layers — held-out")
    _traj_plot(axes[0, 1], mu, labels, dim=0,
               title="Recovered μ (dim 0) over layers — held-out")

    axes[0, 2].plot(losses, lw=0.8)
    axes[0, 2].set_title(f"ELBO loss (train, smooth only)\nfinal: {losses[-1]:.0f}")
    axes[0, 2].set_xlabel("Step")

    _path2d_plot(axes[1, 0], Z_true, labels, title="Ground-truth Z — 2D paths (held-out)")
    _path2d_plot(axes[1, 1], mu,     labels, title="Recovered μ — 2D paths (held-out)")

    _hist_log(
        axes[1, 2],
        [(cross_var[smooth], BLUE, "smooth"), (cross_var[abrupt], RED, "abrupt")],
        r"Cross-layer variance of recovered latent means  ($\log_{10}$ scale)",
        r"OOD signal: $\mathrm{Var}_l(\mu_{n,l})$ summed over $Q$",
    )

    fig.suptitle("Correlated-Layer GPLVM (linear likelihood, amortised encoder) — "
                  "train on smooth, evaluate on held-out", fontsize=13)
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/synthetic_correlated_gplvm_traintest.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/synthetic_correlated_gplvm_traintest.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    Z_true, Y, labels, W = generate_data()
    print(f"Data: N={Y.shape[0]}, L={L}, Q={Q}, D={D}")

    smooth_idx = np.where(labels == 0)[0]
    abrupt_idx = np.where(labels == 1)[0]

    rng  = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(smooth_idx)
    train_idx       = perm[:N_SMOOTH_TRAIN]
    test_smooth_idx = perm[N_SMOOTH_TRAIN:N_SMOOTH_TRAIN + N_SMOOTH_TEST]
    test_idx        = np.concatenate([test_smooth_idx, abrupt_idx])

    print(f"Split: train(smooth)={len(train_idx)}  "
          f"test(smooth)={len(test_smooth_idx)}  test(abrupt/OOD)={len(abrupt_idx)}")

    W = W.to(device)
    Y = Y.to(device)
    Y_train     = Y[train_idx]
    Y_test      = Y[test_idx]
    labels_test = labels[test_idx]
    Z_true_test = Z_true[test_idx].numpy()

    model  = SyntheticCorrelatedGPLVMEncoder(L, Q, D, W).to(device)
    losses = train(model, Y_train)

    print(f"\nLearned prior lengthscale: {model.prior.log_ls.exp().item():.3f}  "
          f"(data generated with λ=10 for smooth, multi-step for abrupt)")

    mu_test, sigma_test = get_latents(model, Y_test)
    W_np      = W.cpu().numpy()
    Y_test_np = Y_test.cpu().numpy()

    evaluate_reconstruction(mu_test, W_np, Y_test_np, labels_test)
    cross_var_test = cross_layer_variance(mu_test, W_np, labels_test)
    per_image_kl(model, mu_test, sigma_test, labels_test)

    plot_reconstruction(mu_test, W_np, Y_test_np, labels_test)
    plot_latent_trajectories(Z_true_test, mu_test, labels_test)
    plot_results(Z_true_test, labels_test, mu_test, cross_var_test, losses)
