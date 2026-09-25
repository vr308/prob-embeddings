"""
Synthetic demonstration of the Correlated-Layer GPLVM.

N=100 "images", L=8 transformer layers, Q=2 latent dims, D=32 output dims.
  - 70 smooth images : z_{n,l} follows a GP over layer indices (λ=10)
  - 30 abrupt images : z_{n,l} is a hard step function across layers

Generative model:  y_{nl} = W z_{nl} + ε,  ε ~ N(0, σ²I)
W is fixed and known — used directly in the likelihood, making Z identified.

ELBO = E_q[log p(Y|Z)] - KL[q(Z) || p(Z)]
     = -1/(2σ²) Σ_{n,l} ||y_{nl} - W z_{nl}||² - KL

OOD signal: Var_l(μ_{n,l}) — cross-layer variance of recovered latent means —
is high for abrupt images and low for smooth ones.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import trange
import matplotlib.pyplot as plt

SEED      = 0
N         = 100
L         = 8
Q         = 2
D         = 32
N_SMOOTH  = 70
N_ABRUPT  = 30
STEPS     = 5000
LR        = 1e-3
NOISE_STD = 0.1
NOISE_VAR = NOISE_STD ** 2


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_data():
    rng    = np.random.default_rng(SEED)
    layers = np.arange(1, L + 1, dtype=np.float32)
    W      = rng.standard_normal((D, Q)) / np.sqrt(Q)   # fixed generative map

    Z_list, labels = [], []

    # Smooth: GP trajectory with long lengthscale over layer indices
    diff2   = (layers[:, None] - layers[None, :]) ** 2
    K_prior = np.exp(-0.5 * diff2 / 10.0 ** 2) + 1e-6 * np.eye(L)
    Lc      = np.linalg.cholesky(K_prior)
    for _ in range(N_SMOOTH):
        z = Lc @ rng.standard_normal((L, Q))            # (L, Q)
        Z_list.append(z)
        labels.append(0)

    # Abrupt: 2-3 hard steps, each with guaranteed minimum jump of 2
    for _ in range(N_ABRUPT):
        n_jumps   = rng.integers(2, 4)
        ks        = sorted(rng.choice(np.arange(1, L), size=n_jumps, replace=False))
        segments  = [rng.standard_normal(Q)]
        for _ in range(n_jumps):
            jump = np.sign(rng.standard_normal(Q)) * (2.0 + np.abs(rng.standard_normal(Q)))
            segments.append(segments[-1] + jump)
        z          = np.empty((L, Q))
        boundaries = [0] + ks + [L]
        for s, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            z[start:end] = segments[s] + 0.05 * rng.standard_normal((end - start, Q))
        Z_list.append(z)
        labels.append(1)

    Z_np = np.stack(Z_list).astype(np.float32)          # (N, L, Q)
    Y_np = (Z_np @ W.T
            + NOISE_STD * rng.standard_normal((N, L, D))).astype(np.float32)  # (N, L, D)

    return (
        torch.from_numpy(Z_np),
        torch.from_numpy(Y_np),
        np.array(labels, dtype=int),
        torch.from_numpy(W.astype(np.float32)),
    )


# ---------------------------------------------------------------------------
# Correlated prior: SE kernel over layer indices, learnable lengthscale
# ---------------------------------------------------------------------------

class CorrelatedPrior(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.log_ls = nn.Parameter(torch.tensor(float(np.log(2.0))))
        self.register_buffer("idx", torch.arange(1, n_layers + 1, dtype=torch.float))

    def kernel(self):
        ls = self.log_ls.exp()
        d2 = (self.idx[:, None] - self.idx[None, :]) ** 2
        K  = torch.exp(-0.5 * d2 / ls ** 2)
        return K + 1e-5 * torch.eye(len(self.idx), device=K.device)

    def kl(self, mu, log_sigma):
        """
        KL[ N(mu, diag(σ²)) || N(0, K) ] summed over (batch, Q).
        mu, log_sigma : (N, L, Q)
        """
        K       = self.kernel()
        Lc      = torch.linalg.cholesky(K)
        K_inv   = torch.cholesky_inverse(Lc)
        log_det = 2.0 * Lc.diagonal().log().sum()
        B, Lv, Qv = mu.shape
        sigma2  = (2.0 * log_sigma).exp()
        trace   = (K_inv.diagonal()[None, :, None] * sigma2).sum()
        quad    = (mu.permute(0, 2, 1) @ K_inv * mu.permute(0, 2, 1)).sum()
        const   = B * Qv * (-float(Lv) + log_det)
        entropy = -2.0 * log_sigma.sum()
        return 0.5 * (trace + quad + const + entropy)

    def kl_per_image(self, mu, log_sigma):
        """
        Per-image KL[ N(mu_n, diag(σ²_n)) || N(0, K) ] summed over Q.
        mu, log_sigma : (N, L, Q)
        Returns: (N,)
        """
        K       = self.kernel()
        Lc      = torch.linalg.cholesky(K)
        K_inv   = torch.cholesky_inverse(Lc)
        log_det = 2.0 * Lc.diagonal().log().sum()
        _, Lv, Qv = mu.shape
        sigma2  = (2.0 * log_sigma).exp()                        # (N, L, Q)
        trace   = (K_inv.diagonal()[None, :, None] * sigma2).sum(dim=(1, 2))  # (N,)
        mu_t    = mu.permute(0, 2, 1)                            # (N, Q, L)
        quad    = (mu_t @ K_inv * mu_t).sum(dim=(1, 2))          # (N,)
        const   = Qv * (-float(Lv) + log_det)                   # scalar
        entropy = -2.0 * log_sigma.sum(dim=(1, 2))               # (N,)
        return 0.5 * (trace + quad + const + entropy)            # (N,)


# ---------------------------------------------------------------------------
# Model: Bayesian latent variables + correlated prior + fixed linear likelihood
# ---------------------------------------------------------------------------

class SyntheticCorrelatedGPLVM(nn.Module):
    def __init__(self, n, n_layers, latent_dim, W):
        super().__init__()
        self.n        = n
        self.n_layers = n_layers
        self.Z_mu        = nn.Parameter(1.0 * torch.randn(n, n_layers, latent_dim))
        self.Z_log_sigma = nn.Parameter(torch.full((n, n_layers, latent_dim), -3.0))
        self.prior       = CorrelatedPrior(n_layers)
        self.register_buffer("W", W)   # (D, Q) — fixed, not learned

    def sample_z(self):
        return self.Z_mu + self.Z_log_sigma.exp() * torch.randn_like(self.Z_mu)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, Y, steps=STEPS, lr=LR):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for step in trange(steps, desc="Training"):
        opt.zero_grad()

        z   = model.sample_z()                        # (N, L, Q)
        mu  = model.Z_mu
        lsg = model.Z_log_sigma

        # Linear Gaussian reconstruction: -log p(Y|Z) ∝ 1/(2σ²)||Y - ZW^T||²
        y_pred = z @ model.W.t()                      # (N, L, D)
        recon  = 0.5 / NOISE_VAR * ((Y - y_pred) ** 2).sum()

        kl_w = min(1.0, step / (steps * 0.7))
        kl   = model.prior.kl(mu, lsg)
        loss = recon + kl * kl_w

        loss.backward()
        opt.step()
        losses.append(loss.item())

    return losses


@torch.no_grad()
def get_latents(model):
    return model.Z_mu.cpu().numpy(), model.Z_log_sigma.exp().cpu().numpy()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_reconstruction(model, Y):
    """Per-layer in-sample R² using the posterior mean Z_mu."""
    model.eval()
    y_pred = model.Z_mu.detach() @ model.W.t()   # (N, L, D)

    r2s = []
    for l in range(model.n_layers):
        y_true = Y[:, l, :]
        y_hat  = y_pred[:, l, :]
        ss_res = ((y_true - y_hat) ** 2).sum()
        ss_tot = ((y_true - y_true.mean(0)) ** 2).sum()
        r2s.append((1 - ss_res / ss_tot).item())

    print("\n=== In-sample reconstruction R² per layer ===")
    for l, r2 in enumerate(r2s):
        print(f"  Layer {l + 1}: R² = {r2:.4f}")
    print(f"  Mean R²: {np.mean(r2s):.4f}")
    model.train()
    return r2s


@torch.no_grad()
def print_cross_layer_variance(model, labels):
    """Cross-layer variance of Z_mu and reconstructed Y, split by smooth / abrupt."""
    Z_mu_np   = model.Z_mu.detach().cpu().numpy()          # (N, L, Q)
    W_np      = model.W.cpu().numpy()                       # (D, Q)
    Y_pred_np = Z_mu_np @ W_np.T                           # (N, L, D)

    cross_var_z = Z_mu_np.var(axis=1).sum(axis=-1)         # (N,) summed over Q
    cross_var_y = Y_pred_np.var(axis=1).mean(axis=-1)      # (N,) averaged over D

    smooth = labels == 0
    abrupt = labels == 1

    for name, cv in [("Z_mu (sum over Q)", cross_var_z),
                     ("Y_pred (mean over D)", cross_var_y)]:
        print(f"\n=== Cross-layer variance of {name} ===")
        print(f"  Smooth  n={smooth.sum():3d} | "
              f"mean={cv[smooth].mean():.4f}  "
              f"std={cv[smooth].std():.4f}  "
              f"max={cv[smooth].max():.4f}")
        print(f"  Abrupt  n={abrupt.sum():3d} | "
              f"mean={cv[abrupt].mean():.4f}  "
              f"std={cv[abrupt].std():.4f}  "
              f"min={cv[abrupt].min():.4f}")
        print(f"  Perfectly separable: {cv[abrupt].min() > cv[smooth].max()}")

    return cross_var_z


@torch.no_grad()
def print_per_image_kl(model, labels):
    """Per-image KL as OOD signal — should be higher for abrupt images."""
    mu        = model.Z_mu.detach()
    log_sigma = model.Z_log_sigma.detach()
    kl_n      = model.prior.kl_per_image(mu, log_sigma).cpu().numpy()  # (N,)

    smooth = labels == 0
    abrupt = labels == 1
    print("\n=== Per-image KL (summed over L and Q) ===")
    print(f"  Smooth  n={smooth.sum():3d} | "
          f"mean={kl_n[smooth].mean():.4f}  "
          f"std={kl_n[smooth].std():.4f}  "
          f"max={kl_n[smooth].max():.4f}")
    print(f"  Abrupt  n={abrupt.sum():3d} | "
          f"mean={kl_n[abrupt].mean():.4f}  "
          f"std={kl_n[abrupt].std():.4f}  "
          f"min={kl_n[abrupt].min():.4f}")
    print(f"  Perfectly separable: {kl_n[abrupt].min() > kl_n[smooth].max()}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(kl_n[smooth], bins=20, alpha=0.65, color=BLUE, label="smooth", density=True)
    ax.hist(kl_n[abrupt], bins=20, alpha=0.65, color=RED,  label="abrupt", density=True)
    ax.set_xlabel("Per-image KL[ q(z_n) || p(z_n) ]")
    ax.set_ylabel("Density")
    ax.set_title("OOD signal — per-image KL: smooth vs abrupt")
    ax.legend()
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/per_image_kl.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/per_image_kl.png")
    return kl_n


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

BLUE  = "#4C72B0"
RED   = "#DD4949"
LBLUE = "#A8BFE0"
LRED  = "#F0A0A0"


def _traj_plot(ax, traj, labels, dim=0, title=""):
    layers = np.arange(1, L + 1)
    smooth = labels == 0
    abrupt = labels == 1
    for i in np.where(smooth)[0]:
        ax.plot(layers, traj[i, :, dim], color=BLUE, alpha=0.15, lw=1)
    for i in np.where(abrupt)[0]:
        ax.plot(layers, traj[i, :, dim], color=RED, alpha=0.5, lw=1)
    ax.plot([], [], color=BLUE, label=f"smooth (n={smooth.sum()})")
    ax.plot([], [], color=RED,  label=f"abrupt (n={abrupt.sum()})")
    ax.set_xlabel("Layer")
    ax.set_title(title)
    ax.legend(fontsize=8)


def _path2d_plot(ax, traj, labels, title=""):
    smooth = labels == 0
    abrupt = labels == 1
    for i in np.where(smooth)[0]:
        ax.plot(traj[i, :, 0], traj[i, :, 1], color=BLUE, alpha=0.15, lw=0.8)
    for i in np.where(abrupt)[0]:
        ax.plot(traj[i, :, 0], traj[i, :, 1], color=RED,  alpha=0.5,  lw=0.8)
    ax.set_xlabel("dim 0")
    ax.set_ylabel("dim 1")
    ax.set_title(title)


def _heatmap_grid(Y_np, indices, title, fname):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, i in zip(axes.flat, indices):
        im = ax.imshow(Y_np[i], aspect="auto", interpolation="nearest", cmap="coolwarm")
        ax.set_title(f"Image {i}", fontsize=9)
        ax.set_xlabel("Embedding dim", fontsize=8)
        ax.set_ylabel("Layer", fontsize=8)
        ax.set_yticks(range(L))
        ax.set_yticklabels(range(1, L + 1), fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {fname}")


def plot_data(Y, labels):
    Y_np       = Y.numpy()
    smooth_idx = np.where(labels == 0)[0][:6]
    abrupt_idx = np.where(labels == 1)[0][:6]

    _heatmap_grid(Y_np, smooth_idx,
                  "Y heatmaps — smooth images  (rows = layers, cols = embedding dims)",
                  "plots/smooth_heatmaps.png")
    _heatmap_grid(Y_np, abrupt_idx,
                  "Y heatmaps — abrupt images  (rows = layers, cols = embedding dims)",
                  "plots/abrupt_heatmaps.png")

    y_std = Y_np.std(axis=1).mean(axis=-1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_std[labels == 0], bins=20, alpha=0.65, color=BLUE, label="smooth", density=True)
    ax.hist(y_std[labels == 1], bins=20, alpha=0.65, color=RED,  label="abrupt", density=True)
    ax.set_xlabel("Cross-layer std of Y  (mean over embedding dims)")
    ax.set_ylabel("Density")
    ax.set_title("OOD signal — cross-layer std: smooth vs abrupt")
    ax.legend()
    fig.tight_layout()
    plt.savefig("plots/ood_signal_histogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/ood_signal_histogram.png")


def plot_latent_trajectories(Z_true, Z_mu, labels, n_show=6):
    Z_true_np  = Z_true.numpy() if torch.is_tensor(Z_true) else Z_true
    smooth_idx = np.where(labels == 0)[0][:n_show]
    abrupt_idx = np.where(labels == 1)[0][:n_show]
    layers     = np.arange(L)
    cmap       = plt.get_cmap("plasma")
    layer_cols = [cmap(l / (L - 1)) for l in range(L)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for row, (indices, group_label) in enumerate([
        (smooth_idx, "smooth"),
        (abrupt_idx, "abrupt"),
    ]):
        for col, (traj, title) in enumerate([
            (Z_true_np, "Ground-truth Z"),
            (Z_mu,      "Recovered μ"),
        ]):
            ax = axes[row, col]
            for i in indices:
                xs, ys = traj[i, :, 0], traj[i, :, 1]
                for l in range(L - 1):
                    ax.plot(xs[l:l+2], ys[l:l+2], color=layer_cols[l], lw=1.5, alpha=0.8)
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
        "Latent trajectories per image in 2D  "
        "(○ = layer 1,  ★ = last layer,  colour = layer)",
        fontsize=12,
    )
    plt.savefig("plots/synthetic_latent_trajectories.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/synthetic_latent_trajectories.png")


@torch.no_grad()
def plot_reconstruction(model, Y, labels):
    """True vs predicted Y heatmaps for one smooth and one abrupt image."""
    model.eval()
    y_pred_all = model.Z_mu.detach() @ model.W.t()   # (N, L, D)
    smooth_idx = int(np.where(labels == 0)[0][0])
    abrupt_idx = int(np.where(labels == 1)[0][0])

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for row, (img_idx, group) in enumerate([(smooth_idx, "smooth"),
                                             (abrupt_idx, "abrupt")]):
        Y_true_img = Y[img_idx].cpu().numpy()                  # (L, D)
        Y_pred_img = y_pred_all[img_idx].cpu().numpy()         # (L, D)
        vlim = max(abs(Y_true_img).max(), abs(Y_pred_img).max())

        for col, (mat, title) in enumerate([
            (Y_true_img, f"True Y — {group} #{img_idx}"),
            (Y_pred_img, f"Predicted Y — {group} #{img_idx}"),
        ]):
            im = axes[row, col].imshow(mat, aspect="auto", cmap="coolwarm",
                                        vmin=-vlim, vmax=vlim)
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].set_xlabel("Embedding dim")
            axes[row, col].set_ylabel("Layer")
            axes[row, col].set_yticks(range(L))
            axes[row, col].set_yticklabels(range(1, L + 1), fontsize=7)
            fig.colorbar(im, ax=axes[row, col], fraction=0.04, pad=0.02)

    fig.suptitle("Reconstruction: True vs Predicted Y  (W Z_mu)", fontsize=12)
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/reconstruction.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/reconstruction.png")
    model.train()


def plot_results(Z_true, labels, Z_mu, cross_var, losses):
    Z_true_np = Z_true.numpy()
    smooth    = labels == 0
    abrupt    = labels == 1

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    _traj_plot(axes[0, 0], Z_true_np, labels, dim=0,
               title="Ground-truth Z (dim 0) over layers")
    _traj_plot(axes[0, 1], Z_mu, labels, dim=0,
               title="Recovered μ (dim 0) over layers")

    axes[0, 2].plot(losses, lw=0.8)
    axes[0, 2].set_title(f"ELBO loss  (final: {losses[-1]:.0f})")
    axes[0, 2].set_xlabel("Step")

    _path2d_plot(axes[1, 0], Z_true_np, labels, title="Ground-truth Z — 2D paths")
    _path2d_plot(axes[1, 1], Z_mu,      labels, title="Recovered μ — 2D paths")

    ax = axes[1, 2]
    ax.hist(cross_var[smooth], bins=20, alpha=0.65, color=BLUE, label="smooth", density=True)
    ax.hist(cross_var[abrupt], bins=20, alpha=0.65, color=RED,  label="abrupt", density=True)
    ax.set_title(r"OOD signal: $\mathrm{Var}_l(\mu_{n,l})$ summed over $Q$")
    ax.set_xlabel("Cross-layer variance of recovered latent means")
    ax.legend(fontsize=8)

    fig.suptitle("Correlated-Layer GPLVM (linear likelihood) — Synthetic Demo", fontsize=13)
    fig.tight_layout()
    plt.savefig("plots/synthetic_correlated_gplvm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/synthetic_correlated_gplvm.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    Z_true, Y, labels, W = generate_data()
    print(f"Data: N={N}, L={L}, Q={Q}, D={D}  |  smooth={N_SMOOTH}, abrupt={N_ABRUPT}")

    plot_data(Y, labels)

    Y = Y.to(device)
    model = SyntheticCorrelatedGPLVM(N, L, Q, W.to(device)).to(device)

    losses = train(model, Y)

    Z_mu, _ = get_latents(model)
    print(f"Learned prior lengthscale: {model.prior.log_ls.exp().item():.3f}  "
          f"(data generated with λ=10 for smooth, multi-step for abrupt)")

    evaluate_reconstruction(model, Y)
    cross_var = print_cross_layer_variance(model, labels)
    print_per_image_kl(model, labels)
    plot_reconstruction(model, Y, labels)
    plot_latent_trajectories(Z_true, Z_mu, labels)
    plot_results(Z_true, labels, Z_mu, cross_var, losses)
