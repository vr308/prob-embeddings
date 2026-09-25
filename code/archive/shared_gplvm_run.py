import argparse
import torch
import torch.nn as nn
import numpy as np
from tqdm import trange
import gpytorch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from gpytorch.models import ApproximateGP
from gpytorch.means import ZeroMean
from gpytorch.mlls import VariationalELBO
from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood


LATENT_DIM  = 10
N_INDUCING  = 100
STEPS       = 8000
BATCH_SIZE  = 64
LR          = 1e-3
LAYER_NAMES = [f"l{i}" for i in range(1, 11)]


# ---------------------------------------------------------------------------
# Latent variable modules (identical to gplvm_run.py)
# ---------------------------------------------------------------------------

class PointLatentVariable(nn.Module):

    def __init__(self, n, latent_dim):
        super().__init__()
        self.Z = nn.Parameter(torch.randn(n, latent_dim))

    @property
    def Z_mean(self):
        return self.Z

    def forward(self, batch_idx, Y_batch=None):
        return self.Z[batch_idx], torch.tensor(0.0, device=self.Z.device)


class BayesianLatentVariable(nn.Module):

    def __init__(self, n, latent_dim):
        super().__init__()
        self.mu = nn.Parameter(torch.randn(n, latent_dim))
        self.log_sigma = nn.Parameter(torch.zeros(n, latent_dim))

    @property
    def Z_mean(self):
        return self.mu

    def forward(self, batch_idx, Y_batch=None):
        mu = self.mu[batch_idx]
        sigma = self.log_sigma[batch_idx].exp()
        Z = mu + sigma * torch.randn_like(mu)
        kl = 0.5 * (mu.pow(2) + sigma.pow(2) - 2 * self.log_sigma[batch_idx] - 1).sum()
        return Z, kl


class AmortisedPointLatentVariable(nn.Module):
    """Encoder maps final_embeddings (D,) -> Z (latent_dim,)."""

    def __init__(self, latent_dim, data_dim, hidden_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(data_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, batch_idx, Y_batch):
        Z = self.encoder(Y_batch)
        return Z, torch.tensor(0.0, device=Z.device)


# ---------------------------------------------------------------------------
# LayerGP: one ApproximateGP per layer.
#   batch_shape=[data_dim] for q_u  -> D independent variational posteriors
#   kernel has NO batch_shape        -> one set of hypers per layer
#   inducing inputs are injected by the parent before each forward call
# ---------------------------------------------------------------------------

class LayerGP(ApproximateGP):

    def __init__(self, data_dim, latent_dim, n_inducing, inducing_init):
        batch_shape = torch.Size([data_dim])
        q_u = CholeskyVariationalDistribution(n_inducing, batch_shape=batch_shape)
        q_f = VariationalStrategy(self, inducing_init, q_u, learn_inducing_locations=False)
        super().__init__(q_f)

        self.mean_module  = ZeroMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=latent_dim))

    def forward(self, Z):
        mean  = self.mean_module(Z)
        covar = self.covar_module(Z)
        return MultivariateNormal(mean, covar)


# ---------------------------------------------------------------------------
# SharedGPLVM: parent module.
#   - L LayerGP instances, one per layer (10 sets of kernel hypers)
#   - one shared inducing_inputs nn.Parameter (M, Q)
#   - set_inducing_points() syncs the shared parameter into every LayerGP
#     before each forward pass so gradients flow back to the single parameter
# ---------------------------------------------------------------------------

class SharedGPLVM(gpytorch.Module):

    def __init__(self, n, data_dim, latent_dim, n_inducing, n_layers,
                 latent_type="point"):
        super().__init__()
        self.n        = n
        self.n_layers = n_layers
        self.data_dim = data_dim

        inducing_init = torch.randn(n_inducing, latent_dim)
        self.inducing_inputs = nn.Parameter(inducing_init)

        self.layer_gps = nn.ModuleList([
            LayerGP(data_dim, latent_dim, n_inducing, inducing_init)
            for _ in range(n_layers)
        ])

        if latent_type == "bayesian":
            self.latent = BayesianLatentVariable(n, latent_dim)
        elif latent_type == "amortised":
            self.latent = AmortisedPointLatentVariable(latent_dim, data_dim)
        else:
            self.latent = PointLatentVariable(n, latent_dim)

    def set_inducing_points(self):
        """Push the shared inducing_inputs parameter into every LayerGP."""
        for layer_gp in self.layer_gps:
            layer_gp.variational_strategy.inducing_points = self.inducing_inputs

    def _get_batch_idx(self, batch_size):
        indices = np.random.choice(self.n, size=batch_size, replace=False)
        return np.sort(indices)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, likelihoods, Y_layers, Y_final, steps=STEPS, batch_size=BATCH_SIZE, lr=LR):
    """
    Y_layers    : (N, L, D)  normalised layer embeddings
    Y_final     : (N, D)     normalised final embeddings (encoder input for amortised)
    likelihoods : list of L GaussianLikelihood objects, one per layer
    """
    model.train()
    for lh in likelihoods:
        lh.train()

    mlls = [
        VariationalELBO(likelihoods[i], model.layer_gps[i], num_data=model.n)
        for i in range(model.n_layers)
    ]

    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': [p for lh in likelihoods for p in lh.parameters()]},
    ], lr=lr)

    losses   = []
    iterator = trange(steps)

    for i in iterator:
        model.set_inducing_points()
        batch_idx = model._get_batch_idx(batch_size)
        optimizer.zero_grad()

        Y_batch       = Y_layers[batch_idx]    # (batch, L, D)
        Y_final_batch = Y_final[batch_idx]     # (batch, D)
        Z_batch, kl_z = model.latent(batch_idx, Y_final_batch)

        loss = torch.tensor(0.0, device=Z_batch.device)
        for l_idx, (layer_gp, mll) in enumerate(zip(model.layer_gps, mlls)):
            Y_target = Y_batch[:, l_idx, :].t()   # (D, batch)
            f_dist   = layer_gp(Z_batch)
            loss     = loss + (-mll(f_dist, Y_target)).sum()

        kl_weight = min(1.0, i / (steps * 0.5))
        loss = loss + kl_z * (model.n / len(batch_idx)) * kl_weight

        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        iterator.set_description(f"Loss: {loss.item():.3f}")

    return losses


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_probabilistic_embeddings(model, likelihoods, Y_final=None):
    """Returns mean and var of shape (N, L, D)."""
    model.eval()
    for lh in likelihoods:
        lh.eval()

    model.set_inducing_points()

    with gpytorch.settings.fast_pred_var():
        if isinstance(model.latent, AmortisedPointLatentVariable):
            Z_input = model.latent.encoder(Y_final)
        else:
            Z_input = model.latent.Z_mean

        means, vars_ = [], []
        for layer_gp, lh in zip(model.layer_gps, likelihoods):
            f_dist = layer_gp(Z_input)
            y_dist = lh(f_dist)
            means.append(y_dist.mean.t())      # (D, N) -> (N, D)
            vars_.append(y_dist.variance.t())

    mean = torch.stack(means, dim=1)   # (N, L, D)
    var  = torch.stack(vars_, dim=1)
    return mean, var


def compute_combined_uncertainty(mean, var):
    """
    mean, var : (N, L, D)
    Returns two (N,) tensors:
      var_of_means -- cross-layer disagreement (key uncertainty signal)
      mean_var     -- average GP predictive variance
    """
    var_of_means = mean.var(dim=1).mean(dim=1)   # Var across L, mean across D
    mean_var     = var.mean(dim=[1, 2])           # Mean across L and D
    return var_of_means, mean_var


# ---------------------------------------------------------------------------
# Diagnostics and plots
# ---------------------------------------------------------------------------

def run_diagnostics(Y_layers, mean, var, losses, Z):
    """Y_layers, mean, var : (N, L, D).  Z : numpy (N, Q)."""
    gt = Y_layers.cpu().numpy()   # (N, L, D)
    mu = mean.cpu().numpy()

    ss_res = ((gt - mu) ** 2).sum(axis=0)                    # (L, D)
    ss_tot = ((gt - gt.mean(axis=0)) ** 2).sum(axis=0)       # (L, D)
    r2_per_layer = (1 - ss_res / (ss_tot + 1e-8)).mean(axis=1)  # (L,)
    r2_overall   = 1 - ss_res.sum() / ss_tot.sum()

    var_of_means, mean_var = compute_combined_uncertainty(mean.cpu(), var.cpu())

    data_std = gt.std(axis=0)                              # (L, D)
    recon_std = var.sqrt().cpu().numpy()
    relative_uncertainty = recon_std.mean(axis=0) / (data_std + 1e-8)  # (L, D)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].plot(losses)
    axes[0, 0].set_title(f"ELBO loss (final: {losses[-1]:.1f})")
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_ylabel("Loss")

    axes[0, 1].bar(range(1, len(LAYER_NAMES) + 1), r2_per_layer)
    axes[0, 1].axhline(r2_overall, color="red", linestyle="--", label=f"Overall R²={r2_overall:.3f}")
    axes[0, 1].set_title("R² per layer")
    axes[0, 1].set_xlabel("Layer")
    axes[0, 1].set_ylabel("R²")
    axes[0, 1].legend()

    axes[0, 2].scatter(Z[:, 0], Z[:, 1], s=4, alpha=0.5)
    axes[0, 2].set_title("Latent Z (dims 0 vs 1)")
    axes[0, 2].set_xlabel("Z₀")
    axes[0, 2].set_ylabel("Z₁")

    axes[1, 0].plot(relative_uncertainty.mean(axis=0), linewidth=0.7)
    axes[1, 0].axhline(1.0, color="red", linestyle="--", label="uncertainty = data std")
    axes[1, 0].set_title("Mean rel. uncertainty per dim (avg over layers)")
    axes[1, 0].set_xlabel("Embedding dimension")
    axes[1, 0].legend()

    axes[1, 1].hist(var_of_means.numpy(), bins=40, edgecolor="k", linewidth=0.4)
    axes[1, 1].set_title("Cross-layer disagreement (var of GP means)")
    axes[1, 1].set_xlabel("Var of means across layers")

    axes[1, 2].scatter(var_of_means.numpy(), mean_var.numpy(), s=4, alpha=0.5)
    axes[1, 2].set_xlabel("Cross-layer disagreement")
    axes[1, 2].set_ylabel("Avg GP variance")
    axes[1, 2].set_title("Two uncertainty measures per sample")

    fig.suptitle("Shared GPLVM diagnostics", fontsize=13)
    fig.tight_layout()
    plt.savefig("plots/shared_gplvm_diagnostics.png", dpi=150)
    plt.close()

    print(f"Overall R²:        {r2_overall:.4f}")
    print(f"R² per layer:      {[f'{r:.3f}' for r in r2_per_layer]}")
    print(f"Mean rel. uncert:  {relative_uncertainty.mean():.3f}")


def check_top_uncertainty_samples(mean, var, n_top=200):
    """Compare both uncertainty measures for first n_top samples vs rest."""
    var_of_means, mean_var = compute_combined_uncertainty(mean.cpu(), var.cpu())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, unc, title in zip(
        axes,
        [var_of_means, mean_var],
        ["Cross-layer disagreement (var of means)", "Avg GP variance (mean var)"],
    ):
        top  = unc[:n_top].numpy()
        rest = unc[n_top:].numpy()
        ratio = top.mean() / (rest.mean() + 1e-8)

        print(f"\n--- Top-{n_top} check: {title} ---")
        print(f"Top-{n_top}  mean: {top.mean():.4f}  (median {np.median(top):.4f})")
        print(f"Rest        mean: {rest.mean():.4f}  (median {np.median(rest):.4f})")
        print(f"Ratio (top/rest): {ratio:.3f}  (>1 means top is more uncertain)")

        ax.hist(top,  bins=40, alpha=0.6, label=f"top {n_top}", density=True)
        ax.hist(rest, bins=40, alpha=0.6, label=f"rest {len(rest)}", density=True)
        ax.set_title(title)
        ax.set_xlabel("Uncertainty")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()
    plt.savefig("plots/shared_top_uncertainty_check.png", dpi=150)
    plt.close()
    print("\nSaved plots/shared_top_uncertainty_check.png")


def plot_reconstruction_heatmaps(Y_layers, mean, var, layer_idx=9, n_samples=100):
    """Show reconstruction quality for one layer (default: l10)."""
    gt  = Y_layers[:n_samples, layer_idx].cpu().numpy()
    mu  = mean[:n_samples, layer_idx].cpu().numpy()
    std = var[:n_samples, layer_idx].sqrt().cpu().numpy()

    vmin = min(gt.min(), mu.min())
    vmax = max(gt.max(), mu.max())

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    im0 = axes[0].imshow(gt,  aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap="viridis")
    axes[0].set_title(f"Ground truth (layer l{layer_idx + 1})")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(mu,  aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap="viridis")
    axes[1].set_title("Reconstructed mean")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(std, aspect="auto", interpolation="nearest", cmap="magma")
    axes[2].set_title("Uncertainty (std)")
    axes[2].set_xlabel("Embedding dimension")
    fig.colorbar(im2, ax=axes[2])

    fig.tight_layout()
    plt.savefig("plots/shared_reconstruction_heatmaps.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-type", choices=["point", "bayesian", "amortised"], default="point")
    parser.add_argument(
        "--data-path",
        default="/ewsc/ewsc/repu/reference_embeddings_vit_dino_3000.pt",
        help="Path to a reference embeddings .pt file.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; load checkpoint and run diagnostics only.",
    )
    parser.add_argument(
        "--ckpt-path",
        default=None,
        help="Checkpoint path. Defaults to shared_prob_embeddings_<latent-type>.pt.",
    )
    args = parser.parse_args()

    ckpt_path = args.ckpt_path or f"saved_models/shared_prob_embeddings_{args.latent_type}.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- load data ----
    payload    = torch.load(args.data_path, map_location="cpu")
    Y_layers   = torch.stack(
        [payload["layer_embeddings"][l] for l in LAYER_NAMES], dim=1
    ).float()                                              # (N, L, D)
    Y_final    = payload["final_embeddings"].float()       # (N, D)
    N, L, D    = Y_layers.shape
    print(f"Loaded: N={N}, L={L}, D={D}")

    # ---- normalise each layer independently; normalise final embeddings ----
    Y_mean_layers = Y_layers.mean(dim=0)                   # (L, D)
    Y_std_layers  = Y_layers.std(dim=0).clamp(min=1e-6)
    Y_layers_norm = (Y_layers - Y_mean_layers) / Y_std_layers

    Y_mean_final = Y_final.mean(dim=0)                     # (D,)
    Y_std_final  = Y_final.std(dim=0).clamp(min=1e-6)
    Y_final_norm = (Y_final - Y_mean_final) / Y_std_final

    if args.eval_only:
        ckpt        = torch.load(ckpt_path, map_location="cpu")
        mean        = ckpt["mean"]
        var         = ckpt["var"]
        losses      = ckpt["losses"]
        latent_type = ckpt.get("latent_type", "point")

        model       = SharedGPLVM(N, D, LATENT_DIM, N_INDUCING, L, latent_type=latent_type).to(device)
        likelihoods = [GaussianLikelihood(batch_shape=torch.Size([D])).to(device) for _ in range(L)]

        model.load_state_dict(ckpt["model_state_dict"])
        for i, lh in enumerate(likelihoods):
            lh.load_state_dict(ckpt["likelihood_state_dicts"][i])

        if latent_type == "amortised":
            Z_diag = model.latent.encoder(Y_final_norm.to(device)).detach().cpu().numpy()
        else:
            Z_diag = model.latent.Z_mean.detach().cpu().numpy()

        run_diagnostics(Y_layers_norm, mean, var, losses, Z_diag)
        plot_reconstruction_heatmaps(Y_layers_norm, mean, var)
        check_top_uncertainty_samples(mean, var, n_top=200)

    else:
        Y_layers_norm_dev = Y_layers_norm.to(device)
        Y_final_norm_dev  = Y_final_norm.to(device)

        model       = SharedGPLVM(N, D, LATENT_DIM, N_INDUCING, L, latent_type=args.latent_type).to(device)
        likelihoods = [GaussianLikelihood(batch_shape=torch.Size([D])).to(device) for _ in range(L)]

        if args.latent_type != "amortised":
            Y_mean_for_pca = Y_layers_norm.mean(dim=1)    # (N, D) mean across layers
            Z_init = PCA(n_components=LATENT_DIM).fit_transform(Y_mean_for_pca.numpy())
            model.latent.Z.data.copy_(torch.tensor(Z_init, dtype=torch.float32, device=device))

        losses = train(model, likelihoods, Y_layers_norm_dev, Y_final_norm_dev)
        mean, var = get_probabilistic_embeddings(model, likelihoods, Y_final_norm_dev)
        print(f"Mean: {mean.shape}, Var: {var.shape}")

        if args.latent_type == "amortised":
            Z_diag = model.latent.encoder(Y_final_norm_dev).detach().cpu().numpy()
        else:
            Z_diag = model.latent.Z_mean.detach().cpu().numpy()

        torch.save({
            "mean":                   mean.cpu(),
            "var":                    var.cpu(),
            "losses":                 losses,
            "Y_mean_layers":          Y_mean_layers,
            "Y_std_layers":           Y_std_layers,
            "Y_mean_final":           Y_mean_final,
            "Y_std_final":            Y_std_final,
            "latent_type":            args.latent_type,
            "model_state_dict":       model.state_dict(),
            "likelihood_state_dicts": [lh.state_dict() for lh in likelihoods],
            "Z":                      Z_diag,
        }, ckpt_path)
        print(f"Saved {ckpt_path}")

        run_diagnostics(Y_layers_norm, mean, var, losses, Z_diag)
        plot_reconstruction_heatmaps(Y_layers_norm, mean, var)
        check_top_uncertainty_samples(mean, var, n_top=200)
