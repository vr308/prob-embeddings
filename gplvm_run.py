import argparse
import torch
import torch.nn as nn
import numpy as np
from tqdm import trange
import gpytorch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from gpytorch.models import ApproximateGP
from gpytorch.means import ConstantMean, ZeroMean
from gpytorch.mlls import VariationalELBO
from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood


LATENT_DIM = 10
N_INDUCING = 500
STEPS = 8000
BATCH_SIZE = 256
LR = 0.01

class PointLatentVariable(nn.Module):

    def __init__(self, n, latent_dim):
        super().__init__()
        self.Z = nn.Parameter(torch.randn(n, latent_dim))

    @property
    def Z_mean(self):
        return self.Z

    def forward(self, batch_idx):
        return self.Z[batch_idx], torch.tensor(0.0, device=self.Z.device)


class BayesianLatentVariable(nn.Module):

    def __init__(self, n, latent_dim):
        super().__init__()
        self.mu = nn.Parameter(torch.randn(n, latent_dim))
        self.log_sigma = nn.Parameter(torch.zeros(n, latent_dim))

    @property
    def Z_mean(self):
        return self.mu

    def forward(self, batch_idx):
        mu = self.mu[batch_idx]
        sigma = self.log_sigma[batch_idx].exp()
        Z = mu + sigma * torch.randn_like(mu)
        kl = 0.5 * (mu.pow(2) + sigma.pow(2) - 2 * self.log_sigma[batch_idx] - 1).sum()
        return Z, kl


class GPLVM(ApproximateGP):

    def __init__(self, n: int, data_dim: int, latent_dim: int, n_inducing: int, latent_type: str = "point"):

        self.n = n
        self.batch_shape = torch.Size([data_dim])

        inducing_inputs = torch.randn(n_inducing, latent_dim)

        q_u = CholeskyVariationalDistribution(n_inducing, batch_shape=self.batch_shape)
        q_f = VariationalStrategy(self, inducing_inputs, q_u, learn_inducing_locations=True)

        super().__init__(q_f)

        self.mean_module = ZeroMean()
        self.covar_module = ScaleKernel(
            RBFKernel(ard_num_dims=latent_dim)
        )

        if latent_type == "bayesian":
            self.latent = BayesianLatentVariable(n, latent_dim)
        else:
            self.latent = PointLatentVariable(n, latent_dim)

    def forward(self, Z):
        mean = self.mean_module(Z)
        covar = self.covar_module(Z)
        return MultivariateNormal(mean, covar)

    def _get_batch_idx(self, batch_size):
        indices = np.random.choice(self.n, size=batch_size, replace=False)
        return np.sort(indices)


def train(model, likelihood, Y, steps=STEPS, batch_size=BATCH_SIZE, lr=LR):

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()},
    ], lr=lr)

    mll = VariationalELBO(likelihood, model, num_data=model.n)

    losses = []
    iterator = trange(steps)

    for i in iterator:
        batch_idx = model._get_batch_idx(batch_size)
        optimizer.zero_grad()

        Z_batch, kl_z = model.latent(batch_idx)
        Y_batch = Y[batch_idx]             # (batch, D)

        output = model(Z_batch)
        kl_weight = min(1.0, i / (steps * 0.5))
        loss = -mll(output, Y_batch.T).sum() + kl_z * (model.n / len(batch_idx)) * kl_weight

        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        iterator.set_description(f"Loss: {loss.item():.3f}")

    return losses


@torch.no_grad()
def get_probabilistic_embeddings(model, likelihood):

    model.eval()
    likelihood.eval()

    with gpytorch.settings.fast_pred_var():
        f_dist = model(model.latent.Z_mean)
        y_dist = likelihood(f_dist)

    mean = y_dist.mean.T       # (N, D)
    var = y_dist.variance.T    # (N, D)

    return mean, var


def plot_reconstruction_heatmaps(Y, mean, var, n_samples=100):
    gt = Y[:n_samples].cpu().numpy()
    mu = mean[:n_samples].cpu().numpy()
    std = var[:n_samples].sqrt().cpu().numpy()

    vmin = min(gt.min(), mu.min())
    vmax = max(gt.max(), mu.max())

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    im0 = axes[0].imshow(gt, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap="viridis")
    axes[0].set_title("Ground truth")
    axes[0].set_ylabel("Sample")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(mu, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap="viridis")
    axes[1].set_title("Reconstructed mean")
    axes[1].set_ylabel("Sample")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(std, aspect="auto", interpolation="nearest", cmap="magma")
    axes[2].set_title("Uncertainty (std)")
    axes[2].set_xlabel("Embedding dimension")
    axes[2].set_ylabel("Sample")
    fig.colorbar(im2, ax=axes[2])

    fig.tight_layout()
    plt.savefig("plots/reconstruction_heatmaps.png", dpi=150)
    plt.close()


def run_diagnostics(Y, mean, var, losses, model):
    gt = Y.cpu().numpy()
    mu = mean.cpu().numpy()
    Z = model.latent.Z_mean.detach().cpu().numpy()

    # R² per dimension and overall
    ss_res = ((gt - mu) ** 2).sum(axis=0)
    ss_tot = ((gt - gt.mean(axis=0)) ** 2).sum(axis=0)
    r2_per_dim = 1 - ss_res / (ss_tot + 1e-8)
    r2_overall = 1 - ss_res.sum() / ss_tot.sum()

    # Mean uncertainty relative to data std
    data_std = gt.std(axis=0)
    recon_std = var.sqrt().cpu().numpy()
    relative_uncertainty = recon_std.mean(axis=0) / (data_std + 1e-8)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Loss curve
    axes[0, 0].plot(losses)
    axes[0, 0].set_title(f"ELBO loss (final: {losses[-1]:.1f})")
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_ylabel("Loss")

    # R² histogram across dimensions
    axes[0, 1].hist(r2_per_dim, bins=40, edgecolor="k", linewidth=0.4)
    axes[0, 1].axvline(r2_overall, color="red", linestyle="--", label=f"Overall R²={r2_overall:.3f}")
    axes[0, 1].set_title("R² per embedding dimension")
    axes[0, 1].set_xlabel("R²")
    axes[0, 1].legend()

    # Relative uncertainty per dimension
    axes[1, 0].plot(relative_uncertainty, linewidth=0.7)
    axes[1, 0].axhline(1.0, color="red", linestyle="--", label="uncertainty = data std")
    axes[1, 0].set_title("Mean uncertainty / data std per dimension")
    axes[1, 0].set_xlabel("Embedding dimension")
    axes[1, 0].set_ylabel("Ratio")
    axes[1, 0].legend()

    # Latent space (first 2 dims of Z)
    axes[1, 1].scatter(Z[:, 0], Z[:, 1], s=4, alpha=0.5)
    axes[1, 1].set_title("Latent Z (dims 0 vs 1)")
    axes[1, 1].set_xlabel("Z₀")
    axes[1, 1].set_ylabel("Z₁")

    fig.suptitle("GPLVM diagnostics", fontsize=13)
    fig.tight_layout()
    plt.savefig("plots/gplvm_diagnostics.png", dpi=150)
    plt.close()

    print(f"Overall R²:        {r2_overall:.4f}")
    print(f"Mean R² per dim:   {r2_per_dim.mean():.4f}")
    print(f"Dims with R²>0.5:  {(r2_per_dim > 0.5).sum()} / {len(r2_per_dim)}")
    print(f"Mean rel. uncert:  {relative_uncertainty.mean():.3f}  (>1 = GP uncertain, <1 = GP confident)")


def plot_dimension_histograms(Y, mean, n_dims=16):
    D = Y.shape[1]
    selected = np.linspace(0, D - 1, n_dims, dtype=int)

    ncols = 4
    nrows = n_dims // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 2.5))

    for ax, d in zip(axes.flat, selected):
        gt_vals = Y[:, d].cpu().numpy()
        rec_vals = mean[:, d].cpu().numpy()
        ax.hist(gt_vals, bins=40, alpha=0.6, label="GT", density=True)
        ax.hist(rec_vals, bins=40, alpha=0.6, label="Recon", density=True)
        ax.set_title(f"dim {d}", fontsize=8)
        ax.tick_params(labelsize=6)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Embedding density: ground truth vs reconstruction", y=1.01)
    fig.tight_layout()
    plt.savefig("plots/embedding_histograms.png", dpi=150)
    plt.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-type", choices=["point", "bayesian"], default="point")
    args = parser.parse_args()

    payload = torch.load(
        "/ewsc/ewsc/repu/reference_embeddings_vit_dino_3000.pt",
        map_location="cpu"
    )
    Y = payload["final_embeddings"].float()   # (N, D)
    N, D = Y.shape
    print(f"Loaded embeddings: N={N}, D={D}")

    Y_mean = Y.mean(0)
    Y_std = Y.std(0).clamp(min=1e-6)
    Y_norm = (Y - Y_mean) / Y_std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    Y_norm = Y_norm.to(device)

    print(f"Latent type: {args.latent_type}")
    model = GPLVM(N, D, LATENT_DIM, N_INDUCING, latent_type='point').to(device)
    likelihood = GaussianLikelihood(batch_shape=torch.Size([D])).to(device)

    Z_init = PCA(n_components=LATENT_DIM).fit_transform(Y_norm.cpu().numpy())
    model.latent.Z.data.copy_(torch.tensor(Z_init, dtype=torch.float32, device=device))

    losses = train(model, likelihood, Y_norm)

    mean, var = get_probabilistic_embeddings(model, likelihood)
    print(f"Mean: {mean.shape}, Var: {var.shape}")

    torch.save({
        "Z": model.latent.Z_mean.detach().cpu(),
        "mean": mean.cpu(),
        "var": var.cpu(),
        "losses": losses,
        "Y_mean": Y_mean,
        "Y_std": Y_std,
    }, "prob_embeddings.pt")
    print("Saved prob_embeddings.pt")

    # ---- load saved embeddings ----
    ckpt  = torch.load("prob_embeddings.pt", map_location=device)
    Z     = ckpt["Z"]       # (N, LATENT_DIM)
    mean  = ckpt["mean"]    # (N, D)
    var   = ckpt["var"]     # (N, D)
    losses = ckpt["losses"]

    # ---- init model and restore Z ----
    model      = GPLVM(N, D, LATENT_DIM, N_INDUCING, latent_type="point").to(device)
    likelihood = GaussianLikelihood(batch_shape=torch.Size([D])).to(device)

    model.latent.Z.data.copy_(Z.to(device))

    model.eval()
    likelihood.eval()

    run_diagnostics(Y_norm, mean, var, losses, model)
    plot_reconstruction_heatmaps(Y_norm, mean, var, n_samples=100)
    plot_dimension_histograms(Y_norm, mean, n_dims=16)
