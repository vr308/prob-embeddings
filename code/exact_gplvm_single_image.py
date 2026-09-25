"""
Isolating sanity check for the late-layer reconstruction collapse seen in
check_reconstruction.py (train R^2: 0.66 -> 0.225 from l1 -> l10, test R^2
goes negative for l9/l10).

Here we strip away everything that could be a *capacity/sharing* bottleneck
(M=200 shared inducing points, Q=10 latent serving N=1000 images) and ask the
simplest possible question: for a SINGLE image, with N=10 "data points" (one
per layer) and an EXACT GP (no inducing points at all), can a GPLVM-style
model reconstruct that image's (L=10, D=384) embedding trajectory?

  - PASS (R^2 ~ 1): the decoder architecture is fine in principle -- the
    full model's late-layer collapse is a capacity/sharing problem.
  - FAIL (R^2 << 1): something more fundamental (prior, kernel, optimisation)
    is broken even in this trivially-overfittable regime.
"""
import argparse

import torch
import torch.nn as nn
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.means import ZeroMean
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood
import sys
sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import LAYER_NAMES, CorrelatedPrior
from load_data import load_raw, TRAIN_DATA_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-path", default="saved_models/correlated_prob_embeddings.pt")
    ap.add_argument("--train-data-path", default=TRAIN_DATA_PATH)
    ap.add_argument("--image-idx", type=int, default=0)
    ap.add_argument("--latent-dim", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()

    torch.manual_seed(0)

    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]

    Y_raw, _ = load_raw(args.train_data_path, LAYER_NAMES)
    Y = (Y_raw - Y_mean) / Y_std                          # (N, L, D)

    y = Y[args.image_idx]                                 # (L, D)
    L, D = y.shape
    Q = args.latent_dim
    print(f"Single image idx={args.image_idx}: L={L}, D={D}, Q={Q}")

    # Same correlated prior as the full model (SE kernel over layer index,
    # fixed lengthscale=2): p(z_{:,q}) = N(0, K_prior) for each latent dim q.
    prior = CorrelatedPrior(L)
    K_prior     = prior.kernel_matrix()
    K_prior_inv = torch.cholesky_inverse(torch.linalg.cholesky(K_prior))

    # Free per-layer latent positions (this IS the "encoder" for N=1).
    z = nn.Parameter(torch.randn(L, Q) * 0.1)

    # D independent exact GPs (batch_shape=[D]) mapping z (L,Q) -> y (L,D).
    covar_module = ScaleKernel(
        RBFKernel(ard_num_dims=Q, batch_shape=torch.Size([D])),
        batch_shape=torch.Size([D]),
    )
    mean_module = ZeroMean(batch_shape=torch.Size([D]))
    likelihood  = GaussianLikelihood(batch_shape=torch.Size([D]))

    params = list(covar_module.parameters()) + list(likelihood.parameters()) + [z]
    opt = torch.optim.Adam(params, lr=args.lr)

    y_t = y.t()  # (D, L)
    for step in range(args.steps):
        opt.zero_grad()
        K = covar_module(z)                                # lazy (D, L, L)
        mean = mean_module(z)                              # (D, L)
        obs_dist = likelihood(MultivariateNormal(mean, K))  # adds noise
        nll = -obs_dist.log_prob(y_t).sum()

        prior_term = 0.5 * torch.einsum("lq,lk,kq->", z, K_prior_inv, z)
        loss = nll + prior_term
        loss.backward()
        opt.step()

        if step % 200 == 0 or step == args.steps - 1:
            print(f"  step {step:5d} | loss={loss.item():10.3f} | nll={nll.item():10.3f} | "
                  f"prior={prior_term.item():8.3f} | noise={likelihood.noise.mean().item():.2e}")

    # Posterior mean at the training z's (with optimised noise/kernel).
    with torch.no_grad():
        K_mat = covar_module(z).to_dense()                          # (D, L, L)
        noise = likelihood.noise.squeeze(-1)                        # (D,)
        K_noisy = K_mat + torch.diag_embed(noise.unsqueeze(-1).expand(D, L))
        alpha = torch.linalg.solve(K_noisy, y_t.unsqueeze(-1))       # (D, L, 1)
        pred_mean = (K_mat @ alpha).squeeze(-1).t()                  # (L, D)

    gt, rec = y.numpy(), pred_mean.numpy()
    ss_res = ((gt - rec) ** 2).sum(axis=1)
    ss_tot = ((gt - gt.mean(axis=0)) ** 2).sum(axis=1) + 1e-8
    r2_per_layer = 1 - ss_res / ss_tot
    r2_overall = 1 - ((gt - rec) ** 2).sum() / (((gt - gt.mean(axis=0)) ** 2).sum())

    print(f"\nOverall R^2 (single image, N=10 exact GP): {r2_overall:.4f}")
    for l in range(L):
        print(f"  {LAYER_NAMES[l]:>4} | R2 = {r2_per_layer[l]:.4f}")


if __name__ == "__main__":
    main()
