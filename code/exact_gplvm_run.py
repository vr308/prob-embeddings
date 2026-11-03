"""
Exact-GP Correlated-Layer GPLVM (decoder-kernel ablation)
=========================================================
Same model as correlated_gplvm_run.py (cross-layer attention encoder, fixed SE
prior over layers, eq. 6 score) but each layer's decoder is an EXACT GP
marginal likelihood instead of a sparse variational GP:

    log p(Y_l | Z_l) = log N(Y_l ; 0, k_l(Z_l, Z_l) + sigma_l^2 I)

with Y_l (N, D) sharing one kernel and one noise variance across its D output
dims. With N=1000 reference images this is ten 1000x1000 Choleskys per step,
so no inducing points / q(U) are needed. Training is full-batch.

--decoder-kernel rbf     k(z, z') = s * exp(-0.5 sum_q (z_q - z'_q)^2 / ls_q^2)
--decoder-kernel linear  k(z, z') = s * z^T z'      (Bayesian linear decoder)

Objective weighting matches correlated_gplvm_run.py: there gpytorch averages
the reconstruction over the mini-batch while the latent KL is summed over the
batch, so the effective per-image KL weight is beta * batch_size. Here we use
    loss = -sum_l log p(Y_l|Z_l) / N  +  kl_weight * KL(q(Z) || p(Z)) / N
with kl_weight ramped 0 -> --kl-weight over the first half of training
(default 64 * beta to reproduce the original runs).
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from correlated_gplvm_run import CrossLayerAttentionEncoder, CorrelatedPrior
from load_data import (load_train, load_test, get_layer_names, get_arch_manifest,
                       ARCH_TARGET_DIM)

CKPT_DIR = "/local_home/vrameshl/prob-emb-checkpoints"


def _inv_softplus(x):
    return math.log(math.expm1(x))


class ExactLayerGP(nn.Module):
    """Exact GP decoder for one layer; kernel and noise shared over D outputs.

    Parameterisation mirrors correlated_gplvm_run.LayerGP's constraints:
    outputscale >= 0.1, noise in [1e-4, 0.3].
    """
    def __init__(self, latent_dim, kernel="rbf"):
        super().__init__()
        self.kernel = kernel
        self.raw_outputscale = nn.Parameter(torch.tensor(0.0))   # -> 0.1 + softplus
        self.raw_noise       = nn.Parameter(torch.tensor(0.0))   # -> sigmoid interval
        if kernel == "rbf":
            self.raw_lengthscale = nn.Parameter(torch.zeros(latent_dim))

    @property
    def outputscale(self):
        return 0.1 + F.softplus(self.raw_outputscale)

    @property
    def noise(self):
        return 1e-4 + (0.3 - 1e-4) * torch.sigmoid(self.raw_noise)

    @property
    def lengthscale(self):
        return F.softplus(self.raw_lengthscale) if self.kernel == "rbf" else None

    def kernel_matrix(self, Z1, Z2):
        if self.kernel == "linear":
            return self.outputscale * (Z1 @ Z2.T)
        A = Z1 / self.lengthscale
        B = Z2 / self.lengthscale
        sq = (A.pow(2).sum(-1)[:, None] + B.pow(2).sum(-1)[None, :] - 2 * A @ B.T).clamp_min(0)
        return self.outputscale * torch.exp(-0.5 * sq)

    def _chol(self, Z):
        N = Z.shape[0]
        K = self.kernel_matrix(Z, Z) + (self.noise + 1e-6) * torch.eye(N, dtype=Z.dtype, device=Z.device)
        return torch.linalg.cholesky(K)

    def log_marginal(self, Z, Y):
        """Z: (N, Q), Y: (N, D) -> scalar log N(Y; 0, K + noise I), summed over D."""
        Z, Y = Z.double(), Y.double()
        N, D = Y.shape
        Lc = self._chol(Z)
        alpha = torch.cholesky_solve(Y, Lc)                     # (N, D)
        quad = (Y * alpha).sum()
        logdet = 2.0 * Lc.diagonal().log().sum()
        return -0.5 * (quad + D * logdet + N * D * math.log(2 * math.pi))

    @torch.no_grad()
    def predict(self, Z_train, Y_train, Z_star):
        """Posterior mean of f at Z_star given training (Z_train, Y_train)."""
        Zt, Yt, Zs = Z_train.double(), Y_train.double(), Z_star.double()
        Lc = self._chol(Zt)
        alpha = torch.cholesky_solve(Yt, Lc)
        return (self.kernel_matrix(Zs, Zt) @ alpha).float()


class ExactCorrelatedGPLVM(nn.Module):
    """Exposes .encoder and .prior like CorrelatedGPLVM, so the eq. 6 scorer
    (export_kl_scores.kl_per_image) works on it unchanged."""
    def __init__(self, data_dim, latent_dim, n_layers, hidden_dim=256, n_heads=4,
                 n_attn_layers=2, log_sigma_min=math.log(0.3), decoder_kernel="rbf"):
        super().__init__()
        self.n_layers = n_layers
        self.encoder = CrossLayerAttentionEncoder(
            latent_dim, data_dim, n_layers, hidden_dim, n_heads, n_attn_layers,
            log_sigma_min=log_sigma_min)
        self.prior = CorrelatedPrior(n_layers)
        self.layer_gps = nn.ModuleList(
            [ExactLayerGP(latent_dim, decoder_kernel) for _ in range(n_layers)])


@torch.no_grad()
def r2_per_layer(model, Y_train, Y_eval):
    """R^2 of GP posterior mean at encoder means; GP conditioned on train."""
    model.eval()
    _, mu_tr, _ = model.encoder(Y_train)
    _, mu_ev, _ = model.encoder(Y_eval)
    r2 = []
    for l, gp in enumerate(model.layer_gps):
        pred = gp.predict(mu_tr[:, l], Y_train[:, l], mu_ev[:, l])
        y = Y_eval[:, l]
        ss_res = ((y - pred) ** 2).sum()
        ss_tot = ((y - y.mean(0)) ** 2).sum()
        r2.append(1 - (ss_res / ss_tot).item())
    model.train()
    return np.array(r2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=["vit_dino", "resnet_simclr", "resnet_dino"])
    p.add_argument("--decoder-kernel", choices=["rbf", "linear"], default="rbf")
    p.add_argument("--latent-dim", type=int, default=10)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-attn-layers", type=int, default=2)
    p.add_argument("--sigma-min", type=float, default=0.3)
    p.add_argument("--beta", type=float, default=1.0,
                   help="Same meaning as in correlated_gplvm_run.py (ViT runs used 4, SimCLR 1).")
    p.add_argument("--orig-batch-size", type=int, default=64,
                   help="Batch size of the sparse runs; effective KL weight = beta * this.")
    p.add_argument("--kl-weight", type=float, default=None,
                   help="Override the per-image KL weight (default beta * orig_batch_size).")
    p.add_argument("--steps", type=int, default=16000,
                   help="Full-batch Adam steps (sparse runs: 1000 epochs x 16 steps).")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-path", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kl_target = args.kl_weight if args.kl_weight is not None else args.beta * args.orig_batch_size
    ckpt_path = args.ckpt_path or os.path.join(
        CKPT_DIR, f"exact_{args.arch}_{args.decoder_kernel}.pt")
    if os.path.exists(ckpt_path):
        raise FileExistsError(f"{ckpt_path} exists; refusing to overwrite")

    manifest = get_arch_manifest(args.arch)
    layer_names = get_layer_names(manifest["train"])
    Y, Y_mean, Y_std, Y_norm, proj_Vs = load_train(
        manifest["train"], layer_names, target_dim=ARCH_TARGET_DIM[args.arch])
    _, Y_test_norm, _ = load_test(manifest["test"], layer_names, Y_mean, Y_std, proj_Vs=proj_Vs)
    N, L, D = Y_norm.shape
    print(f"Arch: {args.arch} | layers={layer_names} | N={N} L={L} D={D}")
    print(f"Decoder: exact GP, kernel={args.decoder_kernel} | Q={args.latent_dim} "
          f"| kl_weight -> {kl_target} | steps={args.steps}")

    Y_norm = Y_norm.to(device)
    Y_test_norm = Y_test_norm.to(device)
    model = ExactCorrelatedGPLVM(
        D, args.latent_dim, L, args.hidden_dim, args.n_heads, args.n_attn_layers,
        log_sigma_min=math.log(args.sigma_min), decoder_kernel=args.decoder_kernel,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    log = []
    for step in range(args.steps):
        kl_w = min(kl_target, kl_target * step / (args.steps * 0.5))
        Z, mu, log_sigma = model.encoder(Y_norm)
        recon = -sum(gp.log_marginal(Z[:, l], Y_norm[:, l])
                     for l, gp in enumerate(model.layer_gps)) / N
        kl = model.prior.kl(mu, log_sigma) / N
        loss = recon.float() + kl_w * kl
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            r2_tr = r2_per_layer(model, Y_norm, Y_norm)
            r2_te = r2_per_layer(model, Y_norm, Y_test_norm)
            noise = [gp.noise.item() for gp in model.layer_gps]
            osc = [gp.outputscale.item() for gp in model.layer_gps]
            row = dict(step=step + 1, loss=loss.item(), recon=recon.item(), kl=kl.item(),
                       kl_w=kl_w, r2_train=r2_tr.mean(), r2_test=r2_te.mean(),
                       mu_std=mu.std().item(), sigma=log_sigma.exp().mean().item())
            log.append(row)
            print(f"step {step+1:6d} | loss={loss.item():9.2f} recon={recon.item():9.2f} "
                  f"kl={kl.item():7.2f} kl_w={kl_w:6.1f} | R2 train={r2_tr.mean():.3f} "
                  f"test={r2_te.mean():.3f} | mu_std={row['mu_std']:.3f} "
                  f"sigma={row['sigma']:.3f}", flush=True)
            print(f"    R2_train/layer={np.round(r2_tr, 3).tolist()}")
            print(f"    noise={np.round(noise, 3).tolist()} outputscale={np.round(osc, 3).tolist()}",
                  flush=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "Y_mean": Y_mean, "Y_std": Y_std, "proj_Vs": proj_Vs,
        "layer_names": layer_names, "arch": args.arch, "log": log,
        "hparams": {
            "model": "exact", "decoder_kernel": args.decoder_kernel,
            "latent_dim": args.latent_dim, "hidden_dim": args.hidden_dim,
            "n_heads": args.n_heads, "n_attn_layers": args.n_attn_layers,
            "sigma_min": args.sigma_min, "beta": args.beta, "kl_weight": kl_target,
            "steps": args.steps, "lr": args.lr, "seed": args.seed,
            "encoder_type": "attention",
        },
    }, ckpt_path)
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
