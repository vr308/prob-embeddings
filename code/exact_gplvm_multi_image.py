"""
Extension of exact_gplvm_single_image.py: instead of 1 image x 10 layers
(N=10 GP training points, one per layer), use N images x 1 layer at a time
(N GP training points, one per image), with an EXACT GP per layer (M=N, no
inducing-point sparsity).

Two latent modes:
  --use-encoder absent : free per-(image, layer) latents z (a "perfect"
                          encoder -- each image gets its own optimal latent).
  --use-encoder         : shared amortized MLP encoder (same architecture as
                          the full CorrelatedGPLVM), mapping Y -> (mu, log_sigma).

Comparing the two at fixed (N, Q) isolates the amortized encoder's
contribution to the full model's late-layer reconstruction collapse,
separate from Q (latent dim) and M (inducing-point sparsity).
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
from correlated_gplvm_run import LAYER_NAMES, CorrelatedPrior, AmortisedBayesianLatentVariable, HIDDEN_DIM
from load_data import load_raw, TRAIN_DATA_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-path", default="saved_models/correlated_prob_embeddings.pt")
    ap.add_argument("--train-data-path", default=TRAIN_DATA_PATH)
    ap.add_argument("--n-images", type=int, default=250)
    ap.add_argument("--latent-dim", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--use-encoder", action="store_true",
                    help="Use a shared amortized MLP encoder (like the full model) "
                         "instead of free per-image latents.")
    ap.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    ap.add_argument("--save-ckpt", default=None,
                    help="If set (and --use-encoder), save trained encoder/GP "
                         "state + mu_train/Y_train here for OOD analysis.")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    Y_mean, Y_std = ckpt["Y_mean"], ckpt["Y_std"]

    Y_raw, _ = load_raw(args.train_data_path, LAYER_NAMES)
    Y = (Y_raw - Y_mean) / Y_std                          # (N_total, L, D)

    N = args.n_images
    Y = Y[:N].to(device)                                  # (N, L, D)
    _, L, D = Y.shape
    Q = args.latent_dim
    mode = "amortized encoder" if args.use_encoder else "free per-image latents"
    print(f"N={N} images, L={L}, D={D}, Q={Q}, latent mode: {mode}")

    prior = CorrelatedPrior(L).to(device)
    K_prior     = prior.kernel_matrix()
    K_prior_inv = torch.cholesky_inverse(torch.linalg.cholesky(K_prior))

    if args.use_encoder:
        encoder = AmortisedBayesianLatentVariable(Q, D, hidden_dim=args.hidden_dim).to(device)
        z = None
    else:
        # Free per-(image, layer) latent positions -- a "perfect" encoder.
        z = nn.Parameter(torch.randn(N, L, Q, device=device) * 0.1)
        encoder = None

    # One exact GP (batch_shape=[D]) per layer, N training points (= images).
    covar_modules = nn.ModuleList([
        ScaleKernel(RBFKernel(ard_num_dims=Q, batch_shape=torch.Size([D])),
                    batch_shape=torch.Size([D])).to(device)
        for _ in range(L)
    ])
    mean_modules = [ZeroMean(batch_shape=torch.Size([D])).to(device) for _ in range(L)]
    likelihoods  = nn.ModuleList([
        GaussianLikelihood(batch_shape=torch.Size([D])).to(device) for _ in range(L)
    ])

    params = list(encoder.parameters()) if args.use_encoder else [z]
    for cm, lh in zip(covar_modules, likelihoods):
        params += list(cm.parameters()) + list(lh.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)

    Y_t = Y.permute(1, 2, 0)  # (L, D, N)

    for step in range(args.steps):
        opt.zero_grad()

        if args.use_encoder:
            Z, mu, log_sigma = encoder(Y)                          # (N, L, Q) each
            prior_term = prior.kl(mu, log_sigma)
        else:
            Z = z
            # prior: sum over images n of 0.5 * sum_q z[n,:,q]^T K_prior_inv z[n,:,q]
            prior_term = 0.5 * torch.einsum("nlq,lk,nkq->", z, K_prior_inv, z)

        total_nll = Y.new_zeros(())
        for l in range(L):
            zl = Z[:, l, :]                                   # (N, Q)
            K = covar_modules[l](zl)                          # lazy (D, N, N)
            mean = mean_modules[l](zl)                        # (D, N)
            obs_dist = likelihoods[l](MultivariateNormal(mean, K))
            total_nll = total_nll - obs_dist.log_prob(Y_t[l]).sum()

        # Scale by N so loss/nll/prior are comparable across different N.
        total_nll  = total_nll / N
        prior_term = prior_term / N
        loss = total_nll + prior_term
        loss.backward()
        opt.step()

        if step % 100 == 0 or step == args.steps - 1:
            print(f"  step {step:5d} | loss={loss.item():12.3f} | nll={total_nll.item():12.3f} | prior={prior_term.item():10.3f}")

    # Posterior mean reconstruction per layer, at the (mu or free-z) latents.
    r2_per_layer = []
    with torch.no_grad():
        if args.use_encoder:
            _, Z_final, _ = encoder(Y)                                   # mu, (N, L, Q)
        else:
            Z_final = z

        for l in range(L):
            zl = Z_final[:, l, :]
            K_mat = covar_modules[l](zl).to_dense()                     # (D, N, N)
            noise = likelihoods[l].noise.squeeze(-1)                    # (D,)
            K_noisy = K_mat + torch.diag_embed(noise.unsqueeze(-1).expand(D, N))
            y_t = Y_t[l]                                                 # (D, N)
            alpha = torch.linalg.solve(K_noisy, y_t.unsqueeze(-1))      # (D, N, 1)
            pred = (K_mat @ alpha).squeeze(-1).t()                       # (N, D)

            gt, rec = Y[:, l, :].cpu().numpy(), pred.cpu().numpy()
            ss_res = ((gt - rec) ** 2).sum()
            ss_tot = ((gt - gt.mean(axis=0)) ** 2).sum()
            r2_per_layer.append(1 - ss_res / ss_tot)

    print(f"\nN={N} images, Q={Q}, latent mode: {mode}, exact (M=N) GP per layer:")
    for l in range(L):
        print(f"  {LAYER_NAMES[l]:>4} | R2 = {r2_per_layer[l]:.4f}")
    print(f"  overall | R2 = {sum(r2_per_layer) / L:.4f}")

    if args.save_ckpt and args.use_encoder:
        torch.save({
            "encoder_state_dict": encoder.state_dict(),
            "covar_state_dicts": [cm.state_dict() for cm in covar_modules],
            "likelihood_state_dicts": [lh.state_dict() for lh in likelihoods],
            "mu_train": Z_final.cpu(),
            "Y_train": Y.cpu(),
            "Y_mean": Y_mean, "Y_std": Y_std,
            "Q": Q, "N": N, "L": L, "D": D, "hidden_dim": args.hidden_dim,
            "r2_per_layer": r2_per_layer,
        }, args.save_ckpt)
        print(f"\nSaved {args.save_ckpt}")


if __name__ == "__main__":
    main()
