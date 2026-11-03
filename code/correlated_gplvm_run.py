"""
Correlated-Layer GPLVM
======================
Each embedding sequence n is assigned a trajectory Z_n in R^{L x Q}, one latent
position z_{nl} in R^Q per transformer layer.

Prior:   p(Z) = prod_{n,q} N(z_{n:q}; 0, K_layers)
         where K_layers is an L x L SE kernel with learnable lengthscale.
         Factorises over n and q but NOT over l — the trajectory KL is an
         L-dimensional Gaussian KL, computed jointly.

Encoder: CrossLayerAttentionEncoder (default) — processes all L layer embeddings
         of one image jointly via self-attention so that each z_{nl} is informed
         by y_{n1..nL}, not just y_{nl}.  Fallback: AmortisedBayesianLatentVariable
         (MLP applied independently per layer, --encoder mlp).

GP:      L separate GPs, each with its own kernel hyperparameters theta_l and
         inducing outputs U_l in R^{D x M}.
         Shared inducing locations Z^u in R^{M x Q}.
"""
import argparse
import math
import torch
from load_data import (load_train, load_test, get_layer_names, get_arch_manifest,
                       ARCH_TARGET_DIM, TRAIN_DATA_PATH, TEST_DATA_PATH)
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import gpytorch
import matplotlib.pyplot as plt
from gpytorch.models import ApproximateGP
from gpytorch.means import ZeroMean
from gpytorch.mlls import VariationalELBO
from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
from gpytorch.kernels import ScaleKernel, RBFKernel, LinearKernel
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood


LATENT_DIM  = 10
N_INDUCING  = 200
EPOCHS      = 20
BATCH_SIZE  = 64
LR          = 1e-3
HIDDEN_DIM  = 256
LOG_EVERY   = 10    # print hypers every N epochs
LAYER_NAMES = [f"l{i}" for i in range(1, 11)]


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

class AmortisedBayesianLatentVariable(nn.Module):
    """
    MLP encoder: R^D -> R^{2Q}, applied independently to every (n, l) pair.
    Kept as a baseline (--encoder mlp).
    """
    def __init__(self, latent_dim, data_dim, hidden_dim=HIDDEN_DIM, log_sigma_min=-1.2):
        super().__init__()
        self.latent_dim    = latent_dim
        self.log_sigma_min = log_sigma_min
        self.encoder = nn.Sequential(
            nn.Linear(data_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        with torch.no_grad():
            self.encoder[-1].bias[latent_dim:] = -1.0

    def forward(self, Y_batch):
        """Y_batch : (B, L, D)  ->  Z, mu, log_sigma : (B, L, Q)"""
        B, L, D = Y_batch.shape
        out = self.encoder(Y_batch.reshape(B * L, D))
        out = out.reshape(B, L, 2 * self.latent_dim)
        mu        = out[..., :self.latent_dim]
        log_sigma = out[..., self.latent_dim:].clamp(min=self.log_sigma_min)
        Z = mu + log_sigma.exp() * torch.randn_like(mu)
        return Z, mu, log_sigma


class CrossLayerAttentionEncoder(nn.Module):
    """
    Cross-layer attention encoder: processes all L layer embeddings of one
    image jointly so that each z_{nl} is informed by y_{n1..nL}.

    Architecture:
      1. Per-layer linear projection  D -> hidden_dim
      2. Learnable positional encoding over L layer positions
      3. n_attn_layers x multi-head self-attention  (batch_first, no dropout)
      4. Per-position linear projection  hidden_dim -> 2Q

    The L=10 sequence is tiny so attention is cheap even for large batches.
    """
    def __init__(self, latent_dim, data_dim, n_layers,
                 hidden_dim=HIDDEN_DIM, n_heads=4, n_attn_layers=2, log_sigma_min=-1.2):
        super().__init__()
        self.latent_dim    = latent_dim
        self.log_sigma_min = log_sigma_min

        self.input_proj  = nn.Linear(data_dim, hidden_dim)
        self.pos_embed   = nn.Parameter(torch.randn(1, n_layers, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer  = nn.TransformerEncoder(encoder_layer, num_layers=n_attn_layers)
        self.output_proj  = nn.Linear(hidden_dim, 2 * latent_dim)

        # Init sigma ~ exp(-1) ~ 0.37 — closer to prior than the old -3.0
        with torch.no_grad():
            self.output_proj.bias[latent_dim:] = -1.0

    def forward(self, Y_batch):
        """Y_batch : (B, L, D)  ->  Z, mu, log_sigma : (B, L, Q)"""
        H         = self.input_proj(Y_batch) + self.pos_embed   # (B, L, H)
        H         = self.transformer(H)                          # (B, L, H)
        out       = self.output_proj(H)                          # (B, L, 2Q)
        mu        = out[..., :self.latent_dim]
        log_sigma = out[..., self.latent_dim:].clamp(min=self.log_sigma_min)
        Z = mu + log_sigma.exp() * torch.randn_like(mu)
        return Z, mu, log_sigma


# ---------------------------------------------------------------------------
# Correlated prior with learnable SE kernel over layer indices
# ---------------------------------------------------------------------------

class CorrelatedPrior(nn.Module):
    """
    p(z_{n:q}) = N(0, K_layers)  for each (n, q).
    K_layers is an L x L squared-exponential kernel evaluated at [1, ..., L],
    with a FIXED lengthscale.

    Not learned: the KL's log|K| term gives a learnable lengthscale an
    unconditional incentive to grow toward the K -> ones(L,L) limit (this
    benefit and the trace/quad penalties that should counter it all
    saturate to finite values once jitter is added, so the "degenerate
    prior" direction is never infinitely costly). That collapses every
    trajectory toward constant-across-layers, regardless of the data.
    """
    def __init__(self, n_layers):
        super().__init__()
        self.n_layers = n_layers
        # Lengthscale = 2 (smooth across adjacent layers), fixed.
        self.register_buffer("log_lengthscale", torch.tensor(np.log(2.0)))
        layer_idx = torch.arange(1, n_layers + 1, dtype=torch.float32)
        self.register_buffer("layer_idx", layer_idx)

    def kernel_matrix(self):
        """Return K_layers: (L, L), on same device as parameters."""
        ls = self.log_lengthscale.exp()
        diff2 = (self.layer_idx[:, None] - self.layer_idx[None, :]) ** 2  # (L, L)
        K = torch.exp(-0.5 * diff2 / ls ** 2)
        # Jitter large enough to keep K well-conditioned for short
        # lengthscales (1e-5 left diag(K^-1) in the thousands for L=10).
        K = K + 1e-2 * torch.eye(self.n_layers, device=K.device)
        return K

    def kl(self, mu, log_sigma):
        """
        KL[ N(mu, diag(sigma^2)) || N(0, K_layers) ]
        summed over the batch (n in B) and all latent dimensions q.

        mu, log_sigma : (B, L, Q)
        Returns a scalar; caller scales by N/B for the full-dataset KL.

        Closed-form KL between diagonal Gaussian q and correlated Gaussian p:
          KL = 0.5 * [ tr(K^{-1} diag(sigma^2))
                      + mu^T K^{-1} mu
                      - L
                      + log|K|
                      - sum_l log sigma^2_l ]
        summed over (n, q).
        """
        K       = self.kernel_matrix()                  # (L, L)
        L_chol  = torch.linalg.cholesky(K)              # (L, L)
        K_inv   = torch.cholesky_inverse(L_chol)        # (L, L)
        log_det = 2.0 * L_chol.diagonal().log().sum()   # log|K|

        B, L, Q = mu.shape
        sigma2  = (2.0 * log_sigma).exp()               # (B, L, Q)

        # Trace term: diag(K^{-1}) · sigma^2, summed over (n, l, q)
        diag_K_inv  = K_inv.diagonal()                  # (L,)
        trace_term  = (diag_K_inv[None, :, None] * sigma2).sum()

        # Quadratic term: sum_{n,q} mu_{n:q}^T K^{-1} mu_{n:q}
        mu_perm    = mu.permute(0, 2, 1)                # (B, Q, L)
        quad_term  = (mu_perm @ K_inv * mu_perm).sum()

        # Constant: B * Q * (-L + log|K|)  — scaled by N/B in training loop
        const_term = B * Q * (-float(L) + log_det)

        # Entropy: -sum_{n,l,q} log sigma^2_{nlq}  =  -2 * log_sigma.sum()
        entropy_term = -2.0 * log_sigma.sum()

        return 0.5 * (trace_term + quad_term + const_term + entropy_term)

    def kl_per_image(self, mu, log_sigma):
        """
        Per-image KL[ N(mu_n, diag(sigma^2_n)) || N(0, K_layers) ], summed
        over q but NOT over the batch — same formula as `kl`, returned as
        a (B,) tensor instead of a scalar.

        mu, log_sigma : (B, L, Q)
        Returns: (B,)
        """
        K       = self.kernel_matrix()                  # (L, L)
        L_chol  = torch.linalg.cholesky(K)              # (L, L)
        K_inv   = torch.cholesky_inverse(L_chol)        # (L, L)
        log_det = 2.0 * L_chol.diagonal().log().sum()   # log|K|

        B, L, Q = mu.shape
        sigma2  = (2.0 * log_sigma).exp()               # (B, L, Q)

        diag_K_inv = K_inv.diagonal()                    # (L,)
        trace_term = (diag_K_inv[None, :, None] * sigma2).sum(dim=(1, 2))   # (B,)

        mu_perm   = mu.permute(0, 2, 1)                  # (B, Q, L)
        quad_term = (mu_perm @ K_inv * mu_perm).sum(dim=(1, 2))             # (B,)

        const_term   = Q * (-float(L) + log_det)
        entropy_term = -2.0 * log_sigma.sum(dim=(1, 2))                     # (B,)

        return 0.5 * (trace_term + quad_term + const_term + entropy_term)


# ---------------------------------------------------------------------------
# LayerGP: one sparse GP per transformer layer
# ---------------------------------------------------------------------------

class LayerGP(ApproximateGP):
    """
    Sparse GP for a single layer.
      batch_shape = [D]  -> D independent output dimensions
      kernel hyperparameters theta_l are layer-specific (not shared)
    """
    def __init__(self, data_dim, latent_dim, n_inducing, inducing_init,
                 kernel="rbf"):
        batch_shape = torch.Size([data_dim])
        q_u = CholeskyVariationalDistribution(n_inducing, batch_shape=batch_shape)
        q_f = VariationalStrategy(self, inducing_init, q_u,
                                  learn_inducing_locations=True)
        super().__init__(q_f)
        self.mean_module  = ZeroMean()
        # Constrain outputscale ≥ 0.1 to prevent the degenerate collapse where
        # the GP explains all variance through noise and sets signal → 0.
        # kernel="linear" is the ablation k(z, z') = s * z^T z' (Bayesian
        # linear decoder). Its base variance is fixed to 1 so the outputscale
        # is the only amplitude parameter, as with the RBF kernel.
        if kernel == "linear":
            base = LinearKernel()
            base.variance = 1.0
            base.raw_variance.requires_grad_(False)
        else:
            base = RBFKernel(ard_num_dims=latent_dim)
        self.covar_module = ScaleKernel(
            base,
            outputscale_constraint=gpytorch.constraints.GreaterThan(0.1),
        )

    def forward(self, Z):
        return MultivariateNormal(self.mean_module(Z), self.covar_module(Z))


# ---------------------------------------------------------------------------
# CorrelatedGPLVM: parent module
# ---------------------------------------------------------------------------

class CorrelatedGPLVM(gpytorch.Module):
    """
    Correlated-Layer GPLVM.
      - L separate LayerGPs, each with own kernel hyperparameters and inducing points
      - CrossLayerAttentionEncoder (default) or MLP encoder (encoder_type='mlp')
      - Correlated prior over trajectories with SE kernel K_layers (fixed lengthscale)
    """
    def __init__(self, n, data_dim, latent_dim, n_inducing, n_layers,
                 hidden_dim=HIDDEN_DIM, encoder_type="attention",
                 n_heads=4, n_attn_layers=2, log_sigma_min=-1.2,
                 decoder_kernel="rbf"):
        super().__init__()
        self.n        = n
        self.n_layers = n_layers
        self.data_dim = data_dim

        self.layer_gps = nn.ModuleList([
            LayerGP(data_dim, latent_dim, n_inducing, torch.randn(n_inducing, latent_dim),
                    kernel=decoder_kernel)
            for _ in range(n_layers)
        ])

        if encoder_type == "attention":
            self.encoder = CrossLayerAttentionEncoder(
                latent_dim, data_dim, n_layers, hidden_dim, n_heads, n_attn_layers,
                log_sigma_min=log_sigma_min)
        else:
            self.encoder = AmortisedBayesianLatentVariable(
                latent_dim, data_dim, hidden_dim, log_sigma_min=log_sigma_min)

        self.prior = CorrelatedPrior(n_layers)

    def _get_batch_idx(self, batch_size):
        return np.sort(np.random.choice(self.n, size=batch_size, replace=False))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@torch.no_grad()
def _log_hypers(step, model, likelihoods):
    """Print the GP/prior hyperparameters so their evolution can be tracked."""
    prior_ls   = model.prior.log_lengthscale.exp().item()
    out_scales = [gp.covar_module.outputscale.item() for gp in model.layer_gps]
    mean_ls    = [gp.covar_module.base_kernel.lengthscale.mean().item()
                  if getattr(gp.covar_module.base_kernel, "lengthscale", None) is not None
                  else float("nan")
                  for gp in model.layer_gps]
    mean_noise = [lh.noise.mean().item() for lh in likelihoods]
    fmt = lambda xs: "[" + ", ".join(f"{x:.3f}" for x in xs) + "]"
    tqdm.write(
        f"  [step {step:5d}] prior_lengthscale={prior_ls:.3f} | "
        f"gp_lengthscale(mean/layer)={fmt(mean_ls)} | "
        f"gp_outputscale={fmt(out_scales)} | "
        f"noise(mean/layer)={fmt(mean_noise)}"
    )


@torch.no_grad()
def _epoch_r2(model, likelihoods, Y_norm, chunk=256):
    """Mean R² over layers, computed in chunks to avoid OOM. Returns (L,) array."""
    model.eval()
    for lh in likelihoods:
        lh.eval()
    N = Y_norm.shape[0]
    all_mu = []
    for start in range(0, N, chunk):
        Y_chunk = Y_norm[start:start + chunk]
        _, mu_chunk, _ = model.encoder(Y_chunk)
        all_mu.append(mu_chunk.cpu())
    mu_all = torch.cat(all_mu, dim=0)   # (N, L, Q)

    r2_per_layer = []
    with gpytorch.settings.fast_pred_var():
        for l_idx, (gp, lh) in enumerate(zip(model.layer_gps, likelihoods)):
            preds, gts = [], []
            for start in range(0, N, chunk):
                Z_l = mu_all[start:start + chunk, l_idx, :].to(Y_norm.device)
                pred = lh(gp(Z_l)).mean.t()   # (chunk, D)
                preds.append(pred.cpu())
                gts.append(Y_norm[start:start + chunk, l_idx, :].cpu())
            pred_all = torch.cat(preds, dim=0)
            gt_all   = torch.cat(gts,   dim=0)
            ss_res = ((gt_all - pred_all) ** 2).sum(0)
            ss_tot = ((gt_all - gt_all.mean(0)) ** 2).sum(0)
            r2_per_layer.append((1 - ss_res / (ss_tot + 1e-8)).mean().item())

    model.train()
    for lh in likelihoods:
        lh.train()
    return r2_per_layer


def pretrain_encoder_pca(model, Y_norm, epochs=30, lr=1e-3, batch_size=64):
    """
    Warm-start the encoder so latent means match PCA coordinates.

    Computes Q-dim PCA of the layer-averaged embeddings (N, D) and trains
    the encoder to reproduce these coordinates at every layer position.
    This breaks the bootstrap deadlock: z_n start spread out, the GP can
    discriminate images immediately, and ELBO gradients flow from epoch 1.

    Y_norm : (N, L, D)  z-normalised training embeddings (on device)
    """
    Q = model.encoder.latent_dim

    # PCA on layer-mean embeddings → target latent coords (N, Q)
    emb_mean = Y_norm.mean(dim=1)   # (N, D)
    emb_c    = emb_mean - emb_mean.mean(dim=0, keepdim=True)
    _, _, Vt = torch.linalg.svd(emb_c.float(), full_matrices=False)
    P        = Vt[:Q].T             # (D, Q)
    z_target = (emb_c @ P)         # (N, Q)
    # normalise to unit std per dim so encoder weights don't need to scale wildly
    z_target = z_target / (z_target.std(dim=0, keepdim=True) + 1e-8)
    z_target = z_target.detach()

    optimizer = torch.optim.Adam(model.encoder.parameters(), lr=lr)
    N = Y_norm.shape[0]
    L = Y_norm.shape[1]
    steps_per_epoch = math.ceil(N / batch_size)

    tqdm.write(f"\n[pretrain_encoder_pca] {epochs} epochs, Q={Q}, PCA target std={z_target.std(0).mean():.3f}")
    for epoch in range(epochs):
        perm = torch.randperm(N, device=Y_norm.device)
        epoch_loss = 0.0
        for b in range(steps_per_epoch):
            idx  = perm[b * batch_size: (b + 1) * batch_size]
            Y_b  = Y_norm[idx]           # (B, L, D)
            t_b  = z_target[idx]         # (B, Q) — same target for all layers
            t_b  = t_b.unsqueeze(1).expand(-1, L, -1)   # (B, L, Q)
            optimizer.zero_grad()
            _, mu, _ = model.encoder(Y_b)
            loss = ((mu - t_b) ** 2).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            tqdm.write(f"  [pretrain ep {epoch+1:3d}/{epochs}] mse={epoch_loss/steps_per_epoch:.4f}")
    tqdm.write("[pretrain_encoder_pca] done — encoder warm-started from PCA.\n")


def train(model, likelihoods, Y_norm, Y_test_norm=None,
          epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_every=LOG_EVERY,
          checkpoint_fn=None, save_every=200, beta=1.0,
          collapse_patience=50, collapse_r2_threshold=0.005,
          collapse_warmup=None, stop_on_collapse=False,
          freeze_encoder_epochs=0):
    """
    Y_norm      : (N, L, D)  z-normalised train embeddings
    Y_test_norm : (N_test, L, D) optional; if given, test R² is printed each epoch

    freeze_encoder_epochs: keep encoder frozen (GP trains on fixed PCA coords) for
      this many epochs before jointly training encoder + GP.  Use after
      pretrain_encoder_pca to break the bootstrap deadlock.

    Collapse detection: after `collapse_warmup` epochs (default: 20% of total),
    if mean R²_train stays below `collapse_r2_threshold` for `collapse_patience`
    consecutive epochs, a warning is printed.  If `stop_on_collapse` is True,
    training stops early.
    """
    if collapse_warmup is None:
        collapse_warmup = max(50, epochs // 5)

    # Optionally freeze encoder for the first freeze_encoder_epochs epochs so the
    # GP can learn to reconstruct Y from the (fixed PCA) latent positions before
    # the encoder is given gradient signal.
    _encoder_frozen = freeze_encoder_epochs > 0
    if _encoder_frozen:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        tqdm.write(f"[freeze_encoder] encoder frozen for first {freeze_encoder_epochs} epochs")

    model.train()
    for lh in likelihoods:
        lh.train()

    mlls = [
        VariationalELBO(likelihoods[l], model.layer_gps[l], num_data=model.n)
        for l in range(model.n_layers)
    ]

    def _make_optimizer():
        return torch.optim.Adam([
            {"params": model.parameters()},
            {"params": [p for lh in likelihoods for p in lh.parameters()]},
        ], lr=lr)

    optimizer = _make_optimizer()

    N = Y_norm.shape[0]
    steps_per_epoch = math.ceil(N / batch_size)
    total_steps     = epochs * steps_per_epoch
    losses = []
    global_step = 0
    _low_r2_streak = 0   # consecutive epochs with R² < threshold after warmup
    _collapsed      = False

    for epoch in range(epochs):
        perm = torch.randperm(N, device=Y_norm.device)
        epoch_loss = 0.0

        for b in range(steps_per_epoch):
            idx     = perm[b * batch_size : (b + 1) * batch_size]
            Y_batch = Y_norm[idx]                          # (B, L, D)

            optimizer.zero_grad()
            Z_batch, mu, log_sigma = model.encoder(Y_batch)

            recon_loss = torch.tensor(0.0, device=Z_batch.device)
            for l_idx, (gp, mll) in enumerate(zip(model.layer_gps, mlls)):
                Y_target = Y_batch[:, l_idx, :].t()       # (D, B)
                Z_l      = Z_batch[:, l_idx, :]           # (B, Q)
                recon_loss = recon_loss + (-mll(gp(Z_l), Y_target)).sum()

            # KL annealing: ramp 0→beta over first 50% of epochs
            kl_weight = min(beta, beta * epoch / (epochs * 0.5))
            kl_z  = model.prior.kl(mu, log_sigma)
            loss  = recon_loss + kl_z * kl_weight

            loss.backward()
            optimizer.step()

            epoch_loss  += loss.item()
            global_step += 1

        avg_loss = epoch_loss / steps_per_epoch
        losses.append(avg_loss)

        # ── Epoch summary ────────────────────────────────────────────────────
        r2_train = _epoch_r2(model, likelihoods, Y_norm)
        r2_test  = _epoch_r2(model, likelihoods, Y_test_norm) if Y_test_norm is not None else None

        summary = (f"Epoch {epoch+1:4d}/{epochs} | loss={avg_loss:10.1f} "
                   f"| kl_w={kl_weight:.3f} "
                   f"| R²_train={np.mean(r2_train):.3f} "
                   + (f"| R²_test={np.mean(r2_test):.3f}" if r2_test else ""))
        tqdm.write(summary)

        if (epoch + 1) % log_every == 0 or epoch == epochs - 1:
            _log_hypers(global_step - 1, model, likelihoods)

        if checkpoint_fn is not None and (epoch + 1) % save_every == 0:
            checkpoint_fn(epoch + 1, losses)

        # ── Unfreeze encoder after freeze_encoder_epochs ──────────────────────
        if _encoder_frozen and (epoch + 1) >= freeze_encoder_epochs:
            _encoder_frozen = False
            for p in model.encoder.parameters():
                p.requires_grad_(True)
            optimizer = _make_optimizer()   # rebuild so encoder params are included
            tqdm.write(f"[freeze_encoder] encoder unfrozen at epoch {epoch+1} — joint training begins")

        # ── Collapse detection ────────────────────────────────────────────────
        if (epoch + 1) > collapse_warmup and not _collapsed:
            mean_r2 = float(np.mean(r2_train))
            if mean_r2 < collapse_r2_threshold:
                _low_r2_streak += 1
            else:
                _low_r2_streak = 0

            if _low_r2_streak >= collapse_patience:
                _collapsed = True
                tqdm.write(
                    f"\n{'='*70}\n"
                    f"[COLLAPSE DETECTED] epoch {epoch+1}: "
                    f"R²_train={mean_r2:.4f} < {collapse_r2_threshold} "
                    f"for {collapse_patience} consecutive epochs.\n"
                    f"Likely causes: beta too high, too few training samples,\n"
                    f"  or KL ramp too fast relative to reconstruction signal.\n"
                    f"Suggestions: reduce --beta, increase --n-train, or slow KL ramp.\n"
                    f"{'='*70}\n"
                )
                if stop_on_collapse:
                    tqdm.write("[COLLAPSE] Stopping early (--stop-on-collapse).")
                    break

    return losses


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_probabilistic_embeddings(model, likelihoods, Y_layers):
    """
    Returns predicted mean, variance, and latent statistics.
      mean, var     : (N, L, D)
      mu, log_sigma : (N, L, Q)
    """
    model.eval()
    for lh in likelihoods:
        lh.eval()
    with gpytorch.settings.fast_pred_var():
        _, mu, log_sigma = model.encoder(Y_layers)  # (N, L, Q) — use mean for inference

        means, vars_ = [], []
        for l_idx, (gp, lh) in enumerate(zip(model.layer_gps, likelihoods)):
            Z_l    = mu[:, l_idx, :]       # (N, Q)
            f_dist = gp(Z_l)
            y_dist = lh(f_dist)
            means.append(y_dist.mean.t())       # (D, N) -> (N, D)
            vars_.append(y_dist.variance.t())

    mean = torch.stack(means, dim=1)   # (N, L, D)
    var  = torch.stack(vars_, dim=1)
    return mean, var, mu, log_sigma


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def run_diagnostics(model, Y_layers, mean, var, losses, mu):
    """
    Y_layers, mean, var : (N, L, D)
    mu                  : (N, L, Q)  latent means
    """
    gt  = Y_layers.cpu().numpy()
    rec = mean.cpu().numpy()

    ss_res = ((gt - rec) ** 2).sum(axis=0)                        # (L, D)
    ss_tot = ((gt - gt.mean(axis=0)) ** 2).sum(axis=0)
    r2_per_layer = (1 - ss_res / (ss_tot + 1e-8)).mean(axis=1)   # (L,)
    r2_overall   = 1 - ss_res.sum() / ss_tot.sum()

    data_std    = gt.std(axis=0)                                   # (L, D)
    recon_std   = var.sqrt().cpu().numpy()
    rel_uncert  = recon_std.mean(axis=0) / (data_std + 1e-8)      # (L, D)

    # Cross-layer disagreement: variance of GP means across layers
    var_of_means = mean.var(dim=1).mean(dim=1).cpu()  # (N,)
    mean_var     = var.mean(dim=[1, 2]).cpu()          # (N,)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].plot(losses)
    axes[0, 0].set_title(f"ELBO loss (final: {losses[-1]:.1f})")
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_ylabel("Loss")

    axes[0, 1].bar(range(1, len(r2_per_layer) + 1), r2_per_layer)
    axes[0, 1].axhline(r2_overall, color="red", linestyle="--",
                       label=f"Overall R²={r2_overall:.3f}")
    axes[0, 1].set_title("R² per layer")
    axes[0, 1].set_xlabel("Layer")
    axes[0, 1].legend()

    # Latent trajectory: first 2 dims of mu at first and last layer
    Z0 = mu[:, 0,  :].cpu().numpy()
    ZL = mu[:, -1, :].cpu().numpy()
    axes[0, 2].scatter(Z0[:, 0], Z0[:, 1], s=3, alpha=0.4, label="l=1")
    axes[0, 2].scatter(ZL[:, 0], ZL[:, 1], s=3, alpha=0.4, label=f"l={mu.shape[1]}")
    axes[0, 2].set_title("Latent Z (dims 0 vs 1, first & last layer)")
    axes[0, 2].legend()

    axes[1, 0].plot(rel_uncert.mean(axis=0), linewidth=0.7)
    axes[1, 0].axhline(1.0, color="red", linestyle="--",
                       label="uncertainty = data std")
    axes[1, 0].set_title("Mean rel. uncertainty per dim (avg over layers)")
    axes[1, 0].set_xlabel("Embedding dimension")
    axes[1, 0].legend()

    axes[1, 1].hist(var_of_means.numpy(), bins=40, edgecolor="k", linewidth=0.4)
    axes[1, 1].set_title("Cross-layer disagreement (var of GP means)")
    axes[1, 1].set_xlabel("Var of means across layers")

    axes[1, 2].scatter(var_of_means.numpy(), mean_var.numpy(), s=4, alpha=0.5)
    axes[1, 2].set_xlabel("Cross-layer disagreement")
    axes[1, 2].set_ylabel("Avg GP variance")
    axes[1, 2].set_title("Two uncertainty measures per embedding")

    fig.suptitle("Correlated-Layer GPLVM diagnostics", fontsize=13)
    fig.tight_layout()
    plt.savefig("plots/correlated_gplvm_diagnostics.png", dpi=150)
    plt.close()

    print(f"Overall R²:        {r2_overall:.4f}")
    print(f"R² per layer:      {[f'{r:.3f}' for r in r2_per_layer]}")
    print(f"Mean rel. uncert:  {rel_uncert.mean():.3f}")
    print(f"Prior lengthscale: {model.prior.log_lengthscale.exp().item():.3f}")


def _hist_log(ax, groups, xlabel, title):
    """
    Overlapping histograms of log10(data) with shared bins, so that groups
    spanning very different scales (e.g. ID vs OOD per-image KL / cross-layer
    variance) are both visible.

    groups: list of (values, color, label) tuples.
    """
    log_vals = [np.log10(np.clip(g[0], 1e-12, None)) for g in groups]
    all_vals = np.concatenate(log_vals)
    bins = np.linspace(all_vals.min(), all_vals.max(), 25)
    for (_, color, label), lv in zip(groups, log_vals):
        ax.hist(lv, bins=bins, alpha=0.6, color=color, label=label, density=True)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=8)


@torch.no_grad()
def evaluate_ood_signals(model, mu_test, log_sigma_test, mean_test, labels_test):
    """
    Frozen-encoder OOD diagnostics on the labeled held-out test set.
      mu_test, log_sigma_test : (N_test, L, Q)  encoder outputs
      mean_test               : (N_test, L, D)  GP reconstruction means
      labels_test             : (N_test,)  0 = low uncertainty (ID), 1 = high uncertainty (OOD)
    """
    kl_n = model.prior.kl_per_image(mu_test, log_sigma_test).cpu().numpy()

    mu_np   = mu_test.cpu().numpy()
    mean_np = mean_test.cpu().numpy()
    cross_var_mu = mu_np.var(axis=1).sum(axis=-1)        # (N_test,)
    cross_var_y  = mean_np.var(axis=1).mean(axis=-1)     # (N_test,)

    labels   = labels_test.cpu().numpy()
    id_mask  = labels == 0
    ood_mask = labels == 1

    signals = [
        ("Per-image KL",            kl_n),
        ("Cross-layer var(mu)",     cross_var_mu),
        ("Cross-layer var(Y_pred)", cross_var_y),
    ]

    for name, vals in signals:
        print(f"\n=== {name} ===")
        print(f"  ID  (label=0, n={id_mask.sum():3d}) | "
              f"mean={vals[id_mask].mean():.4f}  std={vals[id_mask].std():.4f}  max={vals[id_mask].max():.4f}")
        print(f"  OOD (label=1, n={ood_mask.sum():3d}) | "
              f"mean={vals[ood_mask].mean():.4f}  std={vals[ood_mask].std():.4f}  min={vals[ood_mask].min():.4f}")
        print(f"  Perfectly separable: {vals[ood_mask].min() > vals[id_mask].max()}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (name, vals) in zip(axes, signals):
        _hist_log(
            ax,
            [(vals[id_mask],  "tab:blue", f"ID (n={id_mask.sum()})"),
             (vals[ood_mask], "tab:red",  f"OOD (n={ood_mask.sum()})")],
            f"{name}  " + r"($\log_{10}$ scale)",
            name,
        )
    fig.suptitle("Held-out test set — OOD signal separation", fontsize=13)
    fig.tight_layout()
    plt.savefig("plots/correlated_ood_signals.png", dpi=150)
    plt.close()
    print("\nSaved plots/correlated_ood_signals.png")


def plot_reconstruction_heatmaps(Y_layers, mean, var, layer_idx=9, n_samples=100):
    gt  = Y_layers[:n_samples, layer_idx].cpu().numpy()
    rec = mean[:n_samples, layer_idx].cpu().numpy()
    std = var[:n_samples, layer_idx].sqrt().cpu().numpy()

    vmin = min(gt.min(), rec.min())
    vmax = max(gt.max(), rec.max())

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    for ax, data, title in zip(
        axes,
        [gt, rec, std],
        [f"Ground truth (layer l{layer_idx + 1})", "Reconstructed mean",
         "Uncertainty (std)"],
    ):
        cmap = "magma" if "std" in title.lower() else "viridis"
        kw   = dict(vmin=vmin, vmax=vmax) if cmap == "viridis" else {}
        im   = ax.imshow(data, aspect="auto", interpolation="nearest",
                         cmap=cmap, **kw)
        ax.set_title(title)
        ax.set_ylabel("Sample")
        fig.colorbar(im, ax=ax)

    axes[-1].set_xlabel("Embedding dimension")
    fig.tight_layout()
    plt.savefig("plots/correlated_reconstruction_heatmaps.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    os.makedirs("plots", exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data-path",
        default=TRAIN_DATA_PATH,
        help="ID reference embeddings used for (transductive) training.",
    )
    parser.add_argument(
        "--test-data-path",
        default=TEST_DATA_PATH,
        help="Labeled held-out set (label=0 ID / label=1 OOD) for OOD evaluation.",
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training; load checkpoint and run diagnostics.",
    )
    parser.add_argument(
        "--ckpt-path", default="saved_models/correlated_prob_embeddings.pt",
    )
    parser.add_argument("--latent-dim",    type=int,   default=LATENT_DIM)
    parser.add_argument("--n-inducing",    type=int,   default=N_INDUCING)
    parser.add_argument("--epochs",        type=int,   default=EPOCHS)
    parser.add_argument("--batch-size",    type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",            type=float, default=LR)
    parser.add_argument("--hidden-dim",    type=int,   default=HIDDEN_DIM)
    parser.add_argument("--encoder",       choices=["attention", "mlp"], default="attention",
                        help="'attention': cross-layer self-attention (default); "
                             "'mlp': independent per-layer MLP (legacy).")
    parser.add_argument("--decoder-kernel", choices=["rbf", "linear"], default="rbf",
                        help="Kernel of the per-layer GP decoders (linear = ablation).")
    parser.add_argument("--n-heads",       type=int,   default=4,
                        help="Number of attention heads (attention encoder only).")
    parser.add_argument("--n-attn-layers", type=int,   default=2,
                        help="Number of transformer encoder layers (attention encoder only).")
    parser.add_argument("--save-every", type=int, default=200,
                        help="Save an intermediate checkpoint every N epochs (default: 200).")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="KL weight (beta-VAE style). >1 penalises tight posteriors more. "
                             "Default: 1.0 (standard ELBO). Try 4–10 if sigma collapses.")
    parser.add_argument("--sigma-min", type=float, default=0.3,
                        help="Hard floor on posterior sigma (default: 0.3). "
                             "Prevents entropy blow-up when sigma→0.")
    parser.add_argument("--collapse-patience", type=int, default=50,
                        help="Flag a run as collapsed after this many consecutive "
                             "epochs with R²_train below --collapse-r2. Default: 50.")
    parser.add_argument("--collapse-r2", type=float, default=0.005,
                        help="R²_train threshold for collapse detection (default: 0.005).")
    parser.add_argument("--stop-on-collapse", action="store_true",
                        help="Stop training early if collapse is detected.")
    parser.add_argument("--arch", default=None,
                        choices=["vit_dino", "resnet_dino", "resnet_simclr", "vit_aim"],
                        help="Architecture to use. Overrides --train-data-path and sets "
                             "layer names and target_dim automatically. If not given, "
                             "uses --train-data-path with LAYER_NAMES (vit_dino default).")
    parser.add_argument("--layer-subset", default=None,
                        help="Comma-separated list of layer indices to use, e.g. '1,5,10,15,20,22'. "
                             "Overrides the full layer list; useful to reduce cross-layer correlation "
                             "in dense models like AIM2.")
    parser.add_argument("--pretrain-pca-epochs", type=int, default=0,
                        help="PCA warm-start epochs before ELBO training (default: 0 = disabled). "
                             "Set to 50+ for AIM2 to break bootstrap deadlock.")
    parser.add_argument("--freeze-encoder-epochs", type=int, default=0,
                        help="Keep encoder frozen for this many ELBO epochs after PCA pretrain "
                             "(default: 0). The GP trains on fixed PCA coords, then encoder is "
                             "unfrozen for joint training. Helps break bootstrap deadlock.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Load data ─────────────────────────────────────────────────────────────
    if args.arch is not None:
        manifest    = get_arch_manifest(args.arch)
        train_path  = manifest["train"]
        test_path   = manifest["test"]
        layer_names = get_layer_names(train_path)
        target_dim  = ARCH_TARGET_DIM[args.arch]

        # Optional subset: keep only specified layer indices (1-based, e.g. "1,5,10,15,20,22")
        if args.layer_subset is not None:
            wanted = {f"l{i.strip()}" for i in args.layer_subset.split(",")}
            layer_names = [l for l in layer_names if l in wanted]
            if not layer_names:
                raise ValueError(f"--layer-subset {args.layer_subset!r} matched no layers")

        print(f"Arch: {args.arch}  |  layers={layer_names}  |  target_dim={target_dim}")
    else:
        train_path  = args.train_data_path
        test_path   = args.test_data_path
        layer_names = LAYER_NAMES
        target_dim  = None

    Y_layers, Y_mean, Y_std, Y_norm, proj_Vs = load_train(
        train_path, layer_names, target_dim=target_dim)
    N, L, D = Y_layers.shape
    print(f"Loaded train (ID): N={N}, L={L}, D={D}")

    # Test set used only for monitoring R² during training (not OOD eval)
    Y_test_layers, Y_test_norm, test_labels = load_test(
        test_path, layer_names, Y_mean, Y_std, proj_Vs=proj_Vs)
    print(f"Loaded test (visalign): N={Y_test_layers.shape[0]}, "
          f"ID={int((test_labels == 0).sum())}, OOD={int((test_labels == 1).sum())}")

    # ── Build model ───────────────────────────────────────────────────────────
    # When eval_only, reconstruct architecture from checkpoint hparams so the
    # encoder type/size always matches what was actually trained.
    if args.eval_only:
        ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
        hp = ckpt["hparams"]
        model = CorrelatedGPLVM(
            n=N, data_dim=D, latent_dim=hp["latent_dim"],
            n_inducing=hp["n_inducing"], n_layers=L,
            hidden_dim=hp["hidden_dim"],
            encoder_type=hp.get("encoder_type", "mlp"),
            n_heads=hp.get("n_heads", 4),
            n_attn_layers=hp.get("n_attn_layers", 2),
            decoder_kernel=hp.get("decoder_kernel", "rbf"),
        ).to(device)
    else:
        import math as _math
        model = CorrelatedGPLVM(
            n=N, data_dim=D, latent_dim=args.latent_dim,
            n_inducing=args.n_inducing, n_layers=L,
            hidden_dim=args.hidden_dim, encoder_type=args.encoder,
            n_heads=args.n_heads, n_attn_layers=args.n_attn_layers,
            log_sigma_min=_math.log(args.sigma_min),
            decoder_kernel=args.decoder_kernel,
        ).to(device)
        print(f"Decoder kernel: {args.decoder_kernel}  n_inducing={args.n_inducing}")
        print(f"Encoder: {args.encoder}"
              + (f" (heads={args.n_heads}, layers={args.n_attn_layers})"
                 if args.encoder == "attention" else "")
              + f"  beta={args.beta}  sigma_min={args.sigma_min}")

    # Constrain noise to [1e-4, 0.3] to prevent the degenerate solution where
    # the GP absorbs all variance into noise (noise → data_var ≈ 1.0) and sets
    # outputscale → 0, producing zero predictions everywhere.
    likelihoods = [
        GaussianLikelihood(
            batch_shape=torch.Size([D]),
            noise_constraint=gpytorch.constraints.Interval(1e-4, 0.3),
        ).to(device)
        for _ in range(L)
    ]

    if args.eval_only:
        model.load_state_dict(ckpt["model_state_dict"])
        for i, lh in enumerate(likelihoods):
            lh.load_state_dict(ckpt["likelihood_state_dicts"][i])
        mean      = ckpt["mean"]
        var       = ckpt["var"]
        losses    = ckpt["losses"]
        mu        = ckpt["mu"]
        log_sigma = ckpt["log_sigma"]

    else:
        Y_norm_dev      = Y_norm.to(device)
        Y_test_norm_dev = Y_test_norm.to(device)

        ckpt_stem = args.ckpt_path.replace(".pt", "")

        def _save_checkpoint(epoch, losses_so_far):
            path = f"{ckpt_stem}_ep{epoch}.pt"
            torch.save({
                "epoch":                  epoch,
                "losses":                 losses_so_far,
                "Y_mean":                 Y_mean,
                "Y_std":                  Y_std,
                "proj_Vs":                proj_Vs,
                "layer_names":            layer_names,
                "arch":                   args.arch,
                "model_state_dict":       model.state_dict(),
                "likelihood_state_dicts": [lh.state_dict() for lh in likelihoods],
                "hparams": {
                    "latent_dim":    args.latent_dim,
                    "n_inducing":    args.n_inducing,
                    "hidden_dim":    args.hidden_dim,
                    "encoder_type":  args.encoder,
                    "n_heads":       args.n_heads,
                    "n_attn_layers": args.n_attn_layers,
                    "beta":          args.beta,
                    "sigma_min":     args.sigma_min,
                    "decoder_kernel": args.decoder_kernel,
                },
            }, path)
            print(f"  [checkpoint] Saved {path}")

        if args.pretrain_pca_epochs > 0:
            pretrain_encoder_pca(
                model, Y_norm_dev,
                epochs=args.pretrain_pca_epochs,
                lr=args.lr,
                batch_size=args.batch_size,
            )

        losses = train(
            model, likelihoods, Y_norm_dev,
            Y_test_norm=Y_test_norm_dev,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            checkpoint_fn=_save_checkpoint, save_every=args.save_every,
            beta=args.beta,
            collapse_patience=args.collapse_patience,
            collapse_r2_threshold=args.collapse_r2,
            stop_on_collapse=args.stop_on_collapse,
            freeze_encoder_epochs=args.freeze_encoder_epochs,
        )
        mean, var, mu, log_sigma = get_probabilistic_embeddings(
            model, likelihoods, Y_norm_dev,
        )
        mean      = mean.cpu()
        var       = var.cpu()
        mu        = mu.cpu()
        log_sigma = log_sigma.cpu()

        torch.save({
            "mean":                   mean,
            "var":                    var,
            "mu":                     mu,
            "log_sigma":              log_sigma,
            "losses":                 losses,
            "Y_mean":                 Y_mean,
            "Y_std":                  Y_std,
            "proj_Vs":                proj_Vs,       # list of (D_l, target_dim) or None
            "layer_names":            layer_names,
            "arch":                   args.arch,
            "model_state_dict":       model.state_dict(),
            "likelihood_state_dicts": [lh.state_dict() for lh in likelihoods],
            "hparams": {
                "latent_dim":    args.latent_dim,
                "n_inducing":    args.n_inducing,
                "hidden_dim":    args.hidden_dim,
                "encoder_type":  args.encoder,
                "n_heads":       args.n_heads,
                "n_attn_layers": args.n_attn_layers,
                "beta":          args.beta,
                "sigma_min":     args.sigma_min,
                "decoder_kernel": args.decoder_kernel,
            },
        }, args.ckpt_path)
        print(f"Saved {args.ckpt_path}")

    run_diagnostics(model, Y_norm, mean, var, losses, mu)
    plot_reconstruction_heatmaps(Y_norm, mean, var, layer_idx=L - 1)

    # ── OOD evaluation on the labeled held-out test set ────────────────────────
    Y_test_norm_dev = Y_test_norm.to(device)
    mean_test, _, mu_test, log_sigma_test = get_probabilistic_embeddings(
        model, likelihoods, Y_test_norm_dev,
    )
    evaluate_ood_signals(model, mu_test, log_sigma_test, mean_test, test_labels.to(device))
