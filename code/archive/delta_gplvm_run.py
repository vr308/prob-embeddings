"""
Train the CorrelatedGPLVM on layer-to-layer deltas instead of raw embeddings.

Input: ΔY_{n,l} = Y_{n,l+1} - Y_{n,l}  for l = 0..L-2  →  (N, L-1, D)

Data stays on CPU; only batches are moved to GPU, keeping peak memory low.
"""
import argparse
import math
import sys
import numpy as np
import torch
from gpytorch.mlls import VariationalELBO
from gpytorch.likelihoods import GaussianLikelihood
from tqdm import tqdm

sys.path.insert(0, "/home/unix/vrameshl/probabilistic-embeddings/code")
from correlated_gplvm_run import (
    CorrelatedGPLVM, _epoch_r2, _log_hypers,
    LAYER_NAMES, BATCH_SIZE, HIDDEN_DIM,
)
from load_data import load_train, load_raw, TRAIN_DATA_PATH, TEST_DATA_PATH

LR = 1e-2


def to_deltas(Y):
    """(N, L, D) → (N, L-1, D)."""
    return Y[:, 1:, :] - Y[:, :-1, :]


def normalise(Y_delta, mean=None, std=None):
    if mean is None:
        mean = Y_delta.mean(dim=0)
        std  = Y_delta.std(dim=0).clamp(min=1e-6)
    return (Y_delta - mean) / std, mean, std


def train_delta(model, likelihoods, Y_norm_cpu, Y_test_norm_cpu=None,
                epochs=400, batch_size=BATCH_SIZE, lr=LR, log_every=10,
                device=None):
    """
    Training loop that keeps data on CPU and moves batches to device.
    Otherwise identical logic to correlated_gplvm_run.train().
    """
    if device is None:
        device = next(model.parameters()).device

    model.train()
    for lh in likelihoods:
        lh.train()

    mlls = [
        VariationalELBO(likelihoods[l], model.layer_gps[l], num_data=model.n)
        for l in range(model.n_layers)
    ]
    optimizer = torch.optim.Adam([
        {"params": model.parameters()},
        {"params": [p for lh in likelihoods for p in lh.parameters()]},
    ], lr=lr)

    N               = Y_norm_cpu.shape[0]
    steps_per_epoch = math.ceil(N / batch_size)

    for epoch in range(epochs):
        perm       = torch.randperm(N)   # CPU perm
        epoch_loss = 0.0

        for b in range(steps_per_epoch):
            idx     = perm[b * batch_size : (b + 1) * batch_size]
            Y_batch = Y_norm_cpu[idx].to(device)   # move only this batch

            optimizer.zero_grad()
            Z_batch, mu, log_sigma = model.encoder(Y_batch)

            recon_loss = torch.tensor(0.0, device=device)
            for l_idx, (gp, mll) in enumerate(zip(model.layer_gps, mlls)):
                Y_target   = Y_batch[:, l_idx, :].t()   # (D, B)
                Z_l        = Z_batch[:, l_idx, :]        # (B, Q)
                recon_loss = recon_loss + (-mll(gp(Z_l), Y_target)).sum()

            kl_weight = min(0.2, 0.2 * epoch / (epochs * 0.5))
            kl_z      = model.prior.kl(mu, log_sigma)
            loss      = recon_loss + kl_z * kl_weight

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / steps_per_epoch

        # R² on train and test (computed in chunks, data on CPU)
        r2_train = _epoch_r2(model, likelihoods, Y_norm_cpu.to(device))
        r2_test  = _epoch_r2(model, likelihoods, Y_test_norm_cpu.to(device)) \
                   if Y_test_norm_cpu is not None else None

        tqdm.write(
            f"Epoch {epoch+1:4d}/{epochs} | loss={avg_loss:10.1f} "
            f"| kl_w={kl_weight:.3f} "
            f"| R²_train={np.mean(r2_train):.3f}"
            + (f" | R²_test={np.mean(r2_test):.3f}" if r2_test else "")
        )

        if (epoch + 1) % log_every == 0 or epoch == epochs - 1:
            _log_hypers(epoch, model, likelihoods)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data-path", default=TRAIN_DATA_PATH)
    ap.add_argument("--test-data-path",  default=TEST_DATA_PATH)
    ap.add_argument("--ckpt-path",  default="saved_models/delta_gplvm_q20_m300.pt")
    ap.add_argument("--latent-dim", type=int, default=20)
    ap.add_argument("--n-inducing", type=int, default=300)
    ap.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    ap.add_argument("--epochs",     type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--n-heads",      type=int, default=4)
    ap.add_argument("--n-attn-layers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Load raw train embeddings and compute deltas ──────────────────────────
    Y_train_raw, _, _, _ = load_train(args.train_data_path, LAYER_NAMES)
    N, L, D = Y_train_raw.shape
    L_delta  = L - 1
    print(f"Train: N={N}, L={L}, D={D}  →  {L_delta} delta layers")

    Y_delta_train             = to_deltas(Y_train_raw)
    Y_delta_norm, delta_mean, delta_std = normalise(Y_delta_train)

    # Test set (load raw, compute deltas with train stats)
    Y_test_raw, _ = load_raw(args.test_data_path, LAYER_NAMES)
    Y_delta_test_norm, _, _   = normalise(to_deltas(Y_test_raw), delta_mean, delta_std)

    # ── Build model ───────────────────────────────────────────────────────────
    model = CorrelatedGPLVM(
        n=N, data_dim=D, latent_dim=args.latent_dim,
        n_inducing=args.n_inducing, n_layers=L_delta,
        hidden_dim=args.hidden_dim,
        encoder_type="attention",
        n_heads=args.n_heads,
        n_attn_layers=args.n_attn_layers,
    ).to(device)

    likelihoods = [
        GaussianLikelihood(batch_shape=torch.Size([D])).to(device)
        for _ in range(L_delta)
    ]

    # ── Train ──────────────────────────────────────────────────────────────────
    train_delta(
        model, likelihoods,
        Y_delta_norm, Y_test_norm_cpu=Y_delta_test_norm,
        epochs=args.epochs, batch_size=args.batch_size, lr=LR,
        device=device,
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    torch.save({
        "model_state_dict":       model.state_dict(),
        "likelihood_state_dicts": [lh.state_dict() for lh in likelihoods],
        "delta_mean": delta_mean,
        "delta_std":  delta_std,
        "hparams": {
            "latent_dim":    args.latent_dim,
            "n_inducing":    args.n_inducing,
            "hidden_dim":    args.hidden_dim,
            "encoder_type":  "attention",
            "n_heads":       args.n_heads,
            "n_attn_layers": args.n_attn_layers,
            "n_layers":      L_delta,
        },
    }, args.ckpt_path)
    print(f"Saved {args.ckpt_path}")


if __name__ == "__main__":
    main()
