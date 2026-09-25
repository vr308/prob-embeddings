import os
import torch
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)

ckpt = torch.load("saved_models/prob_embeddings.pt", map_location="cpu")
var  = ckpt["var"]    # (N, D)
mean = ckpt["mean"]   # (N, D)
Z    = ckpt["Z"]      # (N, latent_dim)

N, D = var.shape
print(f"N={N}  D={D}")

# ---- uncertainty measures (N,) ----
u_trace   = var.sum(dim=1)
u_mean    = var.mean(dim=1)
u_entropy = 0.5 * var.log().sum(dim=1)   # log det of diagonal Gaussian
u_max     = var.max(dim=1).values

measures = {
    "trace":   u_trace,
    "mean_var": u_mean,
    "entropy": u_entropy,
    "max_var": u_max,
}

print(f"\n{'Measure':<12}  {'min':>8}  {'mean':>8}  {'median':>8}  {'max':>8}")
print("-" * 52)
for name, u in measures.items():
    print(f"{name:<12}  {u.min():8.3f}  {u.mean():8.3f}  {u.median():8.3f}  {u.max():8.3f}")

# ---- rank images by each measure ----
print("\n--- Most uncertain images (by trace) ---")
top_idx = u_trace.argsort(descending=True)[:10]
print(top_idx.tolist())

print("\n--- Least uncertain images (by trace) ---")
bot_idx = u_trace.argsort()[:10]
print(bot_idx.tolist())

# ---- correlation between measures ----
print("\n--- Rank correlation between measures ---")
ranks = {k: v.argsort().argsort().float() for k, v in measures.items()}
keys  = list(ranks.keys())
print(f"{'':12}", "  ".join(f"{k:>10}" for k in keys))
for k1 in keys:
    corrs = []
    for k2 in keys:
        r = torch.corrcoef(torch.stack([ranks[k1], ranks[k2]]))[0, 1].item()
        corrs.append(f"{r:10.3f}")
    print(f"{k1:<12}", "  ".join(corrs))

# ---- plot distributions ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (name, u) in zip(axes.flat, measures.items()):
    ax.hist(u.numpy(), bins=50, edgecolor="k", linewidth=0.3)
    ax.set_title(name)
    ax.set_xlabel("uncertainty")
    ax.set_ylabel("count")
fig.suptitle("Image-level uncertainty distributions", fontsize=13)
fig.tight_layout()
plt.savefig("plots/uncertainty_distributions.png", dpi=150)
plt.close()
print("\nSaved plots/uncertainty_distributions.png")

# ---- save all measures ----
torch.save(measures, "image_uncertainties.pt")
print("Saved image_uncertainties.pt")

# ---- uncertainty heatmaps ----
n_most   = 20
n_least  = 20
top_idx  = u_trace.argsort(descending=True)[:n_most]
bot_idx  = u_trace.argsort()[:n_least]

ordered_idx   = torch.cat([top_idx, bot_idx])
var_ordered   = var[ordered_idx].numpy()          # (40, 384)
labels        = (["most"] * n_most) + (["least"] * n_least)

fig, ax = plt.subplots(figsize=(16, 8))
im = ax.imshow(var_ordered, aspect="auto", interpolation="nearest", cmap="magma")
ax.axhline(n_most - 0.5, color="cyan", linewidth=1.5, linestyle="--")
ax.set_yticks(range(len(ordered_idx)))
ax.set_yticklabels([f"{labels[i]} [{ordered_idx[i].item()}]" for i in range(len(ordered_idx))], fontsize=6)
ax.set_xlabel("Embedding dimension")
ax.set_title("Per-dimension variance — most vs least uncertain images (by trace)")
fig.colorbar(im, ax=ax, label="variance")
fig.tight_layout()
plt.savefig("plots/uncertainty_heatmap.png", dpi=150)
plt.close()
print("Saved plots/uncertainty_heatmap.png")
