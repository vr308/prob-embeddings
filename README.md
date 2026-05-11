# Probabilistic Embeddings

Fits a Gaussian Process Latent Variable Model (GPLVM) to ViT-DINO reference embeddings, producing probabilistic (mean + variance) representations per image.

## Files

| File | Description |
|------|-------------|
| `gplvm_run.py` | Main script. Trains a GPLVM with point or Bayesian latent variables on z-normalised embeddings. Saves learned latents, reconstructed means/variances, and diagnostic plots. |
| `uncertainty_analysis.py` | Loads `prob_embeddings.pt` and computes image-level uncertainty scores (trace, mean variance, entropy, max variance). Saves results to `image_uncertainties.pt` and plots to `plots/`. |
| `load_data.py` | CLI utility to inspect a reference embeddings `.pt` file — prints shapes, metadata, layer names, and optionally a specific sample. |
| `extract_data.py` | Minimal script to load and spot-check the raw embeddings payload. |
| `env.yml` | Conda environment with all dependencies. |

## Outputs

| File | Description |
|------|-------------|
| `prob_embeddings.pt` | Saved GPLVM outputs: latent Z, reconstructed mean/var, loss curve, normalisation stats. |
| `image_uncertainties.pt` | Per-image uncertainty tensors (N,) for each measure. |
| `plots/` | Diagnostic figures: reconstruction heatmaps, ELBO loss, R² histogram, latent scatter, uncertainty distributions. |

## Setup

```bash
conda env create -f env.yml
conda activate <env-name>
```

## Usage

```bash
# Train
python gplvm_run.py --latent-type point

# Analyse uncertainty
python uncertainty_analysis.py

# Inspect raw embeddings
python load_data.py --layer l10 --sample-index 0
```
