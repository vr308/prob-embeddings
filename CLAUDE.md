# Probabilistic Embeddings — Project Context

## Goal

Fit a GPLVM to ViT-DINO reference image embeddings (N~3000, D=384) to produce probabilistic (mean + variance) representations per image. Uncertainty is the main output — we want to identify which images are hard to embed reliably.

## Data

- Path: `/ewsc/ewsc/repu/reference_embeddings_vit_dino.pt`
- Format: `payload["final_embeddings"]` → `FloatTensor (N, 384)`
- Z-normalised before training (`Y_mean`, `Y_std` saved in checkpoint)
- First ~200 samples are "top uncertainty" (visalign set); remainder are reference

## Current hyperparameters (gplvm_run.py)

```
LATENT_DIM = 14
N_INDUCING = 500
STEPS      = 8000
BATCH_SIZE = 256
LR         = 0.001
```

## Model architecture

- `GPLVM(ApproximateGP)` — one GP per output dimension, shared inducing points in latent space
- Kernel: `ScaleKernel(RBFKernel(ard_num_dims=LATENT_DIM))`
- Likelihood: `GaussianLikelihood(batch_shape=[D])`
- KL annealing over first 50% of training steps

## Three latent variable types

| Type | Class | Checkpoint saves |
|------|-------|-----------------|
| `point` | `PointLatentVariable` | `Z` tensor only |
| `bayesian` | `BayesianLatentVariable` | `Z` tensor only |
| `amortised` | `AmortisedPointLatentVariable` | `model_state_dict` + `likelihood_state_dict` |

Amortised uses a 2-layer MLP encoder (D → 256 → latent_dim); the only mode that generalises to unseen data without retraining.

## Results (as of 2026-05-11, LATENT_DIM=14)

- Overall R² = 0.505, mean R² per dim = 0.505
- Dims with R² > 0.5: 153 / 384
- Mean rel. uncertainty = 0.780 (GP is 78% as uncertain as data std)
- Uncertainty spread is narrow — suggests latent dim is too low

## Agreed next steps (real data)

1. **Increase LATENT_DIM to 20–30** (highest priority — narrow uncertainty spread is the symptom)
2. Increase N_INDUCING to 750–1000
3. Try `--latent-type bayesian`
4. Save `model.state_dict()` + `likelihood.state_dict()` for non-amortised runs too (currently only Z is saved)

## Key files

| File | Purpose |
|------|---------|
| `gplvm_run.py` | Main training script — all three latent types, diagnostics, checkpoint save |
| `shared_gplvm_run.py` | Shared GPLVM across multiple ViT layers (single z_n ∈ R^Q shared across all L layers) |
| `correlated_gplvm_run.py` | Correlated-layer GPLVM — z_{nl} ∈ R^Q per layer, SE kernel prior over L, amortised Bayesian encoder |
| `synthetic_correlated_gplvm.py` | Synthetic demo of correlated-layer GPLVM — N=100, L=8, Q=2, D=32; validates OOD signal before running on real data |
| `synthetic_correlated_gplvm_traintest.py` | Same synthetic setup but with a shared amortised encoder + train/test split, so the frozen encoder can be evaluated on held-out smooth (ID) and abrupt (OOD) images |
| `make_schematic.py` | Generates `model_schematic.pdf/png` (matplotlib) for MODEL.tex |
| `MODEL.tex` / `MODEL.pdf` | Mathematical writeup of the correlated-layer GPLVM |
| `uncertainty_analysis.py` | Loads `prob_embeddings.pt`, computes 4 uncertainty measures, saves plots |
| `load_data.py` | CLI inspector for raw `.pt` embedding files |
| `extract_data.py` | Minimal spot-check of raw payload |

## Synthetic experiment (synthetic_correlated_gplvm.py)

Validates the correlated-layer GPLVM on controlled data before running on real ViT embeddings.

**Data:** N=100 images, L=8 layers, Q=2 latent dims, D=32 output dims.
- Smooth (70 images): z_{n,l} ~ GP(λ=10) — flat trajectories across layers
- Abrupt (30 images): 2–3 hard steps per image, each jump ≥ 2 units

**Model (as of 2026-05-31): linear Gaussian likelihood with fixed W**
- Generative model: `y_{nl} = W z_{nl} + ε`, ε ~ N(0, σ²I), σ=0.1
- W is fixed (known from data generation) and registered as a non-learnable buffer
- No GPyTorch dependency — model inherits from `nn.Module` only
- ELBO = -1/(2σ²) Σ ||y_{nl} - W z_{nl}||² - KL[q(Z) || p(Z)]
- KL annealing over first 70% of steps; STEPS=5000, LR=1e-3
- No Y normalisation needed (W pins the scale)

**Why fixed W / linear likelihood:**
- GP with any kernel still marginalises over W → rotational ambiguity in Z persists
- Fixing W makes Z fully identified (unique solution up to noise), so recovered trajectories can be compared directly to ground truth
- For real ViT embeddings W is unknown — use GP or amortised encoder there

**Identifiability note:** With fixed W, Z is identified up to sign flips per dimension (remaining ambiguity). Trajectories should qualitatively match ground truth shapes.

**OOD signals computed (three proxies):**
1. Cross-layer variance of `Z_mu` (summed over Q) — `Z_mu_np.var(axis=1).sum(axis=-1)`
2. Cross-layer variance of `Y_pred = Z_mu @ W.T` (mean over D) — `Y_pred_np.var(axis=1).mean(axis=-1)`
3. Per-image KL `KL[q(z_n) || p(z_n)]` (summed over L and Q) — high for abrupt images because hard step trajectories violate the smooth SE prior (quadratic term `μᵀ K⁻¹ μ` penalises rapid changes)

**Plots saved under `plots/`:**
| File | Contents |
|------|---------|
| `smooth_heatmaps.png` | 2×3 grid — smooth image Y heatmaps (rows=layers, cols=dims) |
| `abrupt_heatmaps.png` | 2×3 grid — abrupt image Y heatmaps |
| `ood_signal_histogram.png` | Cross-layer std of raw Y: smooth vs abrupt |
| `synthetic_correlated_gplvm.png` | Recovered latents, cross-layer var OOD signal, training loss |
| `synthetic_latent_trajectories.png` | Per-image 2D latent paths coloured by layer index |
| `reconstruction.png` | True vs predicted Y heatmaps for one smooth + one abrupt image |
| `per_image_kl.png` | Per-image KL histogram: smooth vs abrupt |

**Status:** Done — see "Real-data run" section below for the train/test variant and real-data status.

## Synthetic train/test experiment (synthetic_correlated_gplvm_traintest.py) — VALIDATED

Same setup as above, but the free per-image `Z_mu`/`Z_log_sigma` are replaced by a shared `AmortisedEncoder` (D → 64 → Tanh → 2Q), and the 70 smooth images are split into 60 train / 10 test. The frozen encoder (+ prior + decoder) is then evaluated on a 40-image held-out test set (10 smooth + 30 abrupt/OOD).

**Held-out results:**
- R²: smooth = 0.976, abrupt = 0.921
- Cross-layer var of `mu`, cross-layer var of `Y_pred`, and per-image KL **all perfectly separate** smooth vs abrupt on held-out data
- Histograms plotted on log10 scale (`_hist_log` helper) — ID/OOD values differ by ~15–30x, so a shared linear axis hides one group

**Plots:** `synthetic_correlated_gplvm_traintest.png`, `per_image_kl_traintest.png`, `synthetic_latent_trajectories_traintest.png`, `reconstruction_traintest.png` (all under `plots/`)

This validated the encoder + correlated-prior + train/test approach before porting to real data, below.

## Real-data run — correlated_gplvm_run.py (as of 2026-06-13)

**Real data files (`/ewsc/ewsc/repu/`):**
- `reference_embeddings_vit_dino.pt` — TRAIN/ID, N=1000, `layer_embeddings['l1'..'l10']` each `(1000, 384)`
- `reference_embeddings_vit_dino_test.pt` — TEST, N=200, same layer structure + `labels` (100 × label=0/ID, 100 × label=1/OOD)
- L=10 matches `LAYER_NAMES`

**Changes made to `correlated_gplvm_run.py`:**
- `N_INDUCING` 100 → 200 (kept the sparse `LayerGP`/inducing-point approach; decided against an exact-GP-with-shared-noise alternative for now, N=1000)
- `CorrelatedPrior.kl_per_image(mu, log_sigma)` added — per-image KL, same closed-form as the synthetic version
- `--train-data-path` (default `reference_embeddings_vit_dino.pt`) / `--test-data-path` (default `reference_embeddings_vit_dino_test.pt`) replace the old `--data-path` (which pointed at a nonexistent `_3000.pt` file); test set z-normalised with train `Y_mean`/`Y_std`
- New `evaluate_ood_signals()` + `_hist_log()`: after training, runs the frozen encoder+GPs on the 200 test images, computes per-image KL / cross-layer var(`mu`) / cross-layer var(`Y_pred`=GP mean), splits by `label`, prints separability stats, saves `plots/correlated_ood_signals.png`
- Other hypers unchanged: `LATENT_DIM=10, STEPS=8000, BATCH_SIZE=64, LR=1e-3, HIDDEN_DIM=256`

### First full run (8000 steps, N_INDUCING=200) — FAILED: posterior/GP collapse

The first full run (`saved_models/correlated_prob_embeddings.pt`) collapsed completely: R²≈0 on every layer, GP `outputscale≈0.013`, `noise≈1.0` (GP explains 0% of variance), encoder `mu_std≈8e-5` (posterior collapsed onto the prior mean), `sigma≈1.0`, prior `lengthscale≈0.354`. `evaluate_ood_signals` also crashed with `RuntimeError: Can't call numpy() on Tensor that requires grad`.

Root-caused to three compounding issues (all fixed in source as of 2026-06-13):

1. **Encoder `log_sigma` bias not initialized** (unlike the synthetic encoder) → `sigma≈1` at init → `kl_z≈15.3M` at init vs `recon_loss≈7400`. **Fix:** in `AmortisedBayesianLatentVariable.__init__`, set `self.encoder[-1].bias[latent_dim:] = -3.0` so the posterior starts tight (`σ≈0.05`).
2. **Kernel jitter `1e-5` too small** for `L=10, lengthscale≈2` → `diag(K^-1)` up to 11242, inflating the KL trace term. **Fix:** `CorrelatedPrior.kernel_matrix()` jitter `1e-5` → `1e-2`.
3. **Minibatch KL over-scaling**: `kl_z` was multiplied by `model.n/batch_size ≈ 15.6` but `recon_loss` (from `mll`, already a batch sum) was not — over-weighted KL by ~15x once `kl_weight` ramps to 1, driving slow but inevitable collapse even with fixes 1 & 2. **Fix:** removed the `N/B` scale factor on `kl_z` in `train()`.
4. **`evaluate_ood_signals` crash**: `CorrelatedPrior.kl_per_image` depends on the learnable `log_lengthscale`, so its output requires grad even with no-grad `mu`/`log_sigma` inputs. **Fix:** decorated `evaluate_ood_signals` with `@torch.no_grad()`.

Validated via progressive diagnostics (60 → 300 → 600-step runs, then a 400-step smoke test using the real `train()`): with all fixes, `mu_std` stays ~0.18-0.23 (no collapse), `outputscale` 0.69→0.59 (GP starts explaining ~20% of variance by step 400), `recon_loss` decreasing 7654→~5300-5700.

Note: `check_top_uncertainty_samples` (a pre-existing helper that compared the first `n_top=200` samples vs the rest) was intentionally removed (along with its call) — it assumed a "first 200 = top-uncertainty visalign set" structure from the old N=3000 dataset, which doesn't apply here: the whole `reference_embeddings_vit_dino.pt` training set is ID, and ID-vs-OOD comparison is done via the separate labeled test set in `evaluate_ood_signals`.

Also added: `_log_hypers()`, called every `LOG_EVERY=200` steps from `train()`, prints `prior_lengthscale`, per-layer GP `lengthscale`/`outputscale`, and per-layer mean likelihood `noise` — to track GP/prior hyperparameter evolution during training.

**Status:** 30-step smoke test (`--steps 30 --ckpt-path saved_models/_smoketest.pt`) confirms the full pipeline (train → diagnostics → reconstruction heatmaps → `check_top_uncertainty_samples` → test-set `evaluate_ood_signals`) now runs end-to-end without errors. `saved_models/correlated_prob_embeddings.pt` is the stale pre-fix (collapsed) checkpoint — will be overwritten by the next full run.

### Second issue found via hyperparameter logging — correlated-prior lengthscale runaway (fixed)

A second full retrain (with Fixes A/B/C above) was started and monitored via `_log_hypers`. By step 1600/8000, `prior_lengthscale` had grown 2.0 → 13.0 (still accelerating), while per-layer GP `lengthscale` grew 0.69 → ~1.2 and `outputscale` mildly declined.

**Root cause:** `CorrelatedPrior.kl()`'s `const_term = Q*(-L + log|K|)` strictly decreases as the lengthscale grows, because `K_layers → ones(L,L)` (rank-collapsing) and `log|K|` drops monotonically (verified numerically: `log|K|` goes from -18.8 at `ls=2` to -39.1 as `ls→∞`, for `L=10, jitter=1e-2`). This is a *free* reduction in `kl_z`, independent of data fit. The counter-pressure (`trace_term`, `quad_term` via `K⁻¹`'s eigenvalues, `diag(K⁻¹)` 9→44→90) also saturates at a finite value (because jitter prevents true singularity), so unlike a learnable *diagonal* prior variance (where `1/τ²→∞` as `τ→0` provides an infinite barrier), there's no wall — if the saturated `log|K|` benefit exceeds the saturated trace/quad cost, the optimizer keeps inflating `ls`.

**Consequence if unchecked:** `K_layers → ones(L,L)` means the prior says `z_{n,l} ≈ constant across all layers` for every image — which would flatten `cross_var_mu` (one of the three OOD signals) toward 0 for everyone, destroying ID/OOD separation on that signal and undermining the "trajectory evolves across layers" premise.

**Fix (Fix D):** `CorrelatedPrior.log_lengthscale` changed from `nn.Parameter` to a fixed `register_buffer` (still initialized at `log(2.0)`, i.e. lengthscale=2, but no longer optimized). Verified via 30-step smoke test: `prior_lengthscale` stays exactly `2.000` across training. `_log_hypers`/`run_diagnostics` call sites unchanged (still read `model.prior.log_lengthscale.exp().item()`, which works fine on a buffer).

That second full retrain (the one that showed the runaway, up to step 1600/8000) does not include this fix and should be discarded/restarted once it's stopped.

**Run command (full retrain, not yet re-run with fixes):**
```bash
cd /home/unix/vrameshl/probabilistic-embeddings
source activate prob-emb
python code/correlated_gplvm_run.py --n-inducing 200
```
`--eval-only` re-runs diagnostics + OOD eval from `saved_models/correlated_prob_embeddings.pt` without retraining.

**Next step:** Run the full 8000-step retrain above (~21 min) with the fixed code, then inspect `plots/correlated_gplvm_diagnostics.png` (train-set R²/uncertainty) and `plots/correlated_ood_signals.png` (ID vs OOD separation on the 200-sample labeled test set — the main deliverable).

## Checkpoints

| File | Contents |
|------|---------|
| `prob_embeddings.pt` | Legacy — point-latent run (older, LATENT_DIM=10) |
| `prob_embeddings_amortised.pt` | Amortised run with full model state |
| `image_uncertainties.pt` | Dict of 4 `(N,)` tensors: `trace`, `mean_var`, `entropy`, `max_var` |

## Uncertainty measures (image_uncertainties.pt)

Four per-image scalars, all derived from `var (N, D)`:
- `trace` — `var.sum(dim=1)` — main measure used for ranking
- `mean_var` — `var.mean(dim=1)`
- `entropy` — `0.5 * var.log().sum(dim=1)` (log det of diagonal Gaussian)
- `max_var` — `var.max(dim=1).values`

Per-dim uncertainties are feature-space quantities — cannot be mapped back to pixels.

## Usage

```bash
# Train (default: amortised)
python gplvm_run.py --latent-type amortised

# Eval-only (re-run diagnostics without retraining)
python gplvm_run.py --eval-only --latent-type amortised

# Analyse uncertainty from saved checkpoint
python uncertainty_analysis.py
```

## Environment

```bash
conda env create -f env.yml
```
