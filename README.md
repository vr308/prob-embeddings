# RepU: uncertainty from layer trajectories

An image's uncertainty is how unusual its path through the encoder's layers is.

1. Embed the image at L layers of a frozen self-supervised encoder.
2. Put every layer into one shared Q-dimensional coordinate system (GCCA, Q = 10),
   so the image becomes a trajectory matrix Y (L layers x Q coordinates).
3. Fit a matrix-normal distribution, vec(Y) ~ N(0, Sigma (x) K), on 1,000 ImageNet reference images.
   K is the covariance across depth and Sigma the covariance across coordinates
   (equivalently an ICM multi-output Gaussian process over depth). Closed form, no training.
4. Score = negative log-likelihood, 0.5 tr(Sigma^-1 Y^T K^-1 Y). Higher = more uncertain.

For semantically ambiguous images (VisAlign), a second term scores how much the image's
four quadrants disagree with each other, under a within-image matrix-normal fitted on clean images.

Evaluation: AUROC of each shifted set (ImageNet-D, ImageNet-C) against ImageNet val,
and of VisAlign label 1 (AI-generated hybrids) vs label 0 (real photos).

## Code (`code/`)

| File | What it does |
|------|--------------|
| `repu/data.py` | Embedding locations per encoder, dataset list, loading, AUROC (+ bootstrap) |
| `repu/model.py` | GCCA alignment, matrix-normal fit, score: the `RepU` class |
| `repu/quadrant.py` | Quadrant crops and the within-image consistency model |
| `extract.py` | Per-layer embeddings for every encoder: whole images, or quadrants |
| `score.py` | Fit on the reference set; per-image scores and AUROC summary for val, ImageNet-D, ImageNet-C |
| `score_quadrants.py` | Quadrant consistency scores; VisAlign AUROC and an ImageNet-D control |
| `baselines.py` | L2 norm, feature variance and Gaussian log-likelihood baselines on the final embedding |
| `figures/` | Paper figures: class frequency in the top 10%, class over-representation, extreme examples |

Encoders: `vit_dino` (ViT-S/16 DINO), `resnet_simclr` (ResNet-50 SimCLR),
`resnet_dino` (ResNet-50 DINO), `vit_aim` (AIMv2-L/14, mean-pooled tokens).

## Running

```bash
conda activate prob-emb
cd code
python extract.py --arch vit_dino --datasets imagenet_val imagenetd imagenetc --out-dir DIR
python extract.py --arch vit_dino --quadrants --out-dir DIR
python score.py --arch vit_dino --out-dir OUT
python score_quadrants.py --arch vit_dino --out-dir OUT
python baselines.py --arch vit_dino --out-dir OUT/baselines
```

Scripts never overwrite an existing output file.

## Data

Embeddings live under `/ewsc/ewsc/repu/` (paths in `repu/data.py`); images under `/ewsc/ewsc/repu/data/`.
The current deliverable for Sana is `/ewsc/ewsc/repu/uncertainty_scores_v3/`.

## Open items

- Refit both terms on Sana's new random 1k reference set (`/ewsc/ewsc/repu/reference_sets/`).
- Fit the quadrant model on quadrants of the reference images (currently fitted on 1,000 held-out ImageNet-val images).
- `extract.py --arch vit_aim` is not yet verified against Sana's AIMv2 files.

Older work (GPLVM variants, exact GP, LMC, depth-switching and cluster ambiguity terms)
is in git history at commit `5b53a93`.
