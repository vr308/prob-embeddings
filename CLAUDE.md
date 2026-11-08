# RepU — project context

See `README.md` for the method and file map. This file holds working rules.

## Environment

- `conda activate prob-emb` (the base env has no numpy/torch).
- `/ewsc/ewsc/repu/` is shared with Sana (stonekab) and often full; scratch outputs can go to `/local_home/vrameshl/`.
- The home drive (`/home/unix`, 20 GB quota) fills up easily; keep checkpoints and large files off it.

## Rules

- Never overwrite anything in `/ewsc/ewsc/repu/uncertainty_scores*` — write new folders (scripts refuse to overwrite).
- Paper `.tex` files: propose edits in chat; do not modify them unless asked.
- Every model is fitted once on the 1k ImageNet reference set (now the random set), then applied unchanged to val, ImageNet-D/C and VisAlign.
- Embedding protocol must match Sana's: bicubic resize, no Normalize, hooks as in `extract.py`.

## Current numbers (v4: fitted on the first 1,000 of Sana's random reference set; Q = 10; AUROC vs ImageNet val)

| Encoder | IN-D bg / mat / tex | IN-C mean | VisAlign quadrants |
|---|---|---|---|
| ViT-S/16 DINO | .714 / .790 / .871 | .820 | .713 |
| ResNet-50 SimCLR | .708 / .705 / .795 | .669 | .679 |
| ResNet-50 DINO | .746 / .769 / .866 | .782 | .718 |
| AIMv2-L/14 (mean-pooled) | .687 / .774 / .858 | .841 | .682 |

Outputs: /ewsc/ewsc/repu/uncertainty_scores_v4/. Sana's reference embeddings: /ewsc/ewsc/repu/reference_embeddings_{key}_random.pt
(5,000 images, json order; use --n-ref 1000). extract.py reproduces all four encoders exactly (AIMv2 via aim.v2 load_pretrained).

## History

GPLVM variants, exact GP, LMC/ICM ablations and failed VisAlign ambiguity terms
(depth switching, per-layer clusters, half crops) are in git history at commit `5b53a93`.
A full archive of the repo, including GPLVM checkpoints, is in `/local_home/vrameshl/backups/`.
