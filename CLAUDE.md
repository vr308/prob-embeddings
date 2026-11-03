# RepU — project context

See `README.md` for the method and file map. This file holds working rules.

## Environment

- `conda activate prob-emb` (the base env has no numpy/torch).
- `/ewsc/ewsc/repu/` is shared with Sana (stonekab) and often full; scratch outputs can go to `/local_home/vrameshl/`.
- The home drive (`/home/unix`, 20 GB quota) fills up easily; keep checkpoints and large files off it.

## Rules

- Never overwrite anything in `/ewsc/ewsc/repu/uncertainty_scores*` — write new folders (scripts refuse to overwrite).
- Paper `.tex` files: propose edits in chat; do not modify them unless asked.
- Every model is fitted once on the 1k ImageNet reference set, then applied unchanged to val, ImageNet-D/C and VisAlign.
- Embedding protocol must match Sana's: bicubic resize, no Normalize, hooks as in `extract.py`.

## Current numbers (Q = 10, AUROC vs ImageNet val)

| Encoder | IN-D bg / mat / tex | IN-C mean | VisAlign quadrants |
|---|---|---|---|
| ViT-S/16 DINO | .634 / .760 / .856 | .830 | .703 |
| ResNet-50 SimCLR | .660 / .704 / .800 | .714 | .724 |
| ResNet-50 DINO | .631 / .718 / .860 | .790 | .732 |
| AIMv2-L/14 (mean-pooled) | .606 / .742 / .821 | .863 | — |

The quadrant model is currently fitted on 1,000 held-out ImageNet-val images, not the reference set.

## History

GPLVM variants, exact GP, LMC/ICM ablations and failed VisAlign ambiguity terms
(depth switching, per-layer clusters, half crops) are in git history at commit `5b53a93`.
A full archive of the repo, including GPLVM checkpoints, is in `/local_home/vrameshl/backups/`.
