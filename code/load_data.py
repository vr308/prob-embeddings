import torch

_BASE = "/ewsc/ewsc/repu/reference_embeddings_vit_dino"

TRAIN_DATA_PATH = f"{_BASE}_imagenet.pt"        # N=1000, ID, no labels
TEST_DATA_PATH  = f"{_BASE}_visalign.pt"         # N=200,  binary 0/1 labels

# Additional OOD-only test sets (all samples are OOD; multi-class labels = subtype)
OOD_IMAGENETD_BACKGROUND = f"{_BASE}_imagenetd_background.pt"   # N=3145
OOD_IMAGENETD_MATERIAL   = f"{_BASE}_imagenetd_material.pt"     # N=573
OOD_IMAGENETD_TEXTURE    = f"{_BASE}_imagenetd_texture.pt"      # N=498

# Per-architecture file manifest.
# train_path  : ID imagenet embeddings (N=1000)
# test_path   : visalign embeddings with 0/1 labels (N=200)
# ood_paths   : ImageNet-D OOD sets — only available for vit_dino
_ARCH_MANIFEST = {
    "vit_dino": {
        "train": "/ewsc/ewsc/repu/reference_embeddings_vit_dino_imagenet.pt",
        "test":  "/ewsc/ewsc/repu/reference_embeddings_vit_dino_visalign.pt",
        "ood": {
            "imagenetd_background": "/ewsc/ewsc/repu/reference_embeddings_vit_dino_imagenetd_background.pt",
            "imagenetd_material":   "/ewsc/ewsc/repu/reference_embeddings_vit_dino_imagenetd_material.pt",
            "imagenetd_texture":    "/ewsc/ewsc/repu/reference_embeddings_vit_dino_imagenetd_texture.pt",
            **{
                f"imagenetc_{c}_s{s}":
                    f"/ewsc/ewsc/repu/reference_embeddings_vit_dino_imagenetc_{c}_s{s}.pt"
                for c in [
                    "brightness", "contrast", "defocus_blur", "elastic_transform",
                    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
                    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
                    "snow", "zoom_blur",
                ]
                for s in [1, 3, 5]
            },
        },
    },
    "resnet_dino": {
        "train": "/ewsc/ewsc/repu/reference_embeddings_resnet50_dino.pt",
        "test":  "/ewsc/ewsc/repu/reference_embeddings_resnet50_dino_test.pt",
        "ood": {
            "imagenetd_background": "/ewsc/ewsc/repu/reference_embeddings_resnet50_dino_imagenetd_background.pt",
            "imagenetd_material":   "/ewsc/ewsc/repu/reference_embeddings_resnet50_dino_imagenetd_material.pt",
            "imagenetd_texture":    "/ewsc/ewsc/repu/reference_embeddings_resnet50_dino_imagenetd_texture.pt",
            **{
                f"imagenetc_{c}_s{s}":
                    f"/ewsc/ewsc/repu/reference_embeddings_resnet50_dino_imagenetc_{c}_s{s}.pt"
                for c in [
                    "brightness", "contrast", "defocus_blur", "elastic_transform",
                    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
                    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
                    "snow", "zoom_blur",
                ]
                for s in [1, 3, 5]
            },
        },
    },
    "resnet_simclr": {
        "train": "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr.pt",
        "test":  "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr_test.pt",
        "ood": {
            "imagenetd_background": "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr_imagenetd_background.pt",
            "imagenetd_material":   "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr_imagenetd_material.pt",
            "imagenetd_texture":    "/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr_imagenetd_texture.pt",
            **{
                f"imagenetc_{c}_s{s}":
                    f"/ewsc/ewsc/repu/reference_embeddings_resnet50_simclr_imagenetc_{c}_s{s}.pt"
                for c in [
                    "brightness", "contrast", "defocus_blur", "elastic_transform",
                    "fog", "frost", "gaussian_noise", "glass_blur", "impulse_noise",
                    "jpeg_compression", "motion_blur", "pixelate", "shot_noise",
                    "snow", "zoom_blur",
                ]
                for s in [1, 3, 5]
            },
        },
    },
    "vit_aim": {
        "train": "/ewsc/ewsc/repu/reference_embeddings_vit_aim.pt",
        "test":  "/ewsc/ewsc/repu/reference_embeddings_vit_aim_test_L22.pt",
        "ood":   {},
    },
}

# Target projected dim for architectures with non-uniform layer dims (e.g. ResNet)
ARCH_TARGET_DIM = {
    "vit_dino":      None,   # uniform 384 — no projection needed
    "resnet_dino":   256,    # layers: 256→512→1024→2048
    "resnet_simclr": 256,    # layers: 512→1024→1024→2048
    "vit_aim":       256,    # uniform 1024 → PCA to 256
}


def get_arch_manifest(arch="vit_dino"):
    """Return the file manifest dict for an architecture."""
    if arch not in _ARCH_MANIFEST:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {list(_ARCH_MANIFEST)}")
    return _ARCH_MANIFEST[arch]


def _numeric_layer_sort_key(name):
    """Sort 'l1', 'l2', ..., 'l22' in numeric rather than alphabetical order."""
    try:
        return int(name.lstrip("l"))
    except ValueError:
        return name


def get_layer_names(path):
    """Read layer keys from a .pt file in numeric layer order."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return sorted(payload["layer_embeddings"].keys(), key=_numeric_layer_sort_key)


def _project_to_common_dim(tensors, target_dim):
    """
    Project a list of (N, D_l) tensors to a common target_dim via PCA (SVD).
    Returns (N, target_dim) tensors. Used when layer dims vary (e.g. ResNet).
    Projections are computed independently per layer.
    """
    projected = []
    for t in tensors:
        if t.shape[1] == target_dim:
            projected.append(t)
        else:
            # Zero-mean then project with top-target_dim right singular vectors
            t_c = t - t.mean(dim=0, keepdim=True)
            _, _, Vt = torch.linalg.svd(t_c, full_matrices=False)
            P = Vt[:target_dim].T          # (D_l, target_dim)
            projected.append(t_c @ P)
        projected[-1] = projected[-1].float()
    return projected


def load_raw(path, layer_names, target_dim=None):
    """Stack layer embeddings from a .pt file without normalising.

    If target_dim is given and layer dims vary, each layer is PCA-projected
    to target_dim before stacking.

    Returns:
        Y      : (N, L, D) float tensor  — D = target_dim if projected
        labels : (N,) int tensor if the file has a "labels" key, else None
        proj_Vs: list of (D_l, target_dim) projection matrices, or None
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    layers  = [payload["layer_embeddings"][l].float() for l in layer_names]
    dims    = [t.shape[1] for t in layers]

    proj_Vs = None
    if target_dim is not None and len(set(dims)) > 1:
        # Non-uniform dims — project each layer independently
        layers  = _project_to_common_dim(layers, target_dim)
    elif target_dim is not None and dims[0] != target_dim:
        # Uniform dims but not matching target — project all together
        layers  = _project_to_common_dim(layers, target_dim)

    Y      = torch.stack(layers, dim=1)    # (N, L, D)
    labels = payload.get("labels", None)
    return Y, labels


def load_raw_with_proj(path, layer_names, target_dim):
    """
    Like load_raw with target_dim, but also returns per-layer PCA matrices
    so the same projection can be applied to OOD/test sets.

    Returns:
        Y       : (N, L, target_dim)
        labels  : (N,) or None
        proj_Vs : list of L tensors, each (D_l, target_dim), or None if uniform
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    layers  = [payload["layer_embeddings"][l].float() for l in layer_names]
    dims    = [t.shape[1] for t in layers]

    proj_Vs = None
    if len(set(dims)) > 1 or dims[0] != target_dim:
        proj_Vs = []
        projected = []
        for t in layers:
            t_c  = t - t.mean(dim=0, keepdim=True)
            _, _, Vt = torch.linalg.svd(t_c, full_matrices=False)
            P    = Vt[:target_dim].T        # (D_l, target_dim)
            proj_Vs.append(P)
            projected.append(t_c @ P)
        layers = [x.float() for x in projected]

    Y      = torch.stack(layers, dim=1)
    labels = payload.get("labels", None)
    return Y, labels, proj_Vs


def apply_proj(path, layer_names, proj_Vs):
    """
    Load embeddings from path and apply pre-computed PCA projections.
    Use this for OOD/test sets when train projections were computed with
    load_raw_with_proj.

    proj_Vs: list of L tensors (D_l, target_dim), or None (no projection)
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    layers  = [payload["layer_embeddings"][l].float() for l in layer_names]

    if proj_Vs is not None:
        layers = [(t - t.mean(dim=0, keepdim=True)) @ P
                  for t, P in zip(layers, proj_Vs)]

    Y      = torch.stack(layers, dim=1).float()
    labels = payload.get("labels", None)
    return Y, labels


def load_train(path, layer_names, target_dim=None):
    """Load and z-normalise the ID training embeddings.

    Returns:
        Y       : (N, L, D) raw embeddings  (D=target_dim if projected)
        Y_mean  : (L, D)
        Y_std   : (L, D)
        Y_norm  : (N, L, D) normalised
        proj_Vs : per-layer PCA matrices, or None
    """
    Y, _, proj_Vs = load_raw_with_proj(path, layer_names, target_dim) \
        if target_dim is not None \
        else (*load_raw(path, layer_names), None)

    Y_mean = Y.mean(dim=0)
    Y_std  = Y.std(dim=0).clamp(min=1e-6)
    Y_norm = (Y - Y_mean) / Y_std
    return Y, Y_mean, Y_std, Y_norm, proj_Vs


def load_test(path, layer_names, Y_mean, Y_std, proj_Vs=None):
    """Load and z-normalise a labeled test set using train statistics."""
    if proj_Vs is not None:
        Y, labels = apply_proj(path, layer_names, proj_Vs)
    else:
        Y, labels = load_raw(path, layer_names)[:2]
    Y_norm = (Y - Y_mean) / Y_std
    return Y, Y_norm, labels


def load_ood_set(path, layer_names, Y_mean, Y_std, proj_Vs=None):
    """Load an OOD set, normalise, assign label=1 to all."""
    if proj_Vs is not None:
        Y, _ = apply_proj(path, layer_names, proj_Vs)
    else:
        Y, _ = load_raw(path, layer_names)[:2]
    Y_norm = (Y - Y_mean) / Y_std
    labels = torch.ones(len(Y), dtype=torch.long)
    return Y, Y_norm, labels
