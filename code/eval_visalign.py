"""
VisAlign evaluation: kl, neighbor_cons, attn_entropy across all architectures.

Usage:
    python eval_visalign.py
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/unix/vrameshl/SSL_uncertainty")

from correlated_gplvm_run import CorrelatedGPLVM
from corr_gplvm.signals import (
    kl_per_image_subset, se_kernel_matrix,
    compute_neighbor_consistency, compute_attn_entropy, rank_auc
)

EMB_DIR = "/ewsc/ewsc/repu"

ARCHS = [
    dict(name="resnet_dino",   ckpt="/local_home/vrameshl/prob-emb-checkpoints/correlated_resnet_dino_v4.pt",   emb_key="resnet50_dino"),
    dict(name="resnet_simclr", ckpt="/local_home/vrameshl/prob-emb-checkpoints/correlated_resnet_simclr_v1.pt", emb_key="resnet50_simclr"),
    dict(name="vit_dino",      ckpt="/local_home/vrameshl/prob-emb-checkpoints/correlated_vit_dino_v1.pt",      emb_key="vit_dino"),
]


@torch.no_grad()
def load_embeddings(path, layer_names, proj_Vs, Y_mean, Y_std):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    layers  = [payload["layer_embeddings"][l].float() for l in layer_names]
    labels  = payload.get("labels", None)
    if proj_Vs is not None:
        layers = [(t - t.mean(0, keepdim=True)) @ P if P is not None
                  else (t - t.mean(0, keepdim=True)).float()
                  for t, P in zip(layers, proj_Vs)]
    Y   = torch.stack(layers, dim=1)
    Y_n = (Y - Y_mean) / Y_std
    return Y_n, labels, payload.get("sample_ids", [])


@torch.no_grad()
def encode_mu(model, Y_n, device, chunk=256):
    mus = []
    for s in range(0, Y_n.shape[0], chunk):
        _, mu, _ = model.encoder(Y_n[s:s+chunk].to(device))
        mus.append(mu.cpu())
    return torch.cat(mus)


@torch.no_grad()
def eval_arch(cfg, device):
    name = cfg["name"]
    ckpt = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    hp, layer_names = ckpt["hparams"], ckpt["layer_names"]
    Y_mean, Y_std   = ckpt["Y_mean"], ckpt["Y_std"]
    proj_Vs         = ckpt.get("proj_Vs", None)
    L, D            = Y_mean.shape

    model = CorrelatedGPLVM(
        n=1, data_dim=D, latent_dim=hp["latent_dim"],
        n_inducing=hp["n_inducing"], n_layers=L,
        hidden_dim=hp["hidden_dim"],
        encoder_type=hp.get("encoder_type", "mlp"),
        n_heads=hp.get("n_heads", 4),
        n_attn_layers=hp.get("n_attn_layers", 2),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # VisAlign embeddings — try arch-specific file first
    va_path = f"{EMB_DIR}/reference_embeddings_{cfg['emb_key']}_visalign.pt"
    if not os.path.exists(va_path):
        print(f"  [{name}] no arch-specific visalign embeddings — skipping (need Sana to extract)")
        return

    Y_va, labels, sample_ids = load_embeddings(va_path, layer_names, proj_Vs, Y_mean, Y_std)

    # ID ref embeddings (for neighbor_cons)
    emb_key = cfg["emb_key"]; ref_path = f"{EMB_DIR}/reference_embeddings_{emb_key}_imagenet.pt"
    Y_ref, _, _ = load_embeddings(ref_path, layer_names, proj_Vs, Y_mean, Y_std)

    layer_indices = list(range(L))

    # KL
    mu_va  = encode_mu(model, Y_va,  device)
    ls_va  = []
    for s in range(0, Y_va.shape[0], 256):
        _, _, ls = model.encoder(Y_va[s:s+256].to(device))
        ls_va.append(ls.cpu())
    ls_va = torch.cat(ls_va)

    K_sub    = se_kernel_matrix(list(range(1, L+1)), model.prior.log_lengthscale.cpu(), torch.device("cpu"))
    kl_scores = kl_per_image_subset(mu_va, ls_va, K_sub).numpy()

    # neighbor_cons
    mu_ref   = encode_mu(model, Y_ref, device)
    nc_scores = compute_neighbor_consistency(mu_va, mu_ref, layer_indices, K=10)

    # attn_entropy
    ae_scores = compute_attn_entropy(model, Y_va, chunk=256)

    # Labels: folder 0 = ID, folder 1 = OOD
    if labels is not None:
        label_arr = np.array(labels)
    else:
        label_arr = np.array([1 if ('/1/' in sid) else 0 for sid in sample_ids])

    id_m  = label_arr == 0
    ood_m = label_arr == 1

    def auc(s): return rank_auc(s[ood_m], s[id_m])

    print(f"\n{'='*55}")
    print(f"  {name.upper()}  —  VisAlign  (ID={id_m.sum()}, OOD={ood_m.sum()})")
    print(f"{'='*55}")
    print(f"  {'Signal':<18} {'ID mean':>10} {'OOD mean':>10} {'AUROC':>7}")
    print(f"  {'-'*47}")
    print(f"  {'kl':<18} {kl_scores[id_m].mean():>10.4f} {kl_scores[ood_m].mean():>10.4f} {auc(kl_scores):>7.3f}")
    print(f"  {'neighbor_cons':<18} {nc_scores[id_m].mean():>10.4f} {nc_scores[ood_m].mean():>10.4f} {auc(nc_scores):>7.3f}")
    if ae_scores is not None:
        print(f"  {'attn_entropy':<18} {ae_scores[id_m].mean():>10.4f} {ae_scores[ood_m].mean():>10.4f} {auc(ae_scores):>7.3f}")
    else:
        print(f"  attn_entropy       N/A (MLP encoder)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    for arch in ARCHS:
        try:
            eval_arch(arch, device)
        except Exception as e:
            import traceback
            print(f"\n[{arch['name']}] ERROR: {e}")
            traceback.print_exc()
    print("\nDone.")


if __name__ == "__main__":
    main()
