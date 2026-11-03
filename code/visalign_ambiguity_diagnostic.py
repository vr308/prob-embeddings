"""
Diagnostic: is VisAlign's label-1 (generated hybrid animals) signal "ambiguity
between clusters" rather than "far from the data"?

For each backbone, in the GCCA space of the main method (Q = 10, fitted on the 1k
reference set):
  gmm_last_K{k}   entropy of Gaussian-mixture responsibilities, last layer coords
  gmm_traj_K{k}   same on the whole L x Q trajectory (diagonal covariances)
  (mixtures fitted on 20k ImageNet-val images, no labels)
Diagnostic only (uses ImageNet labels):
  knn_class_entropy  entropy of ImageNet classes among the 50 nearest val
                     neighbours (cosine, raw last hooked layer)
AUROC: VisAlign label 1 vs label 0. Prints only; writes nothing.
"""
import os
import sys

import numpy as np
import torch
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(__file__))
from aligned_trajectory_scores import Aligner
from trajectory_gaussian_scores import load_layers, EMB_DIR, ARCH_FILE_KEY
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

N_FIT = 20000


def entropy(p):
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log(p)).sum(1)


for arch in ["vit_dino", "resnet_simclr", "resnet_dino"]:
    m = get_arch_manifest(arch)
    ln = get_layer_names(m["train"])
    train = load_layers(m["train"], ln)
    means = [t.mean(0) for t in train]
    al = Aligner("gcca", [t - mu for t, mu in zip(train, means)], 10)

    vpath = f"{EMB_DIR}/reference_embeddings_{ARCH_FILE_KEY[arch]}_imagenet_val.pt"
    vp = torch.load(vpath, map_location="cpu", weights_only=False)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(vp["sample_ids"]), N_FIT, replace=False))
    val_layers = [vp["layer_embeddings"][l][idx].double().numpy() for l in ln]
    val_cls = np.array([p.split("/")[-2] for p in vp["sample_ids"]])[idx]
    del vp
    Yv = al([t - mu for t, mu in zip(val_layers, means)])

    tp = torch.load(m["test"], map_location="cpu", weights_only=False)
    lab = tp["labels"].numpy()
    te_layers = [tp["layer_embeddings"][l].double().numpy() for l in ln]
    Yt = al([t - mu for t, mu in zip(te_layers, means)])
    y1, y0 = lab == 1, lab == 0

    res = []
    for k in (20, 50, 100):
        g = GaussianMixture(k, covariance_type="full", random_state=0, max_iter=300).fit(Yv[:, -1])
        res.append((f"gmm_last_K{k}", entropy(g.predict_proba(Yt[:, -1]))))
        g = GaussianMixture(k, covariance_type="diag", random_state=0, max_iter=300).fit(Yv.reshape(len(Yv), -1))
        res.append((f"gmm_traj_K{k}", entropy(g.predict_proba(Yt.reshape(len(Yt), -1)))))

    V = val_layers[-1] / np.linalg.norm(val_layers[-1], axis=1, keepdims=True)
    T = te_layers[-1] / np.linalg.norm(te_layers[-1], axis=1, keepdims=True)
    nn = np.argsort(-(T @ V.T), axis=1)[:, :50]
    ent = []
    for row in nn:
        _, c = np.unique(val_cls[row], return_counts=True)
        ent.append(entropy((c / c.sum())[None])[0])
    res.append(("knn_class_entropy (uses labels)", np.array(ent)))

    print(f"\n{arch}")
    for name, s in res:
        print(f"  {name:<34} VisAlign AUROC = {auroc(s[y1], s[y0]):.3f}", flush=True)
