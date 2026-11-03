"""
Multi-output GPs over depth on the shared-PCA layer trajectory (ViT only).

Each image's trajectory Y in R^{L x Q} (rows = layers, cols = shared PCA
features) is a multi-output GP over layer index evaluated at the L layers:

  icm_diagB_Q{q}  ICM with diagonal coregionalisation: vec Y ~ N(0, K (x) diag(b))
                  -> one shared depth kernel, independent features (flip-flop MLE).
  lmc_R{r}_Q{q}   LMC: Cov = sum_r K_r (x) B_r + eps I, free-form K_r = L L^T,
                  B_r = L L^T, fitted by L-BFGS on the exact Gaussian likelihood.
                  R=1 is the matrix-normal (sanity check against the closed form).

Score = 0.5 * z^T C^{-1} z (Mahalanobis). AUROC vs ImageNet val. Writes a new
summary CSV only.
"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from trajectory_gaussian_scores import TrajectoryModels, load_layers, EMB_DIR, ARCH_FILE_KEY
from export_kl_scores import _build_datasets
from load_data import get_arch_manifest, get_layer_names
from summarise_kl_scores import auroc

OUT = "/ewsc/ewsc/repu/trajectory_gaussian/lmc_vit_dino_summary.csv"
QS, RS = [10, 20, 50], [1, 2, 3]


def fit_icm_diag(Y, iters=200):
    N, L, Q = Y.shape
    K, b = np.eye(L), np.ones(Q)
    for _ in range(iters):
        Ki = np.linalg.inv(K)
        b = np.einsum("nlq,lm,nmq->q", Y, Ki, Y) / (N * L)
        K_new = np.einsum("nlq,q,nmq->lm", Y, 1 / b, Y) / (N * Q)
        K_new *= L / np.trace(K_new)
        if np.abs(K_new - K).max() < 1e-9:
            K = K_new
            break
        K = K_new
    return np.kron(K, np.diag(b))                       # (LQ, LQ), index l*Q + q


def fit_lmc(Y, R, K0, B0, eps=1e-4, iters=500, seed=0):
    torch.manual_seed(seed)
    N, L, Q = Y.shape
    Z = torch.tensor(Y.reshape(N, -1), dtype=torch.float64)
    S = Z.T @ Z / N
    def chol0(M, scale):
        return torch.linalg.cholesky(torch.tensor(M, dtype=torch.float64) * scale)
    # First term starts at the closed-form matrix-normal; extra terms start small.
    LK = [chol0(K0, 1.0)] + [torch.eye(L, dtype=torch.float64) + 0.1 * torch.randn(L, L, dtype=torch.float64) for _ in range(R - 1)]
    LB = [chol0(B0, 1.0 if R == 1 else 0.8)] + [chol0(B0, 0.2 / (R - 1)) + 0.01 * torch.randn(Q, Q, dtype=torch.float64) for _ in range(R - 1)]
    params = [p.tril().requires_grad_() for p in LK + LB]
    opt = torch.optim.LBFGS(params, max_iter=iters, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)
    eye = torch.eye(L * Q, dtype=torch.float64)

    def cov():
        Ks, Bs = params[:R], params[R:]
        return sum(torch.kron(k.tril() @ k.tril().T, b.tril() @ b.tril().T) for k, b in zip(Ks, Bs)) + eps * eye

    def objective():
        Lc = torch.linalg.cholesky(cov())
        return 2 * Lc.diagonal().log().sum() + torch.cholesky_solve(S, Lc).diagonal().sum()

    def closure():
        opt.zero_grad()
        nll = objective()
        nll.backward()
        return nll
    opt.step(closure)
    with torch.no_grad():
        C = cov()
        nll = objective().item() * N / 2
    return C.numpy(), nll


def main():
    if os.path.exists(OUT):
        raise FileExistsError(OUT)
    arch = "vit_dino"
    tp = get_arch_manifest(arch)["train"]
    ln = get_layer_names(tp)
    train = load_layers(tp, ln)
    tm = TrajectoryModels(train, arch, QS)
    cen = [t - m for t, m in zip(train, tm.means)]

    precs = {}
    for q in QS:
        Y = tm._shared(cen, q)
        precs[f"icm_diagB_Q{q}"] = np.linalg.inv(fit_icm_diag(Y))
        K0, B0 = tm.models[f"mn_learnedK_Q{q}"]
        for r in RS:
            C, nll = fit_lmc(Y, r, K0, B0)
            precs[f"lmc_R{r}_Q{q}"] = np.linalg.inv(C)
            print(f"  fitted lmc R={r} Q={q}: train NLL/image={nll / len(Y):.2f}", flush=True)

    def score(layers):
        c = [t - m for t, m in zip(layers, tm.means)]
        out = {}
        for q in QS:
            z = tm._shared(c, q).reshape(len(c[0]), -1)
            for name, P in precs.items():
                if name.endswith(f"_Q{q}"):
                    out[name] = 0.5 * np.einsum("ni,ij,nj->n", z, P, z, optimize=True)
        return out

    S = {lab: score(load_layers(p, ln)) for lab, p in _build_datasets(ARCH_FILE_KEY[arch], EMB_DIR)
         if os.path.exists(p)}
    idv = S.pop("imagenet_val")
    with open(OUT, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "D_bg", "D_mat", "D_tex", "D_mean", "C_mean", "C_s1", "C_s3", "C_s5"])
        for v in precs:
            D = [auroc(S[d][v], idv[v]) for d in S if d.startswith("imagenetd")]
            Cs = {s: [auroc(S[d][v], idv[v]) for d in S if d.startswith("imagenetc") and d.endswith(f"_s{s}")]
                  for s in (1, 3, 5)}
            Call = sum(Cs.values(), [])
            row = [*D, np.mean(D), np.mean(Call), *(np.mean(Cs[s]) for s in (1, 3, 5))]
            w.writerow([v] + [f"{x:.4f}" for x in row])
            print(f"{v:<16} D={D[0]:.3f}/{D[1]:.3f}/{D[2]:.3f} mean={np.mean(D):.3f} | C mean={np.mean(Call):.3f}", flush=True)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
