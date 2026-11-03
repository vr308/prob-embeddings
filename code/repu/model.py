"""
The RepU model: a matrix-normal distribution over each image's layer trajectory.

1. Centre every layer on its reference-set mean.
2. GCCA: put all layers into one shared Q-dim coordinate system
   (per-layer PCA to 128, then ridge-regularised MAXVAR multiset CCA).
   An image becomes a trajectory Y in R^{L x Q} (rows = layers, columns = coordinates).
3. Fit vec(Y) ~ N(0, Sigma (x) K) on the reference set by flip-flop maximum likelihood,
   K (L x L) = covariance across depth, Sigma (Q x Q) = covariance across coordinates,
   trace(K) = L. This is the ICM multi-output GP over depth with coregionalisation Sigma.
4. Score = negative log-likelihood up to constants: 0.5 tr(Sigma^-1 Y^T K^-1 Y).
   Higher = more uncertain.
"""
import numpy as np

PRE_DIM = 128      # per-layer PCA dim before GCCA
GCCA_RIDGE = 0.1   # ridge, as a fraction of the mean eigenvalue of X_l^T X_l


def pca_basis(X, q):
    return np.linalg.svd(X, full_matrices=False)[2][:q].T


class GCCA:
    """Maps a list of centred layer arrays (N, D_l) to Y (N, L, q)."""
    def __init__(self, cen, q):
        pre = [pca_basis(c, min(PRE_DIM, c.shape[1])) for c in cen]
        Xs = [c @ p for c, p in zip(cen, pre)]
        invs, M = [], 0
        for X in Xs:
            XtX = X.T @ X
            A = np.linalg.inv(XtX + GCCA_RIDGE * np.trace(XtX) / XtX.shape[0] * np.eye(XtX.shape[0]))
            invs.append(A)
            M = M + X @ A @ X.T
        w, V = np.linalg.eigh(M)
        G = V[:, ::-1][:, :q]
        self.maps = [p @ (A @ X.T @ G) for p, A, X in zip(pre, invs, Xs)]

    def __call__(self, cen):
        return np.stack([c @ m for c, m in zip(cen, self.maps)], 1)


def fit_mn(E, iters=200, ridge=1e-6):
    """Flip-flop MLE for vec(Y) ~ N(0, Sigma (x) K) on E (N, L, Q); trace(K) = L."""
    N, L, Q = E.shape
    K = np.eye(L)
    for _ in range(iters):
        Ki = np.linalg.inv(K)
        S = np.einsum("nlq,lm,nmr->qr", E, Ki, E) / (N * L)
        S += ridge * np.trace(S) / Q * np.eye(Q)
        Si = np.linalg.inv(S)
        K_new = np.einsum("nlq,qr,nmr->lm", E, Si, E) / (N * Q)
        K_new += ridge * np.trace(K_new) / L * np.eye(L)
        K_new *= L / np.trace(K_new)
        done = np.abs(K_new - K).max() < 1e-9
        K = K_new
        if done:
            break
    return K, S


def mn_score(E, K, S):
    """0.5 tr(Sigma^-1 Y^T K^-1 Y) for each Y in E (N, L, Q)."""
    Ki, Si = np.linalg.inv(K), np.linalg.inv(S)
    return 0.5 * np.einsum("nlq,lm,qr,nmr->n", E, Ki, Si, E, optimize=True)


class RepU:
    """Fitted once on the reference set's layer embeddings; scores any image set."""
    def __init__(self, ref_layers, q=10):
        self.means = [t.mean(0) for t in ref_layers]
        cen = [t - m for t, m in zip(ref_layers, self.means)]
        self.gcca = GCCA(cen, q)
        self.K, self.S = fit_mn(self.gcca(cen))

    def trajectories(self, layers):
        return self.gcca([t - m for t, m in zip(layers, self.means)])

    def score(self, layers):
        return mn_score(self.trajectories(layers), self.K, self.S)
