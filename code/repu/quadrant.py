"""
Quadrant consistency: the ambiguity term for VisAlign-style images.

Each image is cut into parts (default: four quadrants), each part is resized to
224 x 224 and embedded on its own, giving one trajectory Y_j per part in the GCCA
space of the main RepU model. Deviations from the image's part mean,
D_j = Y_j - mean_j Y_j, are modelled by a within-image matrix-normal
vec(D_j) ~ N(0, Sigma_w (x) K_w), fitted on clean images.
Score = sum_j 0.5 tr(Sigma_w^-1 D_j^T K_w^-1 D_j). Higher = parts disagree more.
With parts = HALVES this equals the old half-crop score up to a constant factor.
"""
import numpy as np

from .model import fit_mn, mn_score

QUADRANTS = ("tl", "tr", "bl", "br")
HALVES = ("top", "bot")


def crop_boxes(w, h):
    """PIL crop boxes (left, upper, right, lower) for every part name."""
    w2, h2 = w // 2, h // 2
    return {"top": (0, 0, w, h2), "bot": (0, h2, w, h),
            "tl": (0, 0, w2, h2), "tr": (w2, 0, w, h2), "bl": (0, h2, w2, h), "br": (w2, h2, w, h)}


class PartConsistency:
    def __init__(self, repu, parts=QUADRANTS):
        self.repu, self.parts = repu, parts

    def deviations(self, part_layers):
        """part_layers: {part: list of (N, D_l) arrays} -> D (m, N, L, Q)."""
        Y = np.stack([self.repu.trajectories(part_layers[p]) for p in self.parts])
        return Y - Y.mean(0, keepdims=True)

    def fit(self, part_layers):
        D = self.deviations(part_layers)
        self.K, self.S = fit_mn(D.reshape(-1, *D.shape[2:]))
        return self

    def score(self, part_layers):
        return sum(mn_score(d, self.K, self.S) for d in self.deviations(part_layers))
