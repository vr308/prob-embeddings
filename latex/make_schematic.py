"""Generate model schematic for the Correlated-Layer GPLVM."""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.size": 10,
})

fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.2)
ax.axis("off")

# ── Column x-centres ──────────────────────────────────────────────────────────
XE  = 1.4    # layer embedding  y_{nl}
XF  = 3.4    # encoder  φ_ψ  (single tall block)
XZ  = 5.4    # latent   z_{nl}
XG  = 7.5    # sparse GP_l
XO  = 9.5    # output   y_{nld}
XZU = 11.4   # Z^u   (shared, outside n-plate)
XUL = 12.4   # U_l   (per-layer, outside n-plate)

# ── Row y-centres ─────────────────────────────────────────────────────────────
YL   = [4.5, 3.2, 1.9]    # layers 1, 2, L
YDOT = 2.55
BW, BH = 1.1, 0.58

# ── Colours ───────────────────────────────────────────────────────────────────
C_OBS  = "#AED6F1"   # observed — light blue
C_LAT  = "#FAD7A0"   # latent   — peach
C_GP   = "#A9DFBF"   # GP       — mint
C_ENC  = "#F2F3F4"   # encoder  — light grey
C_IND  = "#D7BDE2"   # inducing — lavender
C_EDGE = "#5D6D7E"


# ── Helpers ───────────────────────────────────────────────────────────────────
def box(x, y, w, h, color, text, fontsize=9.5, text_color="black",
        linestyle="-", alpha=1.0, subtext=None):
    rect = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.07",
        facecolor=color, edgecolor=C_EDGE, linewidth=0.9,
        linestyle=linestyle, alpha=alpha, zorder=3,
    )
    ax.add_patch(rect)
    dy = 0.08 if subtext else 0
    ax.text(x, y + dy, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, zorder=4,
            math_fontfamily="cm")
    if subtext:
        ax.text(x, y - 0.17, subtext, ha="center", va="center",
                fontsize=6.5, color="#6C757D", zorder=4,
                math_fontfamily="cm")


def arr(x1, y1, x2, y2, dashed=False, color="#4A4A4A", lw=1.0, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>", color=color, lw=lw,
                    mutation_scale=9,
                    linestyle="--" if dashed else "-",
                    connectionstyle=f"arc3,rad={rad}"),
                zorder=2)


# ── Layer embedding boxes ─────────────────────────────────────────────────────
for y, lbl in zip(YL, ["1", "2", "L"]):
    box(XE, y, BW, BH, C_OBS,
        rf"$\mathbf{{y}}_{{n{lbl}}} \!\in\! \mathbb{{R}}^D$", fontsize=8.5)

# ── Single tall encoder block ─────────────────────────────────────────────────
enc_w = 1.1
enc_h = YL[0] - YL[-1] + BH + 0.7
enc_yc = (YL[0] + YL[-1]) / 2

enc_rect = FancyBboxPatch(
    (XF - enc_w / 2, enc_yc - enc_h / 2), enc_w, enc_h,
    boxstyle="round,pad=0.07",
    facecolor=C_ENC, edgecolor=C_EDGE, linewidth=1.1, zorder=3,
)
ax.add_patch(enc_rect)
ax.text(XF, enc_yc + 0.22, r"$\varphi_\psi$",
        ha="center", va="center", fontsize=13, zorder=4, math_fontfamily="cm")
ax.text(XF, enc_yc - 0.22,
        r"$\mathbb{R}^D \!\to\! \mathbb{R}^{2Q}$",
        ha="center", va="center", fontsize=7.5, color="#5D6D7E",
        zorder=4, math_fontfamily="cm")
ax.text(XF, enc_yc - 0.52,
        "(shared weights)",
        ha="center", va="center", fontsize=6.5, color="#7F8C8D",
        style="italic", zorder=4)

# ── Latent boxes  (inside correlated prior band) ──────────────────────────────
for y, lbl in zip(YL, ["1", "2", "L"]):
    box(XZ, y, BW, BH, C_LAT,
        rf"$\mathbf{{z}}_{{n{lbl}}} \!\in\! \mathbb{{R}}^Q$", fontsize=8.5)

# ── Separate GP boxes, one per layer, each with own θ_l ──────────────────────
for y, lbl in zip(YL, ["1", "2", "L"]):
    box(XG, y, BW * 1.05, BH, C_GP,
        rf"$\mathrm{{GP}}_{lbl}$", fontsize=10,
        subtext=rf"$\theta_{lbl},\,\sigma^2_{lbl}$")

# ── Output embedding boxes ────────────────────────────────────────────────────
for y, lbl in zip(YL, ["1", "2", "L"]):
    box(XO, y, BW * 0.85, BH, C_OBS,
        rf"$y_{{n{lbl}d}}$", fontsize=9.5)

# ── Vertical dots ─────────────────────────────────────────────────────────────
for x in [XE, XZ, XG, XO]:
    ax.text(x, YDOT, r"$\vdots$", ha="center", va="center",
            fontsize=12, color="#7F8C8D")
# dots on encoder sides only (encoder block is continuous)
for x in [XF - enc_w / 2 - 0.3, XF + enc_w / 2 + 0.3]:
    ax.text(x, YDOT, r"$\vdots$", ha="center", va="center",
            fontsize=12, color="#7F8C8D")

# ── Inference arrows: each embedding → encoder → each latent ─────────────────
for y in YL:
    arr(XE + BW / 2, y, XF - enc_w / 2, y,
        dashed=True, color="#7F8C8D", lw=0.9)
    arr(XF + enc_w / 2, y, XZ - BW / 2, y,
        dashed=True, color="#7F8C8D", lw=0.9)

# ── Generative arrows: latent → GP → output ───────────────────────────────────
for y in YL:
    arr(XZ + BW / 2, y, XG - BW * 1.05 / 2, y)
    arr(XG + BW * 1.05 / 2, y, XO - BW * 0.85 / 2, y)

# ── Shared inducing locations Z^u (outside n-plate, one block) ───────────────
YZU = 5.5
box(XZU, YZU, BW * 0.9, BH * 0.75, C_IND,
    r"$\mathbf{Z}^u \!\in\! \mathbb{R}^{M \times Q}$", fontsize=7.5)
ax.text(XZU, YZU + 0.52, "shared across layers",
        ha="center", va="bottom", fontsize=6.5, color="#7F8C8D", style="italic")

for y in YL:
    arr(XZU - BW * 0.9 / 2, YZU - BH * 0.75 / 2,
        XG + BW * 1.05 / 2, y,
        color="#9B59B6", lw=0.8, rad=-0.15)

# ── Per-layer inducing outputs U_l (outside n-plate, one per layer) ───────────
for y, lbl in zip(YL, ["1", "2", "L"]):
    box(XUL, y, BW * 0.82, BH * 0.72, C_IND,
        rf"$\mathbf{{U}}_{lbl} \!\in\! \mathbb{{R}}^{{D \times M}}$",
        fontsize=7.0)
    arr(XUL - BW * 0.82 / 2, y, XG + BW * 1.05 / 2, y,
        color="#9B59B6", lw=0.8)

ax.text(XUL, YL[0] + BH * 0.72 / 2 + 0.12,
        "per-layer variational dist.",
        ha="center", va="bottom", fontsize=6.5, color="#7F8C8D", style="italic")

# ── Correlated prior band behind latent column ────────────────────────────────
band_pad = 0.38
band = mpatches.FancyBboxPatch(
    (XZ - BW / 2 - 0.1, YL[-1] - BH / 2 - band_pad),
    BW + 0.2,
    YL[0] - YL[-1] + BH + 2 * band_pad,
    boxstyle="round,pad=0.0",
    facecolor="#EBF5FB", edgecolor="#2E86C1", linewidth=1.3,
    linestyle="--", zorder=1,
)
ax.add_patch(band)
ax.text(XZ, YL[0] + BH / 2 + band_pad,
        r"$p(\mathbf{Z})\sim\mathcal{N}(\mathbf{0},\mathbf{K})$   "
        r"[coupled across $l$, not factorised]",
        ha="center", va="bottom", fontsize=8, color="#1A5276",
        math_fontfamily="cm")

# ── n-plate ───────────────────────────────────────────────────────────────────
pp = 0.28
nx0 = XE - BW / 2 - pp
nx1 = XO + BW * 0.85 / 2 + pp
ny0 = YL[-1] - BH / 2 - pp - 0.5
ny1 = YL[0] + BH / 2 + pp + 0.15
ax.add_patch(mpatches.FancyBboxPatch(
    (nx0, ny0), nx1 - nx0, ny1 - ny0,
    boxstyle="round,pad=0.0",
    facecolor="none", edgecolor="#AAB7B8", linewidth=1.0,
    linestyle=(0, (6, 3)), zorder=1,
))
ax.text(nx0 + 0.07, ny1 - 0.05, r"$n \in [N]$",
        ha="left", va="top", fontsize=7.5, color="#7F8C8D")

# ── d-plate ───────────────────────────────────────────────────────────────────
dp = 0.16
dx0 = XG - BW * 1.05 / 2 - dp
dx1 = XO + BW * 0.85 / 2 + dp
dy0 = YL[-1] - BH / 2 - dp - 0.28
dy1 = YL[0] + BH / 2 + dp
ax.add_patch(mpatches.FancyBboxPatch(
    (dx0, dy0), dx1 - dx0, dy1 - dy0,
    boxstyle="round,pad=0.0",
    facecolor="none", edgecolor="#AAB7B8", linewidth=0.8, zorder=1,
))
ax.text(dx1 - 0.05, dy0 + 0.05, r"$d \in [D]$",
        ha="right", va="bottom", fontsize=7, color="#7F8C8D")

# ── Column headers ────────────────────────────────────────────────────────────
hy = ny1 + 0.18
for x, txt in [
    (XE,  "Layer embedding"),
    (XF,  "Encoder"),
    (XZ,  "Latent position"),
    (XG,  "Sparse GP"),
    (XO,  "Predicted\nembedding"),
]:
    ax.text(x, hy, txt, ha="center", va="bottom",
            fontsize=8, color="#2C3E50", fontweight="bold")

# ── Legend ────────────────────────────────────────────────────────────────────
lx = nx0 + 0.05
ly = ny0 - 0.18
swatch, gap, step = 0.22, 0.07, 2.1

items = [
    (C_OBS, "Observed embedding"),
    (C_LAT, "Latent variable"),
    (C_GP,  r"Sparse GP$_l$ (own $\theta_l$)"),
    (C_ENC, "Shared encoder"),
    (C_IND, r"Inducing ($\mathbf{Z}^u$ shared; $\mathbf{U}_l$ per layer)"),
]
for i, (color, label) in enumerate(items):
    xi = lx + i * step
    ax.add_patch(FancyBboxPatch(
        (xi, ly - swatch / 2), swatch, swatch,
        boxstyle="round,pad=0.03",
        facecolor=color, edgecolor=C_EDGE, linewidth=0.6, zorder=3))
    ax.text(xi + swatch + gap, ly, label,
            va="center", fontsize=6.8, color="#4A4A4A",
            math_fontfamily="cm")

ly2 = ly - 0.38
ax.annotate("", xy=(lx + 0.7, ly2), xytext=(lx + 0.1, ly2),
            arrowprops=dict(arrowstyle="-|>", color="#7F8C8D",
                           lw=0.9, mutation_scale=7, linestyle="--"))
ax.text(lx + 0.8, ly2, "inference path  (encoder → latent)",
        va="center", fontsize=6.8, color="#7F8C8D")

ax.annotate("", xy=(lx + 5.3, ly2), xytext=(lx + 4.7, ly2),
            arrowprops=dict(arrowstyle="-|>", color="#4A4A4A",
                           lw=0.9, mutation_scale=7))
ax.text(lx + 5.4, ly2, "generative path  (latent → GP → output)",
        va="center", fontsize=6.8, color="#4A4A4A")

plt.tight_layout(pad=0.2)
plt.savefig("model_schematic.pdf", bbox_inches="tight", dpi=200)
plt.savefig("model_schematic.png", bbox_inches="tight", dpi=200)
print("Saved model_schematic.pdf and model_schematic.png")
