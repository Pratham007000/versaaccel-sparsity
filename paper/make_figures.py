"""Figures for the VLSI-TSA short paper. Reads results/tile_shape.csv only.

  fig_layers.pdf  per-layer speedup over a 16x16 tile (held-out skip cycles, 256 PEs) of the best
                  activation-narrow shape (4x64 / 8x32) and the best weight-narrow shape
                  (64x4 / 32x8), for 90%-pruned ResNet-50 and BERT-base.

Usage: .venv/bin/python paper/make_figures.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
ACT, WGT = "#257de0", "#f47230"          # categorical slots 1-2 (validated; orange is direct-labelled)
NOMETA = {"Creator": None, "Producer": None, "CreationDate": None}   # double-blind: no tool or time-zone stamp

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

d = pd.read_csv(os.path.join(ROOT, "results", "tile_shape.csv"))
d = d[(d.variant == "original") & (d.kind == "virtual")]


def per_layer(model):
    x = d[d.model == model]
    order = list(dict.fromkeys(x.layer))
    x = x.set_index(["layer", "NR", "NC"]).skip
    sq = x.xs((16, 16), level=("NR", "NC")).reindex(order)
    act = pd.concat([x.xs(s, level=("NR", "NC")) for s in ((4, 64), (8, 32))], axis=1).min(axis=1).reindex(order)
    wgt = pd.concat([x.xs(s, level=("NR", "NC")) for s in ((64, 4), (32, 8))], axis=1).min(axis=1).reindex(order)
    return (sq / act).values, (sq / wgt).values


fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.35), sharey=True)
for ax, (model, title) in zip(axes, [("resnet50_pruned90", "ResNet-50, 90% pruned (54 layers)"),
                                     ("bert_pruned90", "BERT-base, 90% pruned (73 layers)")]):
    a, w = per_layer(model)
    i = range(1, len(a) + 1)
    ax.axhline(1.0, color="#9c9c9c", lw=0.6, zorder=1)
    ax.plot(i, a, ls="-", lw=0.8, marker="o", ms=1.8, mfc=ACT, mec="white", mew=0.3, color=ACT, zorder=3)
    ax.plot(i, w, ls="-", lw=0.8, marker="^", ms=2.2, mfc=WGT, mec="white", mew=0.3, color=WGT, zorder=3)
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.5, 1, 2, 4])
    ax.set_yticklabels(["0.5", "1", "2", "4"])
    ax.set_xlim(0, len(a) + 1)
    ax.set_title(title, fontsize=7, pad=2, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.4, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, pad=1.5)
axes[1].set_xlabel("Layer (network order)", labelpad=1)
fig.text(0.005, 0.5, "Speedup over 16×16 tile", rotation=90, va="center")
h = [plt.Line2D([], [], ls="-", lw=0.8, marker="o", ms=2.4, mfc=ACT, mec="white", color=ACT),
     plt.Line2D([], [], ls="-", lw=0.8, marker="^", ms=2.8, mfc=WGT, mec="white", color=WGT)]
axes[0].legend(h, ["narrow edge on activations (4×64, 8×32)", "narrow edge on weights (64×4, 32×8)"],
               loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.1, fontsize=6)
fig.tight_layout(pad=0.2, h_pad=0.4, rect=(0.03, 0, 1, 1))
fig.savefig(os.path.join(OUT, "fig_layers.pdf"), metadata=NOMETA)
fig.savefig(os.path.join(OUT, "fig_layers.png"), dpi=220)
print("wrote paper/fig_layers.pdf")


# ---------------------------------------------------------------- fig_skip: the mechanism
# One 24-step x 16-column slice of 90%-pruned weights. A step k can be skipped only if every
# weight on the tile's weight edge is zero at k. 16x16 tile: one 16-wide edge. 64x4 tile: four
# 4-wide edges over the same 16 columns. Illustrative: zeros drawn i.i.d. at 90%.
import numpy as np
from matplotlib.patches import Rectangle

K, C, SPARS = 24, 16, 0.90
Z = np.random.default_rng(7).random((K, C)) < SPARS          # True = zero weight
NZ, ZC, SK, SKF = "#3a3a3a", "#e6e6e6", WGT, "#f9c7a6"          # non-zero, zero, skipped step

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8))
for ax, W, title in [(axes[0], 16, "16×16: one 16-wide edge"),
                     (axes[1], 4, "64×4: four 4-wide edges")]:
    gap = 0.0 if W == 16 else 0.6
    issued = 0
    for g in range(C // W):
        x0 = g * (W + gap)
        blk = Z[:, g * W:(g + 1) * W]
        for k in range(K):
            allz = blk[k].all()
            issued += not allz
            if allz:
                ax.add_patch(Rectangle((x0 + 0.02, k + 0.02), W - 0.04, 0.86, facecolor="none",
                                       edgecolor=SK, lw=0.7, zorder=3))
            for c in range(W):
                ax.add_patch(Rectangle((x0 + c + 0.08, k + 0.08), 0.84, 0.74,
                                       facecolor=(SKF if allz else ZC) if blk[k, c] else NZ,
                                       lw=0, zorder=2))
    n_t = C // W
    ax.set_xlim(-0.4, C + gap * (n_t - 1) + 0.4)
    ax.set_ylim(K + 0.2, -0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7, pad=2)
    # same 64x16 block of outputs: four 16x16 tiles in turn, or four 64x4 tiles side by side
    cyc = 4 * issued if W == 16 else issued
    ax.text(0.5, -0.06, f"{cyc} steps" if W == 4 else
            f"4 tiles × {issued} steps = {cyc} steps",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, fontweight="bold")
axes[0].text(-1.0, K / 2, "step k", rotation=90, ha="right", va="center", fontsize=7)
h = [Rectangle((0, 0), 1, 1, facecolor=NZ), Rectangle((0, 0), 1, 1, facecolor=ZC),
     Rectangle((0, 0), 1, 1, facecolor=SKF, edgecolor=SK, lw=0.7)]
fig.legend(h, ["non-zero weight", "zero weight", "skipped step"], loc="lower center",
           ncol=3, frameon=False, fontsize=6.8, handlelength=1.0, handletextpad=0.3, columnspacing=0.8,
           bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(pad=0.15, w_pad=0.6, rect=(0.02, 0.11, 1, 1))
fig.savefig(os.path.join(OUT, "fig_skip.pdf"), metadata=NOMETA)
fig.savefig(os.path.join(OUT, "fig_skip.png"), dpi=220)
print("wrote paper/fig_skip.pdf")
