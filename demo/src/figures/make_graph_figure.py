"""Stage 2 dependency graph G=(V,A,T) -- circular node-link plot.

Nodes: the 21 typed event codes of event_types.py in family order around a
circle, coloured by family, area proportional to event count.
Edges: directed dependencies passing BH q=0.05 under a ticker+day fixed-effects
panel with a distributed lag of 1..H trading days. Width = |A|, colour = T.
Estimator in graph_pipeline.py.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, FIG = os.path.join(ROOT, "data"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

d = np.load(os.path.join(DATA, "graph_A.npz"), allow_pickle=True)
codes = list(d["nodes"]); fam = list(d["family"]); support = d["support"]
A, T, mask = d["A_naive"], d["T_naive"], d["mask_naive"]
K = len(codes)
fam_of = dict(zip(codes, fam))

PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
           "#a6761d", "#8c564b", "#4a6fa5", "#9c3d2e", "#5c8a2e"]
FAMS = sorted(set(fam), key=lambda f: -max(
    support[codes.index(c)] for c in codes if fam_of[c] == f))
FCOL = {f: PALETTE[i % len(PALETTE)] for i, f in enumerate(FAMS)}

R, LAB_R = 1.0, 1.115
order = sorted(codes, key=lambda c: (FAMS.index(fam_of[c]), c))
ang = {c: 2 * np.pi * i / K - np.pi / 2 for i, c in enumerate(order)}
POS = {c: np.array([R * np.cos(ang[c]), R * np.sin(ang[c])]) for c in codes}

SIZE = 150 + 300 * np.sqrt(support) / np.sqrt(support).max()
DIAM_PT = 2 * np.sqrt(SIZE / np.pi)

fig = plt.figure(figsize=(10.4, 10.2), facecolor="#fcfcfe")
ax = fig.add_axes([0.03, 0.10, 0.94, 0.88], facecolor="#fcfcfe")
ax.add_patch(plt.Circle((0, 0), R, fill=False, ec="0.86", lw=1.0, ls=(0, (1, 2.2)),
                        zorder=1))

# ------------------------------------------------------------------- edges
amax = A[mask].max()
for u, v in sorted([(u, v) for u in range(K) for v in range(K)
                    if u != v and mask[u, v]], key=lambda e: A[e]):
    cu, cv = codes[u], codes[v]
    span = min(abs(ang[cu] - ang[cv]), 2 * np.pi - abs(ang[cu] - ang[cv]))
    ax.add_patch(FancyArrowPatch(
        POS[cu], POS[cv],
        connectionstyle=f"arc3,rad={0.06 + 0.34 * span / np.pi}",
        arrowstyle="-|>,head_length=5,head_width=2.6", mutation_scale=1.05,
        shrinkA=DIAM_PT[u] / 2 + 2.5, shrinkB=DIAM_PT[v] / 2 + 4.5,
        lw=0.55 + 2.0 * A[u, v] / amax,
        color=plt.cm.plasma((T[u, v] - 3.0) / 3.5),
        alpha=0.7, capstyle="round", zorder=2))

# ------------------------------------------------------------------- nodes
for i, c in enumerate(codes):
    x, y = POS[c]
    ax.scatter(x, y, s=SIZE[i] * 2.0, c=[FCOL[fam_of[c]]], alpha=0.15,
               linewidths=0, zorder=3)
    ax.scatter(x, y, s=SIZE[i], c=[FCOL[fam_of[c]]], edgecolors="white",
               linewidths=2.2, zorder=4,
               path_effects=[pe.withSimplePatchShadow(offset=(1.4, -1.4),
                                                      shadow_rgbFace="0.45",
                                                      alpha=0.28)])

# ------------------------------------------------------------- node labels
for c in codes:
    a = ang[c]
    lx, ly = LAB_R * np.cos(a), LAB_R * np.sin(a)
    cs, sn = np.cos(a), np.sin(a)
    ha = "left" if cs > 0.25 else ("right" if cs < -0.25 else "center")
    va = "center" if abs(cs) > 0.25 else ("bottom" if sn > 0 else "top")
    ax.text(lx, ly, c, fontsize=9.6, fontweight="bold", color="#1b1e24", zorder=5,
            ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.16", fc="#fcfcfe", ec="none", alpha=0.85))

ax.set_xlim(-1.42, 1.42); ax.set_ylim(-1.42, 1.36)
ax.set_aspect("equal"); ax.axis("off")

# --------------------------------------------------------------- notation
cax = fig.add_axes([0.640, 0.055, 0.30, 0.013])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(3.0, 6.5)),
                  cax=cax, orientation="horizontal")
cb.set_label("edge colour = typical delay $T$ (trading days, 1\u201310 d window)",
             fontsize=8.6, color="0.28", labelpad=3)
cb.ax.tick_params(labelsize=7.6, colors="0.4", length=2.5)
cb.outline.set_visible(False)

ref = [support.min(), int(np.median(support)), support.max()]
handles = [plt.scatter([], [], s=150 + 300 * np.sqrt(v) / np.sqrt(support).max(),
                       c="0.6", edgecolors="white", linewidths=1.4,
                       label=f"{int(v):,}") for v in ref]
leg1 = ax.legend(handles=handles, title="events per code", loc="lower left",
                 bbox_to_anchor=(0.0, 0.02), frameon=False, fontsize=7.6,
                 title_fontsize=7.6, labelspacing=1.15, handletextpad=1.5,
                 borderpad=0.3)
leg1.get_title().set_color("0.3")
ax.add_artist(leg1)

fams = [f for f in FAMS if any(fam_of[c] == f for c in codes)]
ax.legend(handles=[Line2D([], [], marker="o", ls="", markersize=6.4,
                          markerfacecolor=FCOL[f], markeredgecolor="white",
                          label=f) for f in fams],
          loc="lower right", bbox_to_anchor=(1.02, 0.0), frameon=False,
          fontsize=7.2, ncol=2, columnspacing=1.0, handletextpad=0.5,
          labelspacing=0.55, borderpad=0.2)

fig.savefig(os.path.join(FIG, "fig_depgraph.png"), dpi=170,
            facecolor=fig.get_facecolor(), bbox_inches="tight")
print("wrote fig_depgraph.png")
