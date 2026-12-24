"""Opening-time information flow and the fitted directed peer graph."""
from math import pi
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path
from .study import INK, BLUE, TEAL, RUST, FAINT

GROUPS = {
    "MFG_TECH_ELEC": ("Electronics", "#4165a0"),
    "MFG_INDUSTRIAL_CONS": ("Industrial goods", "#8c7bb7"),
    "MFG_CHEM_PHARMA_OIL": ("Chemicals", "#c25d83"),
    "MINING_ENERGY": ("Mining", "#825331"),
    "CONSTRUCTION": ("Construction", "#c78d21"),
    "TRANS_COMM_UTIL": ("Transport / utilities", "#4da3c9"),
    "WHOLESALE": ("Wholesale", "#98a044"),
    "RETAIL": ("Retail", "#dd6f32"),
    "FINANCE_REIT": ("Finance / REITs", "#00796e"),
    "SERVICES_SW": ("Services", "#63737e"),
}


def pipeline(r):
    fig, ax = plt.subplots(figsize=(7.05, 2.92))
    fig.subplots_adjust(left=.005, right=.995, top=.99, bottom=.01)
    ax.set(xlim=(0, 100), ylim=(0, 43))
    ax.axis("off")

    def box(x, y, w, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, 11.4, boxstyle="round,pad=.1,rounding_size=.8",
                                    edgecolor=color, lw=.85, facecolor="white"))
        ax.text(x+w/2, y+8.6, title, color=color, weight="bold", ha="center", va="center", fontsize=8)
        ax.text(x+w/2, y+4, body, ha="center", va="center", fontsize=7.5, linespacing=1.2)

    def arrow(x, y, x2, y2):
        ax.annotate("", xy=(x2,y2), xytext=(x,y),
                    arrowprops=dict(arrowstyle="-|>", color="#607585", lw=.95, shrinkA=1, shrinkB=1))
    ax.text(.8, 40, "a   Forecast at 09:30 ET", weight="bold", color=BLUE, fontsize=9)
    box(.8, 26, 21.6, "Available inputs", "Earlier filings\nPrior closes", BLUE)
    box(26, 26, 22, "Feature blocks", "Local, market,\nindustry and peers", BLUE)
    box(51.5, 26, 21, "Models", "Boosted trees\nGated network", BLUE)
    box(76, 26, 23, "Hybrid forecast", "Risk, onset, sign,\nduration and peak", BLUE)
    for x, x2 in [(22.4,26), (48,51.5), (72.5,76)]:
        arrow(x, 31.7, x2, 31.7)
    ax.plot([.8,72.5],[22.5,22.5], color=FAINT, lw=.8)
    ax.text(.8, 17.7, "b   Outcome measured after the opening", weight="bold", color=TEAL, fontsize=9)
    box(.8, 3.5, 21.6, "Closing returns", "Sessions 1–10\nfrom the anchor", TEAL)
    box(26, 3.5, 22, "Abnormal returns", "Robust regression\nand standardization", TEAL)
    box(51.5, 3.5, 21, "Interval label", "First qualifying run\nof the score", TEAL)
    box(76, 3.5, 23, "Evaluation", "Ranking, overlap\nand daily alerts", INK)
    for x, x2 in [(22.4,26), (48,51.5), (72.5,76)]:
        arrow(x, 9.2, x2, 9.2)
    arrow(87.5, 26, 87.5, 14.9)
    return fig


def ring_positions(issuers):
    order = [t for g in GROUPS for t in sorted(issuers.index[issuers.group == g])]
    if set(order) != set(issuers.index):
        raise ValueError("Unmapped industry group")
    delta = 2*pi / (len(order)+len(GROUPS)*.75)
    return {t: pi/2 - delta*(.5+i+.75*list(GROUPS).index(issuers.loc[t, "group"]))
            for i,t in enumerate(order)}


def _ring(ax, r, *, ranked=False, detail=False):
    issuers, edges = r["issuers"], r["edges"]
    angles = ring_positions(issuers)
    coords = {t: np.array([np.cos(a), np.sin(a)]) for t,a in angles.items()}
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    radius = 1.245 if detail else 1.055
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius))
    ax.axis("off")
    for group, (_, color) in GROUPS.items():
        a = [angles[t] for t in coords if issuers.loc[t, "group"] == group]
        if a:
            arc = np.linspace(min(a)-.026, max(a)+.026, 120)
            ax.plot(1.042*np.cos(arc), 1.042*np.sin(arc), color=color, lw=2.5 if detail else 1.6)
    if ranked:
        edges = edges[edges.incoming_rank == 1]
    for edge in edges.sort_values("weight").itertuples():
        start, end = coords[edge.source], coords[edge.recipient]
        control = .34*(start+end)
        offset = .035 * np.array([start[1]-end[1], end[0]-start[0]])
        curve = Path([start*.976, control+offset, end*.976], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        if ranked:
            color = [TEAL, BLUE, RUST][0 if edge.delay == 0 else 1 if edge.delay < 3 else 2]
            patch = FancyArrowPatch(path=curve, arrowstyle="-|>", color=color, mutation_scale=6 if detail else 4.8,
                                    lw=.40+4*(edge.weight-.10), alpha=.80)
        else:
            patch = PathPatch(curve, fc="none", ec=BLUE, lw=.30, alpha=.18)
        ax.add_patch(patch)
    for t, xy in coords.items():
        ax.scatter(*xy, s=27 if detail else 10, color=GROUPS[issuers.loc[t,"group"]][1],
                   edgecolors="white", lw=.38, zorder=5)
        if detail:
            angle = np.degrees(angles[t]) % 360
            flip = 90 < angle < 270
            ax.text(*(xy*1.068), t, va="center", ha="right" if flip else "left",
                    rotation=angle-180 if flip else angle, rotation_mode="anchor", fontsize=7.7)
    return ax


def _legend(fig, columns, y, size):
    handles = [Line2D([], [], marker="o", color=c, ms=5.5, ls="none", label=name)
               for name,c in GROUPS.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y), ncol=columns, fontsize=size,
               columnspacing=1.0, handletextpad=.4, handlelength=.9, borderaxespad=0)


def circular(r):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 4.48))
    fig.subplots_adjust(left=.018, right=.982, bottom=.195, top=.91, wspace=.10)
    _ring(axes[0], r)
    _ring(axes[1], r, ranked=True)
    n, m = len(r["issuers"]), len(r["edges"])
    axes[0].set_title(f"a   All {m} fitted links", loc="left", pad=6)
    axes[1].set_title(f"b   Largest incoming weight per issuer ({n})", loc="left", pad=6, fontsize=8.1)
    for x, label, color in zip((.575,.73,.874), ("0 sessions","1–2 sessions","3–5 sessions"),(TEAL,BLUE,RUST)):
        fig.add_artist(FancyArrowPatch((x-.033,.161), (x,.161), transform=fig.transFigure,
                                       arrowstyle="-|>", lw=1.1, mutation_scale=7, color=color))
        fig.text(x+.005,.161,label,fontsize=7,va="center")
    fig.text(.25,.161,f"{n} issuers in industry order",ha="center",va="center",fontsize=7.5)
    _legend(fig, 5, .012, 7.2)
    return fig


def annotated_ring(r):
    fig, ax = plt.subplots(figsize=(10, 11))
    fig.subplots_adjust(left=.005, right=.995, bottom=.082, top=.96)
    _ring(ax, r, ranked=True, detail=True)
    ax.set_title("Highest-weight source for each recipient", loc="center", fontsize=13, pad=8)
    _legend(fig, 5, .008, 9)
    for x, caption, color in zip((.29, .49, .69), ("Same session","1–2 sessions","3–5 sessions"), (TEAL,BLUE,RUST)):
        fig.add_artist(FancyArrowPatch((x-.035,.080),(x,.080),transform=fig.transFigure,
                                       arrowstyle="-|>", lw=1.4, mutation_scale=10, color=color))
        fig.text(x+.008,.080,caption,fontsize=9,va="center")
    return fig
