"""Render all manuscript figures from one result file and synchronize the documentation."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from src.utils.paths import REPO

INK, BLUE, TEAL, RUST, FAINT = "#172f45", "#255a93", "#007e74", "#b84b20", "#d4dee5"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FAINT,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.titleweight": "bold",
    "axes.titlesize": 9, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "axes.axisbelow": True, "grid.linewidth": .5, "grid.color": FAINT,
}


def examples(r):
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.65), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.31, top=.875, wspace=.10)
    days = np.arange(1, 11)
    for ax, item in zip(axes, r["examples"]):
        if item["on"]:
            ax.axvspan(item["on"]-.4, item["off"]+.4, color="#d6eee9", lw=0)
        ax.axhline(0, color=FAINT, lw=.8)
        for direction in [-1, 1]:
            ax.axhline(direction*item["high"], color=RUST, lw=.95, ls="--")
            ax.axhline(direction*item["low"], color=TEAL, lw=.85, ls=":")
        ax.plot(days, item["path"], color=INK, marker="o", ms=3, lw=1.4)
        ax.set_title(item["ticker"] + "   " + item["date"], loc="left", pad=6)
        ax.set(xlim=(.5, 10.5), xticks=[1, 3, 5, 7, 10], yticks=[-9, -6, -3, 0, 3, 6])
        ax.set_ylim(-10, 8.2)
        ax.text(.04, .94, "Risk at open  " + format(item["risk"], ".1%"), va="top",
                transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("Signed cumulative score")
    axes[1].set_xlabel("Session from first eligible open")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Line2D([], [], color=INK, marker="o", ms=3, label="Realized score"),
        Line2D([], [], color=RUST, ls="--", label="High threshold"),
        Line2D([], [], color=TEAL, ls=":", label="Low threshold"),
        Patch(color="#d6eee9", label="Observed interval")],
        loc="lower center", bbox_to_anchor=(.5, .005), ncol=4, fontsize=7.4, columnspacing=1.2)
    return fig


def filing_rates(r):
    """Compare the two detectors on identical, explicitly counted risk sets."""
    fig, ax = plt.subplots(figsize=(7.05, 2.5), layout="constrained")
    rows = r["cohorts"]
    labels = ["No nearby filing", "Vote without earnings", "Other material filing",
              "Earnings", "Isolated earnings"]
    y = np.arange(len(rows))
    for offset, field, name, color in [(-.18, "single", "Single threshold", BLUE),
                                       (.18, "rate", "Two thresholds", TEAL)]:
        vals = [row[field] for row in rows]
        bars = ax.barh(y+offset, vals, height=.29, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in vals], fontsize=7.4, padding=3, color=INK)
    ax.set_yticks(y, [f"{label}  ({item['n']:,})" for label, item in zip(labels, rows)])
    ax.set(xlim=(0, .365), ylim=(len(rows)-.54, -.55), xlabel="Share of stock-days with an interval")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.50, 1.00), fontsize=8)
    return fig


def peers(r):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 2.36), layout="constrained",
                                gridspec_kw={"width_ratios": [1, 1.28]})
    counts = r["graph"]["lags"]
    ax.set_title("A   Directed links by delay", loc="left", pad=9)
    ax.bar_label(ax.bar(range(len(counts)), counts, color=BLUE, width=.72), padding=3, fontsize=8)
    ax.set(xticks=range(len(counts)), ylim=(0, max(counts)*1.22),
           xlabel="Delay in trading sessions", ylabel="Links")
    ax.grid(axis="y")
    bx.set_title("B   Mean network weights", loc="left", pad=9)
    groups = ["Earnings", "Other filing", "No filing"]
    grid = np.asarray([r["gates"][g] for g in groups])
    bx.imshow(grid, cmap="Blues", vmin=0, vmax=.5, aspect="auto")
    bx.set_yticks(range(3), groups)
    bx.set_xticks(range(4), ["Local", "Market", "Industry", "Peers"], fontsize=7.7)
    bx.set_xlabel("Feature block")
    for (i, j), x in np.ndenumerate(grid):
        bx.text(j, i, f"{x:.1%}", ha="center", va="center",
                color="white" if x > .29 else INK, fontsize=8)
    return fig


def comparisons(r):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 2.76), layout="constrained",
                                gridspec_kw={"width_ratios": [1, 1.24]})
    rows = r["bootstrap"]
    def plot(axis, data, labels, title):
        for i, (row, label) in enumerate(zip(data, labels)):
            color = TEAL if row["ci_lo"] > 0 else BLUE
            axis.plot([row["ci_lo"], row["ci_hi"]], [i, i], color=color, lw=1.7)
            axis.scatter(row["diff"], i, color=color, s=23, zorder=3)
        axis.axvline(0, lw=1, color=INK, ls="--")
        axis.set_yticks(np.arange(len(labels)), labels)
        axis.set_ylim(len(labels)-.5, -.5)
        axis.set_title(title, loc="left", pad=8)
        axis.grid(axis="x")
        axis.set_xlabel("Difference in AP")
    plot(ax, rows[:5], ["Local vs price", "Market vs local", "Lag vs market", "Lag vs static",
                        "Lag vs rewired"], "A   Tree comparisons")
    plot(bx, rows[5:], ["Local trees", "Market trees", "Lag trees", "Local net", "Cox"],
         "B   Hybrid minus comparator")
    ax.set_xticks([0, .02, .04, .06])
    bx.set_xticks([-.005, 0, .005, .010, .015, .020])
    bx.tick_params(axis="x", labelsize=7.4)
    return fig


def calibration(r):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 3.0), layout="constrained")
    ax.set_title("A   Risk by score group", loc="left")
    curves = r["calibration_curves"]
    bound = max(max(c[field]) for name, c in curves.items() if name in ("local", "market", "hybrid")
                for field in ("bin_pred", "bin_true")) * 1.09
    ax.plot([0, bound], [0, bound], "--", color="#7e8c98", lw=1, label="Perfect calibration")
    for name, label, color, marker in (("local", "Local", BLUE, "o"), ("market", "Market", RUST, "s"),
                                        ("hybrid", "Hybrid", TEAL, "^")):
        curve = curves[name]
        ax.plot(curve["bin_pred"], curve["bin_true"], color=color, marker=marker, ms=3.5,
                label=label, lw=1)
    ax.set(xlabel="Mean forecast", ylabel="Observed rate", xlim=(0, bound), ylim=(0, bound))
    ax.set_xticks(np.arange(0, bound, .05))
    ax.set_yticks(np.arange(0, bound, .05))
    ax.legend(fontsize=7.7, loc="upper left")
    bx.set_title("B   Cumulative onset probability", loc="left")
    for (name, item), color in zip(r["incidence"].items(), [RUST, BLUE, TEAL]):
        x = np.arange(1, 11)
        bx.plot(x, item["observed"], color=color, lw=1.6, marker="o", ms=2.8, label=name)
        bx.plot(x, item["predicted"], color=color, lw=1.2, ls="--")
    bx.set(xlabel="Session", xticks=[1, 3, 5, 7, 10], xlim=(.85, 10.15), ylim=(0, .34))
    bx.legend(loc="center right", fontsize=7.4, title="Solid: observed\nDashed: forecast",
              title_fontsize=7.2, labelspacing=.26, borderaxespad=.2, frameon=True,
              framealpha=1, edgecolor="white")
    for axis in (ax, bx):
        axis.grid(axis="y")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def utility(r):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 2.88), layout="constrained")
    ax.set_title("A   Share of absolute interval returns", loc="left")
    for key, name, color, marker in (("price", "Price", "#718292", "s"), ("local", "Local", BLUE, "o"),
                                      ("market", "Market", RUST, "^"), ("hybrid", "Hybrid", TEAL, "D")):
        cap = [s["capture"] for s in r["budgets"][key]]
        ax.plot([1, 2, 4, 8, 16], cap, label=name, color=color, lw=1.25, marker=marker,
                ms=4.4 if name == "Market" else 3, mfc="white" if name == "Hybrid" else color)
    ax.plot([0, 16], [0, 16/len(r["metadata"]["tickers"])], ls="--", lw=1, color="#829099", label="Uniform")
    ax.set(xlabel="Alerts per session", xticks=[1, 2, 4, 8, 16], xlim=(0, 16.5), ylim=(0, .49))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.5, labelspacing=.35)
    bx.set_title("B   Overlap with reference positives", loc="left")
    design = {(v["est"], v["horizon"], v["alpha"]): v["jaccard"] for v in r["sensitivity"]}
    matrix = [[design[e, h, a] for e in (60, 120, 180)] for a in (.05, .01) for h in (5, 10, 20)]
    bx.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    bx.set_xticks([0, 1, 2], ["60", "120", "180"])
    bx.set_xlabel("Estimation sessions")
    bx.set_yticks(range(6), ["5% / 5 d", "5% / 10 d", "5% / 20 d", "1% / 5 d", "1% / 10 d", "1% / 20 d"])
    bx.axhline(2.5, color="white", lw=2)
    for i, row in enumerate(matrix):
        for j, x in enumerate(row):
            bx.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if x >= .59 else INK)
    return fig


PLOTS = {"examples": examples, "fig_stage1_lift": filing_rates, "fig_stage3_ablation": comparisons,
         "fig_stage3_lag_graph": peers, "paper_fig3_calibration_survival": calibration,
         "paper_fig4_economic_utility": utility}


def render(out: Path, results, *, sync=False):
    target = out / "figures"
    target.mkdir(parents=True, exist_ok=True)
    docs = REPO / "docs" / "figures"
    if sync:
        docs.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, plot in PLOTS.items():
            fig = plot(results)
            path = target / (name + ".png")
            fig.savefig(path, dpi=320, facecolor="white")
            if sync:
                shutil.copyfile(path, docs / path.name)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=REPO / "report")
    out = parser.parse_args().out
    render(out, json.loads((out / "results.json").read_text(encoding="utf8")),
           sync=out.resolve() == (REPO / "report").resolve())
