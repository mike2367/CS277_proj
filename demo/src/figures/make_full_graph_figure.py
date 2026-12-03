"""Plot the frozen full-data graph and its calibration/prediction diagnostics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "graph_experiment"


def main():
    edges = pd.read_csv(OUT / "graph_edges.csv")
    synthetic = json.loads((OUT / "synthetic_metrics.json").read_text())
    uncertainty = pd.read_csv(OUT / "prediction_uncertainty.csv")
    with np.load(OUT / "train_graph.npz") as graph:
        codes = graph["codes"].tolist()
    selected = edges[edges["mask_20"]]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 10.2), layout="constrained")
    ax = axes[0, 0]
    matrix = np.full((len(codes), len(codes)), np.nan)
    for row in selected.itertuples():
        matrix[codes.index(row.source), codes.index(row.target)] = row.beta
    bound = np.nanmax(np.abs(matrix)) if len(selected) else 1.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f2f2f2")
    im = ax.imshow(matrix, cmap=cmap, vmin=-bound, vmax=bound)
    ax.set(xticks=np.arange(len(codes)), yticks=np.arange(len(codes)),
           xticklabels=codes, yticklabels=codes, xlabel="Target type", ylabel="Source type",
           title=f"a  Exploratory training graph: {len(selected)}/{len(edges)} BH pairs")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.03,
                 label="Conditional rate effect in winning score bin")

    ax = axes[0, 1]
    bins = ["1–2", "3–5", "6–10"]
    bin_counts = [int(((selected.selected_bin_low == lo) &
                      (selected.selected_bin_high == hi)).sum())
                  for lo, hi in ((1, 2), (3, 5), (6, 10))]
    ax.bar(bins, bin_counts, color="#0072B2", width=.6)
    for x, y in enumerate(bin_counts):
        ax.text(x, y + .18, str(y), ha="center")
    ax.set(xlabel="Winning score bin (trading days)", ylabel="Selected ordered pairs",
           ylim=(0, max(bin_counts) + 3),
           title="b  Coarse delays and descriptive stability")
    both = (selected.sign_agrees_2020 & selected.sign_agrees_2021).sum()
    within = (selected.source_family == selected.target_family).sum()
    ax.text(.97, .94, f"{both}/{len(selected)} signs agree in both later years\n"
            f"{within}/{len(selected)} pairs are within-family",
            transform=ax.transAxes, ha="right", va="top", fontsize=8)

    ax = axes[1, 0]
    methods = ["legacy_naive", "legacy_volume", "conditional_20", "conditional_40"]
    labels = ["Legacy\nnaive", "Legacy\nvolume", "Conditional\n20 days", "Conditional\n40 days"]
    for offset, scenario, color, name in [(-.18, "independent", "#0072B2", "Independent Markov"),
                                         (.18, "persistent_exclusive", "#E69F00", "Persistent volume / exclusive marks")]:
        records = {r["method"]: r for r in synthetic["comparisons"] if r["scenario"] == scenario}
        means = np.array([records[m]["panels_with_any_bh_edge"] / records[m]["panels"] for m in methods])
        ci = np.array([records[m]["any_bh_fraction_exact95ci"] for m in methods])
        x = np.arange(4) + offset
        ax.errorbar(x, means, yerr=np.vstack((means - ci[:, 0], ci[:, 1] - means)),
                    fmt="o", color=color, capsize=3, label=name)
    ax.axhline(.05, color=".55", lw=1, ls="--")
    ax.set(xticks=np.arange(4), xticklabels=labels, ylabel="Fraction of panels with any BH pair",
           ylim=(-.04, 1.04), title="c  No-direct-transmission stress checks (20 panels)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=8, frameon=False)

    ax = axes[1, 1]
    names = ["rich_graph_BH", "rich_graph_dense_exploratory"]
    display = ["BH pairs", "Dense prior"]
    brier = uncertainty[(uncertainty["metric"] == "brier") &
                        (uncertainty["baseline"] == "rich")].set_index("arm")
    for index, name in enumerate(names):
        row = brier.loc[name]
        ax.errorbar(index, row["delta"] * 1e4,
                    yerr=[[max(0, row["delta"] - row["ci_95_low"]) * 1e4],
                          [max(0, row["ci_95_high"] - row["delta"]) * 1e4]],
                    fmt="o", color="#0072B2", capsize=5)
    ax.axhline(0, color=".55", lw=1, ls="--")
    ax.set(xticks=np.arange(2), xticklabels=display, xlim=(-.6, 1.6),
           ylabel="Brier difference vs rich history (×10⁻⁴; lower is better)",
           title="d  Frozen 2021 occurrence prediction")
    ax.text(.5, .97, "17,914 rows; 495 anomaly intervals\n20-day paired block intervals",
            transform=ax.transAxes, ha="center", va="top", fontsize=8)
    fig.suptitle("Full-data graph: recoverable news structure, unproven financial utility", fontsize=14)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"graph_diagnostics.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    prediction_examples()
    if (OUT / "calibration" / "calibration_metrics.json").exists():
        reliability_figure()


def prediction_examples():
    """Show the fixed earliest-positive examples without selecting on model errors."""
    examples = pd.read_csv(OUT / "prediction_examples.csv")
    methods = [("global", "Global", "#9a9a9a"),
               ("type_profile", "Type profile", "#8e73ad"),
               ("rich", "Rich history", "#56B4E9"),
               ("rich_graph_BH", "BH graph", "#0072B2"),
               ("rich_graph_dense_exploratory", "Dense prior", "#E69F00")]
    fig, axes = plt.subplots(len(examples), 1, figsize=(10.8, 8.7), sharex=True,
                             layout="constrained", squeeze=False)
    for ax, row in zip(axes.ravel(), examples.itertuples(index=False)):
        ax.broken_barh([(row.T_on - .5, row.duration)], (-.23, .46), facecolors="#444444")
        actual_note = f"Observed δ=1; peak={row.v_peak:.2f}"
        if row.right_censored:
            actual_note += "; horizon endpoint"
        ax.text(10.7, 0, actual_note, va="center", fontsize=8)
        for y, (method, label, color) in enumerate(methods, 1):
            start = getattr(row, method + "_pred_T_on")
            duration = getattr(row, method + "_pred_duration")
            probability = getattr(row, method + "_p_delta")
            peak = getattr(row, method + "_pred_v_peak")
            ax.broken_barh([(start - .5, duration)], (y - .23, .46), facecolors=color)
            ax.text(10.7, y, f"P(anomaly)={100 * probability:.2f}%; peak={peak:.2f}",
                    va="center", fontsize=8)
        ax.set(yticks=np.arange(6), yticklabels=["Observed", *(m[1] for m in methods)],
               xlim=(.5, 10.5), ylim=(5.6, -.6), xticks=np.arange(1, 11),
               title=f"{row.ticker} · {row.anchor_date} · {row.event_code} ({row.event_type})")
        ax.tick_params(axis="y", length=0)
    axes[-1, 0].set_xlabel("Trading days after anchor (delayed target, days +1 to +10)")
    fig.suptitle("Fixed positive examples: intervals are conditional on anomaly occurrence", fontsize=12)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"prediction_examples.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def reliability_figure():
    """Keep known-law selection checks separate from model-reviewed type precision."""
    calibration = json.loads((OUT / "calibration" / "calibration_metrics.json").read_text())
    audit = json.loads((OUT / "typing_quality" / "audit_summary.json").read_text())
    lookup = {(r["process"], r["clock_days"], r["method"]): r for r in calibration["comparisons"]}
    settings = [("independent", 240), ("independent", 503), ("persistent_exclusive", 503)]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.1), layout="constrained")
    ax = axes[0]
    for offset, method, name, color in [(-.22, "original_conditional_20", "20-day proxy", "#0072B2"),
                                        (0, "original_conditional_40", "40-day proxy", "#E69F00"),
                                        (.22, "known_dgp_reference", "Known-law reference", "#777777")]:
        selected = [lookup[process, days, method] for process, days in settings]
        mean = np.array([r["any_holm_fraction"] for r in selected])
        ci = np.array([r["any_holm_fraction_exact95ci"] for r in selected])
        ax.errorbar(np.arange(3) + offset, mean, yerr=np.vstack((mean - ci[:, 0], ci[:, 1] - mean)),
                    fmt="o", color=color, capsize=3, label=name)
    ax.axhline(.05, color=".5", lw=1, ls="--")
    ax.set(xticks=np.arange(3), xticklabels=["Independent\n240 dates", "Independent\n503 dates", "Persistent volume\n503 dates"],
           ylabel="Fraction with any Holm-selected pair (200 panels each)", ylim=(0, .54),
           title="a  Clock and volume-proxy sensitivity")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), fontsize=8, frameon=False)
    ax = axes[1]
    arms = ["inherited", "tight", "tight_owner"]
    for offset, key, name, color in [(-.10, "code", "Type precision (all scopes)", "#0072B2"),
                                    (.10, "code_and_material_role", "Type + owner precision (firm)", "#E69F00")]:
        values = [audit["precision"][arm][key] for arm in arms]
        mean = np.array([r["precision_adjudicable"] for r in values])
        ci = np.array([r["cluster_ci95"] for r in values])
        ax.errorbar(np.arange(3) + offset, mean, yerr=np.vstack((mean - ci[:, 0], ci[:, 1] - mean)),
                    fmt="o", color=color, capsize=3, label=name)
    ax.set(xticks=np.arange(3), xticklabels=["Inherited\n33.8% typed", "Tight\n31.4% typed", "Owner stress\n13.6% typed"],
           ylabel="Weighted precision among adjudicable emissions", ylim=(.2, 1),
           title="b  Blinded model review: 84 stories / 117 owner rows")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), fontsize=8, frameon=False)
    fig.suptitle("Calibration and input quality remain separate from predictive utility", fontsize=13)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"reliability_audit.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
