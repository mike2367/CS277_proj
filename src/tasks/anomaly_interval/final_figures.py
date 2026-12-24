"""Render the full documentation gallery and the exact subset selected by main.tex."""
import argparse
from functools import partial
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.paths import REPO
from .figure_data import load_tables
from .figures import design, diagnostics as d, study
from .figures.gallery import write_gallery

# Paths relative to figures/. The manuscript is the selection manifest.
PLOTS = {
    "method/pipeline": design.pipeline,
    "graph/circular": design.circular,
    "graph/labeled_sources": design.annotated_ring,
    "graph/weights_and_delays": study.peers,
    "graph/recipient_examples": d.neighborhood,
    "case_studies/earnings_paths": study.examples,
    "case_studies/onset_forecasts": d.case_forecasts,
    "benchmark/ranking": d.ranking,
    "benchmark/paired_differences": study.comparisons,
    "benchmark/interval_metrics": d.intervals,
    "benchmark/severity_direction": d.severity,
    "benchmark/recipient_sets": d.event_sets,
    "benchmark/headlines": d.news,
    "calibration/risk_and_onset": study.calibration,
    "calibration/temperature": d.reliability,
    "calibration/monthly": d.monthly,
    "calibration/peak_intensity": d.intensity,
    "outcomes/filing_rates": study.filing_rates,
    "outcomes/onset_and_censoring": d.timing,
    "alerts/precision_recall": d.alerts,
    "alerts/return_check": d.trades,
    "robustness/alert_budget_and_labels": study.utility,
    "robustness/label_grid": d.stress_grid,
    "robustness/seeds_and_edges": d.seeds,
    **{"subgroups/"+name: partial(d.subgroup, key=name)
       for name in ("year", "liquidity", "industry", "filing")},
}


def selection(source):
    names = re.findall(r"\\includegraphics(?:\[.*?\])?\{figures/([^}]+)\.png\}", source)
    unknown = set(names) - set(PLOTS)
    if unknown or len(set(names)) != len(names) or not names:
        raise ValueError(f"Check manuscript figure names and duplicates: {names}")
    return set(names)


def render(out: Path, *, publish=False):
    """Run directories are isolated. Explicit publication reads only the released tables."""
    gallery = (REPO / "docs" if publish else out) / "figures"
    report = REPO / "report"
    selected = selection((report / "main.tex").read_text("utf8")) if publish else set()
    records = load_tables(out)
    with plt.rc_context(study.STYLE):
        for name, plot in PLOTS.items():
            fig = plot(records)
            try:
                path = gallery / (name + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, dpi=320, facecolor="white")
                if name in selected:
                    dest = report / "figures" / (name+".png")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, dest)
            finally:
                plt.close(fig)
    write_gallery(gallery, records, PLOTS, selected)
    print(f"Rendered {len(PLOTS)} plots in {gallery}. Selected {len(selected)} for the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", help="Render only this evaluation directory")
    args = parser.parse_args()
    render(args.out or REPO / "results", publish=args.out is None)
