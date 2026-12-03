# Graph analysis

Run these notebooks top-to-bottom with the `languageM` environment:

- [Analysis](../src/notebooks/analysis/anomaly_interval.ipynb): circular graph and case studies.
- [Baselines](../src/notebooks/baselines/anomaly_interval.ipynb): saved metrics and model comparison.

Plotting code and settings live directly in the notebooks. Both read the compact, frozen [figure inputs](../data/graph_experiment/figures.json), display results inline, and save 400-dpi PNGs.

`output/graph_experiment/` contains only `circular_graphs.png`, `cases.png`, and `baseline_comparison.png`. Other generated artifacts, including checkpoints, were moved to managed recycling. Model inference requires restoring or regenerating those artifacts; figure regeneration is independent of them.

The 2021 scores are reused research results. Retained graph links are construction inputs, and case distributions condition on an anomaly.

`app.ipynb` remains the older 10-stock, 21-event-type demo and writes to its own `data/` and `figures/` folders.
